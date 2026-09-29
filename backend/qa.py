import io
import json
import os
import re
import shutil
import traceback
from typing import List, Dict, Any, Optional

import pandas as pd
import pdfplumber

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.graph import build_qa_graph

MAX_TABLE_CHUNK_ROWS = 25  # long tables are split by rows, header repeated


class DocumentQA:
    def __init__(self, embeddings=None, llm=None, data_dir: str = "data"):
        """
        embeddings / llm can be injected (used by tests); by default the local
        Hugging Face embedding model and Ollama Llama 3 are used.
        Everything uploaded is persisted under `data_dir`, so documents
        survive a server restart.
        """
        self.docs = []
        self.structured_data = []
        self._passages = []
        self._vectorstore = None

        self.data_dir = data_dir
        self.upload_dir = os.path.join(data_dir, "uploads")
        self.index_dir = os.path.join(data_dir, "index")
        self.meta_path = os.path.join(data_dir, "state.json")
        os.makedirs(self.upload_dir, exist_ok=True)

        if embeddings is None:
            from langchain_huggingface import HuggingFaceEmbeddings
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.embeddings = embeddings

        if llm is None:
            from langchain_ollama import OllamaLLM
            llm = OllamaLLM(model="llama3:8b")
        self.llm = llm

        self.default_role = "You are a helpful financial analyst."

        # Fix #7: Use proper text splitter instead of raw char slicing
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=80,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        self.prompt = PromptTemplate(
            template="""
{role}

Use ONLY the context below to answer the question.
If the answer is not found, say "Not found in provided documents."

Context:
{context}

Question:
{question}

Answer:
""",
            input_variables=["context", "question", "role"]
        )

        # LangGraph workflow (routing + self-corrective RAG); see backend/graph.py
        self.graph = build_qa_graph(self)

        self._load_state()

    # -------------------------------
    # PERSISTENCE
    # -------------------------------
    def _save_state(self):
        os.makedirs(self.data_dir, exist_ok=True)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump({"docs": self.docs, "passages": self._passages}, f)
        if self._vectorstore:
            self._vectorstore.save_local(self.index_dir)
        elif os.path.isdir(self.index_dir):
            shutil.rmtree(self.index_dir)

    def _load_state(self):
        if not os.path.exists(self.meta_path):
            return
        try:
            with open(self.meta_path, encoding="utf-8") as f:
                state = json.load(f)
            self.docs = state.get("docs", [])
            self._passages = state.get("passages", [])

            if os.path.isdir(self.index_dir):
                self._vectorstore = FAISS.load_local(
                    self.index_dir,
                    self.embeddings,
                    allow_dangerous_deserialization=True,  # our own files
                )
            else:
                self._build_vectorstore()

            # Excel files are re-read from disk for the Pandas engine
            for d in self.docs:
                if d["type"] == "excel":
                    path = os.path.join(self.upload_dir, d["name"])
                    if os.path.exists(path):
                        self.structured_data.append(
                            {"name": d["name"], "dataframe": pd.read_excel(path)}
                        )
        except Exception:
            traceback.print_exc()
            print("Could not restore saved state - starting empty.")
            self.docs, self._passages, self._vectorstore = [], [], None
            self.structured_data = []

    # -------------------------------
    # FILE PROCESSING
    # -------------------------------
    def add_file(self, filename: str, file_bytes: bytes):
        filename = os.path.basename(filename)  # never trust client paths
        try:
            if any(d["name"] == filename for d in self.docs):
                self._remove_from_memory(filename)  # re-upload replaces old copy

            lower = filename.lower()
            if lower.endswith(".pdf"):
                new_passages = self._passages_from_pdf(file_bytes, filename)
                ftype = "pdf"

            elif lower.endswith((".xls", ".xlsx")):
                df = pd.read_excel(io.BytesIO(file_bytes))
                self.structured_data.append({"name": filename, "dataframe": df})
                text = self._clean_text(self._convert_df_to_text(df))
                new_passages = self._split_into_passages(text, filename, "excel", None)
                ftype = "excel"

            else:
                raise ValueError("Unsupported file type")

            if not new_passages:
                raise ValueError(
                    "No extractable text found (scanned PDFs are not supported yet)"
                )

            with open(os.path.join(self.upload_dir, filename), "wb") as f:
                f.write(file_bytes)

            self.docs.append({
                "name": filename,
                "type": ftype,
                "size": sum(len(p["text"]) for p in new_passages),
            })
            self._passages.extend(new_passages)
            self._add_to_vectorstore(new_passages)
            self._save_state()

        except Exception:
            traceback.print_exc()
            raise

    def _remove_from_memory(self, name: str):
        self.docs = [d for d in self.docs if d["name"] != name]
        self.structured_data = [d for d in self.structured_data if d["name"] != name]
        self._passages = [p for p in self._passages if p["source"] != name]
        self._build_vectorstore()

    def delete_file(self, name: str):
        self._remove_from_memory(name)
        path = os.path.join(self.upload_dir, os.path.basename(name))
        if os.path.exists(path):
            os.remove(path)
        self._save_state()

    def clear(self):
        self.docs, self._passages, self.structured_data = [], [], []
        self._vectorstore = None
        shutil.rmtree(self.upload_dir, ignore_errors=True)
        os.makedirs(self.upload_dir, exist_ok=True)
        self._save_state()

    # -------------------------------
    # PDF EXTRACTION (table-aware, page-aware)
    # -------------------------------
    @staticmethod
    def _table_to_markdown(rows: List[List[Optional[str]]]) -> List[str]:
        """Convert a pdfplumber table into markdown lines (header + rows)."""
        cleaned = [
            [re.sub(r"\s+", " ", (c or "")).strip() for c in row] for row in rows
        ]
        cleaned = [r for r in cleaned if any(r)]
        if len(cleaned) < 2:
            return []
        width = max(len(r) for r in cleaned)
        cleaned = [r + [""] * (width - len(r)) for r in cleaned]
        lines = ["| " + " | ".join(r) + " |" for r in cleaned]
        lines.insert(1, "|" + "---|" * width)
        return lines

    def _passages_from_pdf(self, b: bytes, source: str) -> List[Dict]:
        passages = []

        with pdfplumber.open(io.BytesIO(b)) as pdf:
            for page_no, page in enumerate(pdf.pages, start=1):
                tables = page.find_tables()
                table_boxes = [t.bbox for t in tables]

                # prose = everything on the page that is NOT inside a table
                def outside_tables(obj, boxes=table_boxes):
                    if obj.get("object_type") != "char":
                        return True
                    x, y = (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2
                    return not any(
                        x0 <= x <= x1 and t0 <= y <= t1 for x0, t0, x1, t1 in boxes
                    )

                prose = page.filter(outside_tables).extract_text() or ""
                prose = self._clean_text(prose)
                if prose:
                    passages.extend(
                        self._split_into_passages(prose, source, "pdf", page_no)
                    )

                for t in tables:
                    lines = self._table_to_markdown(t.extract())
                    if not lines:
                        continue
                    header, sep, body = lines[0], lines[1], lines[2:]
                    for i in range(0, max(len(body), 1), MAX_TABLE_CHUNK_ROWS):
                        rows = body[i:i + MAX_TABLE_CHUNK_ROWS]
                        text = "\n".join([header, sep] + rows)
                        passages.append({
                            "text": text,
                            "source": source,
                            "metadata": {
                                "source": source,
                                "type": "table",
                                "page": page_no,
                                "chunk_id": len(passages),
                            },
                        })
        return passages

    def _convert_df_to_text(self, df: pd.DataFrame) -> str:
        lines = []
        for col in df.columns:
            values = df[col].astype(str).tolist()
            lines.append(f"{col}: {', '.join(values)}")
        return "\n".join(lines)

    def _clean_text(self, text: str) -> str:
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n\s+\n", "\n\n", text)
        return text.strip()

    # -------------------------------
    # CHUNKING
    # -------------------------------
    def _split_into_passages(
        self, text: str, source: str, dtype: str, page: Optional[int]
    ) -> List[Dict]:
        chunks = self.text_splitter.split_text(text)
        passages = []

        for i, chunk in enumerate(chunks):
            if len(chunk.strip()) > 50:
                meta = {"source": source, "type": dtype, "chunk_id": i}
                if page is not None:
                    meta["page"] = page
                passages.append({"text": chunk, "source": source, "metadata": meta})

        return passages

    # -------------------------------
    # VECTOR STORE
    # -------------------------------
    def _add_to_vectorstore(self, passages: List[Dict]):
        if not passages:
            return

        texts = [p["text"] for p in passages]
        metadatas = [p["metadata"] for p in passages]

        if self._vectorstore:
            self._vectorstore.add_texts(texts, metadatas=metadatas)
        else:
            self._vectorstore = FAISS.from_texts(
                texts, embedding=self.embeddings, metadatas=metadatas
            )

    def _build_vectorstore(self):
        if self._passages:
            self._vectorstore = FAISS.from_texts(
                [p["text"] for p in self._passages],
                embedding=self.embeddings,
                metadatas=[p["metadata"] for p in self._passages],
            )
        else:
            self._vectorstore = None

    # -------------------------------
    # CONTEXT FORMATTING (used by the LangGraph generate node)
    # -------------------------------
    @staticmethod
    def _format_context(docs) -> str:
        blocks = []
        for d in docs:
            src = d.metadata.get("source", "unknown")
            page = d.metadata.get("page")
            tag = f"[{src}, page {page}]" if page else f"[{src}]"
            blocks.append(f"{tag}\n{d.page_content}")
        return "\n\n".join(blocks)

    # -------------------------------
    # QUERY CLASSIFICATION
    # -------------------------------
    def _classify_query(self, question: str) -> str:
        q = question.lower().strip()

        chitchat_patterns = [
            "hello", "hi", "hey", "howdy", "good morning", "good afternoon",
            "good evening", "how are you", "how r u", "what's up", "sup",
            "who are you", "what are you", "what can you do",
            "thank you", "thanks", "bye", "goodbye", "see you",
            "ok", "okay", "great", "awesome", "nice", "cool",
            "got it", "understood",
        ]
        if any(q == p or q.startswith(p) for p in chitchat_patterns):
            return "chitchat"

        if self.structured_data:
            if any(k in q for k in ["total", "sum", "average", "mean", "max", "min"]):
                return "structured"
            if any(k in q for k in ["compare", "difference", "vs"]):
                return "comparison"

        return "rag"

    # -------------------------------
    # CHITCHAT HANDLER
    # -------------------------------
    def _handle_chitchat(self, question: str, role: str) -> Dict:
        prompt = f"""{role}

You are also a friendly assistant. The user said: "{question}"

Reply naturally and conversationally in 1-2 sentences. Do not mention documents or context.
"""
        answer = self.llm.invoke(prompt)
        return {"answer": answer, "sources": []}

    # -------------------------------
    # STRUCTURED DATA HANDLING
    # -------------------------------
    def _handle_dataframe_query(self, question: str):
        if not self.structured_data:
            return {"answer": "No structured data available", "sources": []}

        df = self.structured_data[-1]["dataframe"]
        q = question.lower()

        try:
            if "total" in q or "sum" in q:
                result = df.sum(numeric_only=True)

            elif "average" in q or "mean" in q:
                result = df.mean(numeric_only=True)

            elif "max" in q:
                result = df.max(numeric_only=True)

            elif "min" in q:
                result = df.min(numeric_only=True)

            else:
                return {
                    "answer": "Structured query not supported",
                    "sources": []
                }

            result_str = result.to_string()

            # Fix #6: Only generate insight for structured results, not every long answer
            insight = self._generate_insight(result_str)

            return {
                "answer": f"{result_str}\n\n📊 Insight:\n{insight}" if insight else result_str,
                "sources": []
            }

        except Exception as e:
            return {"answer": str(e), "sources": []}

    # -------------------------------
    # INSIGHT GENERATION
    # -------------------------------
    def _generate_insight(self, text: str) -> str:
        prompt = f"""
You are a financial analyst.

Generate 1-2 concise business insights.

{text}
"""
        return self.llm.invoke(prompt)

    # -------------------------------
    # MAIN QA FUNCTION
    # -------------------------------
    def answer_question(self, question, top_k=3, documents=None, role=None):
        try:
            if not self._vectorstore:
                return {
                    "answer": "No documents indexed yet.",
                    "sources": []
                }

            final_role = role.strip() if role else self.default_role

            state = self.graph.invoke({
                "question": question,
                "role": final_role,
                "top_k": top_k,
                "documents": documents,
            })

            return {
                "answer": state.get("answer", ""),
                "sources": state.get("sources", []),
            }

        except Exception:
            traceback.print_exc()
            return {
                "answer": "Internal error occurred",
                "sources": []
            }

    # -------------------------------
    # DOCUMENT LIST
    # -------------------------------
    def get_indexed_docs(self):
        return [
            {
                "name": d["name"],
                "type": d["type"],
                "size": d["size"]
            }
            for d in self.docs
        ]