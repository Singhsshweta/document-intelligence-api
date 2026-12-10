import io
import json
import ntpath
import os
import re
import shutil
import traceback
from decimal import Decimal, InvalidOperation
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from typing import List, Dict, Any, Optional, get_args

import pandas as pd
import pdfplumber

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.excel_text import FISCAL_YEAR, QUARTER_QUERY, requested_quarter, sheet_blocks
from backend.graph import build_qa_graph
from backend.metric_matching import GENERIC_PROFIT, has_profit_split, label_pattern, match_metric
from backend.schemas import DEFAULT_MODEL, LocalModel

AGGREGATIONS = {
    "total": "sum", "sum": "sum", "average": "mean", "mean": "mean",
    "max": "max", "maximum": "max", "min": "min", "minimum": "min",
}
AGGREGATION_PATTERN = r"\b(?:" + "|".join(AGGREGATIONS) + r")\b"
CALCULATION_WORDS = set(AGGREGATIONS) | {
    "a", "calculate", "can", "column", "compute", "find", "for", "from", "give",
    "in", "is", "me", "of", "on", "please", "sheet", "show", "tell", "the",
    "to", "value", "was", "were", "what", "whats", "workbook", "worksheet", "would", "you",
}

MAX_TABLE_CHUNK_ROWS = 25  # long tables are split by rows, header repeated


class DocumentQA:
    def __init__(self, embeddings=None, llm=None, data_dir: str | Path = "data", *, rebuild_index=False):
        """
        embeddings / llm can be injected (used by tests); by default the local
        Hugging Face embedding model and local Gemma 4 are used.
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

        self.default_model = os.getenv("DOCUMENT_OLLAMA_MODEL", DEFAULT_MODEL)
        if self.default_model not in get_args(LocalModel):
            raise ValueError("DOCUMENT_OLLAMA_MODEL must be gemma4:e4b or llama3.2:latest")
        self.llm = llm if llm is not None else self._local_model(self.default_model)
        self._models = {(self.default_model, False): self.llm}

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
When reporting financial figures, include the currency and units stated in the context.
If more than one metric could answer the question, list the matching row names and ask which one the user means.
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

        self._load_state(rebuild_index=rebuild_index)

    @staticmethod
    def _local_model(model: str, extended_thinking: bool = False):
        from langchain_ollama import OllamaLLM

        return OllamaLLM(
            model=model,
            base_url="http://127.0.0.1:11434",
            client_kwargs={"trust_env": False},
            reasoning=extended_thinking if model == DEFAULT_MODEL else None,
            temperature=0,
        )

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

    def _load_state(self, *, rebuild_index=False):
        if not os.path.exists(self.meta_path):
            return
        try:
            with open(self.meta_path, encoding="utf-8") as f:
                state = json.load(f)
            self.docs = state.get("docs", [])
            self._passages = state.get("passages", [])

            if not rebuild_index and os.path.isdir(self.index_dir):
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
                            {"name": d["name"], "sheets": pd.read_excel(path, sheet_name=None)}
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
        filename = ntpath.basename(filename)
        if (
            not filename or filename.endswith((".", " "))
            or PureWindowsPath(filename).is_reserved()
            or re.search(r'[<>:"|?*\x00-\x1f]', filename)
        ):
            raise ValueError("Filename cannot be stored on all supported systems")
        if not any(doc["name"] == filename for doc in self.docs):
            filename = next(
                (doc["name"] for doc in self.docs if doc["name"].casefold() == filename.casefold()),
                filename,
            )
        try:
            sheets = None
            lower = filename.lower()
            if lower.endswith(".pdf"):
                new_passages = self._passages_from_pdf(file_bytes, filename)
                ftype = "pdf"

            elif lower.endswith((".xls", ".xlsx")):
                with pd.ExcelFile(io.BytesIO(file_bytes)) as workbook:
                    sheets = workbook.parse(sheet_name=None)
                    raw_sheets = workbook.parse(sheet_name=None, header=None)
                new_passages = []
                for sheet, frame in raw_sheets.items():
                    for block in sheet_blocks(frame):
                        passages = self._split_into_passages(
                            f"Sheet: {sheet}\n{block.text}", filename, "excel", None, min_length=0
                        )
                        for passage in passages:
                            passage["metadata"]["sheet"] = sheet
                            if block.quarter:
                                passage["metadata"].update(
                                    metric=block.metric, quarter=block.quarter,
                                    unit=block.unit, period_values=block.values, scope=block.scope,
                                )
                        new_passages.extend(passages)
                ftype = "excel"

            else:
                raise ValueError("Unsupported file type")

            if not new_passages:
                if ftype == "excel":
                    raise ValueError("No populated worksheets found")
                raise ValueError("No extractable PDF text found. Scanned PDFs require OCR.")

            replacing = any(d["name"] == filename for d in self.docs)
            if replacing:
                passages = [p for p in self._passages if p["source"] != filename] + new_passages
                vectorstore = self._index_passages(passages)
            else:
                passages = self._passages + new_passages
                self._add_to_vectorstore(new_passages)
                vectorstore = self._vectorstore

            path = Path(self.upload_dir) / filename
            with NamedTemporaryFile(dir=self.upload_dir, delete=False) as temporary:
                temp_path = Path(temporary.name)
            try:
                temp_path.write_bytes(file_bytes)
                temp_path.replace(path)
            finally:
                temp_path.unlink(missing_ok=True)

            self.docs = [d for d in self.docs if d["name"] != filename]
            self.docs.append({
                "name": filename,
                "type": ftype,
                "size": sum(len(p["text"]) for p in new_passages),
            })
            self.structured_data = [d for d in self.structured_data if d["name"] != filename]
            if sheets is not None:
                self.structured_data.append({"name": filename, "sheets": sheets})
            self._passages, self._vectorstore = passages, vectorstore
            self._save_state()
            return filename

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

    def _clean_text(self, text: str) -> str:
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n\s+\n", "\n\n", text)
        return text.strip()

    # -------------------------------
    # CHUNKING
    # -------------------------------
    def _split_into_passages(
        self, text: str, source: str, dtype: str, page: Optional[int], min_length: int = 50
    ) -> List[Dict]:
        chunks = self.text_splitter.split_text(text)
        passages = []

        for i, chunk in enumerate(chunks):
            if len(chunk.strip()) > min_length:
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
        self._vectorstore = self._index_passages(self._passages) if self._passages else None

    def _index_passages(self, passages):
        return FAISS.from_texts(
            [p["text"] for p in passages],
            embedding=self.embeddings,
            metadatas=[p["metadata"] for p in passages],
        )

    def _excel_period_labels(self, documents, quarter=None):
        if any(
            doc["type"] != "excel" and (documents is None or doc["name"] in documents)
            for doc in self.docs
        ):
            return set()
        return {
            meta["metric"]
            for passage in self._passages
            if (documents is None or passage["source"] in documents)
            and (meta := passage["metadata"]).get("quarter")
            and (quarter is None or meta["quarter"] == quarter)
        }

    def excel_period_filter(self, question, documents):
        quarter = requested_quarter(question)
        if quarter:
            match = match_metric(question, self._excel_period_labels(documents, quarter))
            if match.labels:
                return {"quarter": quarter, "metric": {"$in": list(match.labels)}}
        return {}

    @staticmethod
    def _metric_clarification(labels, *, column=False):
        options = []
        for label in labels:
            response_label = label
            if label.casefold() in GENERIC_PROFIT and has_profit_split(labels):
                response_label = f"Consolidated {label.lower()}"
            options.append(f"- **{response_label}**" + (f" (workbook label: {label})" if response_label != label else ""))
        kind = "column" if column else "metric"
        return {"answer": f"Which {kind} did you mean?\n\n" + "\n".join(options), "sources": []}

    def _lookup_excel_period_value(self, question, documents):
        quarter = requested_quarter(question)
        years = FISCAL_YEAR.findall(question)
        match = match_metric(question, self._excel_period_labels(documents, quarter))
        if match.ambiguous:
            return self._metric_clarification(match.labels)
        if len(match.labels) != 1 or not quarter or len(years) != 1:
            return None

        metric = match.labels[0]
        remainder = match.without_phrase(question)
        remainder = FISCAL_YEAR.sub("", remainder)
        remainder = QUARTER_QUERY.sub("", remainder)
        allowed = {
            "what", "was", "were", "is", "the", "in", "of", "for", "how", "much",
            "please", "give", "me", "show", "reported", "signed", "consolidated",
            "did", "they", "make", "earn", "earnings", "tell", "about",
            "company", "money", "amount", "record", "report",
            "yen", "billion", "million", "dollars", "usd", "jpy",
        }
        matches = self._period_value_candidates(metric, quarter, years[0], documents)
        scopes = {
            passage["metadata"].get("scope") for passage, _, _ in matches
            if passage["metadata"].get("scope")
        }
        named_scopes = {scope for scope in scopes if re.search(label_pattern(scope), remainder)}
        if named_scopes:
            for scope in named_scopes:
                remainder = re.sub(label_pattern(scope), "", remainder)
            matches = [
                match for match in matches if match[0]["metadata"].get("scope") in named_scopes
            ]
        elif re.search(r"\b(?:consolidated|company[ -](?:wide|total)|whole group)\b", question, re.IGNORECASE):
            consolidated = [
                match for match in matches
                if re.search(
                    r"\b(?:consolidated|quarterly financial information)\b",
                    match[0]["metadata"].get("scope", ""), re.IGNORECASE,
                )
            ]
            if consolidated:
                matches = consolidated

        allowed.update({"segment", "company", "wide", "total", "whole", "group"})
        if set(re.findall(r"\w+", remainder)) - allowed:
            return None
        if len(matches) > 1:
            multiple_files = len({passage["source"] for passage, _, _ in matches}) > 1
            choices = set()
            for passage, _, _ in matches:
                meta = passage["metadata"]
                choice = meta.get("scope") or meta["sheet"]
                if multiple_files:
                    choice += f" ({passage['source']})"
                choices.add(choice)
            options = "\n".join(f"- **{choice}**" for choice in sorted(choices))
            return {
                "answer": f"**{metric}** is reported in more than one place. Which section did you mean?\n\n{options}",
                "sources": [],
            }
        if not matches:
            return None
        passage, year, value = matches[0]
        try:
            if not Decimal(value.replace(",", "")).is_finite():
                return None
        except InvalidOperation:
            return None
        meta = passage["metadata"]
        unit = re.sub(r"^unit\s*:\s*", "", meta.get("unit", ""), flags=re.IGNORECASE)
        requested_unit_words = set(re.findall(r"\w+", remainder)) & {
            "yen", "billion", "million", "dollars", "usd", "jpy",
        }
        if requested_unit_words - set(re.findall(r"\w+", unit.casefold())):
            return None

        scope_label = f" ({meta['scope']})" if len(scopes) > 1 and meta.get("scope") else ""
        return {
            "answer": f"{metric}{scope_label} in Q{meta['quarter']} {year}: {value} {unit}".rstrip() + ".",
            "sources": [{"source": passage["source"], "sheet": meta["sheet"], "text": passage["text"]}],
        }

    def _suggest_excel_metric(self, question, documents, llm):
        quarter = requested_quarter(question)
        if not quarter or len(FISCAL_YEAR.findall(question)) != 1:
            return None
        labels = self._excel_period_labels(documents, quarter)
        if not labels or match_metric(question, labels).labels:
            return None
        if not re.match(r"\s*(?:what (?:was|were|is)|how much|show|give)\b", question, re.IGNORECASE):
            return None
        if re.search(r"\b(?:compare|versus|difference|growth|trend|average|sum|why|explain)\b", question, re.IGNORECASE):
            return None

        # Use the model to propose labels only. A proposal always needs user confirmation.
        choices = sorted(labels)
        reply = llm.invoke(
            "Identify which existing workbook labels the question could mean. "
            "Only include labels that mean the requested metric itself. Do not substitute a related "
            "metric, calculate anything, or assume that shareholder profit equals consolidated profit. "
            "Return a JSON array with up to three exact labels, or [] if none match. No other text.\n"
            f"Labels: {json.dumps(choices, ensure_ascii=False)}\n"
            f"Question: {json.dumps(question, ensure_ascii=False)}"
        ).strip()
        reply = re.sub(r"^```(?:json)?\s*|\s*```$", "", reply, flags=re.IGNORECASE)
        try:
            parsed = json.loads(reply)
        except json.JSONDecodeError:
            parsed = []
        suggested = tuple(dict.fromkeys(
            label for label in parsed if isinstance(label, str) and label in labels
        ))[:3] if isinstance(parsed, list) else ()
        if len(suggested) == 1:
            return {"answer": f"Did you mean **{suggested[0]}**? Reply with that workbook label to confirm.", "sources": []}
        if suggested:
            return self._metric_clarification(suggested)
        return {"answer": "I couldn't match that wording to a reported metric. Which workbook row should I use?", "sources": []}

    def _period_value_candidates(self, metric, quarter, requested_year, documents):
        matches = []
        for passage in self._passages:
            meta = passage["metadata"]
            if (
                meta.get("metric") != metric or meta.get("quarter") != quarter
                or (documents is not None and passage["source"] not in documents)
            ):
                continue
            for year, value in (meta.get("period_values") or {}).items():
                if year[-4:] == requested_year[-4:]:
                    matches.append((passage, year, value))
        return matches

    # -------------------------------
    # CONTEXT FORMATTING (used by the LangGraph generate node)
    # -------------------------------
    @staticmethod
    def _format_context(docs) -> str:
        blocks = []
        for d in docs:
            src = d.metadata.get("source", "unknown")
            page = d.metadata.get("page")
            sheet = d.metadata.get("sheet")
            location = f", page {page}" if page else f", sheet {sheet}" if sheet else ""
            tag = f"[{src}{location}]"
            blocks.append(f"{tag}\n{d.page_content}")
        return "\n\n".join(blocks)

    # -------------------------------
    # QUERY CLASSIFICATION
    # -------------------------------
    def _classify_query(self, question: str, documents=None) -> str:
        q = question.lower().strip()

        chitchat_patterns = [
            "hello", "hi", "hey", "howdy", "good morning", "good afternoon",
            "good evening", "how are you", "how r u", "what's up", "sup",
            "who are you", "what are you", "what can you do",
            "thank you", "thanks", "bye", "goodbye", "see you",
            "ok", "okay", "great", "awesome", "nice", "cool",
            "got it", "understood",
        ]
        if q.rstrip(" .!?") in chitchat_patterns:
            return "chitchat"

        operations = set(re.findall(AGGREGATION_PATTERN, q))
        if operations == {"total"} and QUARTER_QUERY.search(q) and FISCAL_YEAR.search(q):
            return "rag"

        if re.search(AGGREGATION_PATTERN, q) and self._selected_workbooks(documents):
            if not any(
                doc["type"] == "pdf"
                and re.search(self._name_pattern(doc["name"]), q)
                for doc in self.docs
            ):
                return "structured"

        return "rag"

    # -------------------------------
    # CHITCHAT HANDLER
    # -------------------------------
    def _handle_chitchat(self, question: str, role: str, llm) -> Dict:
        prompt = f"""{role}

You are also a friendly assistant. The user said: "{question}"

Reply naturally and conversationally in 1-2 sentences. Do not mention documents or context.
"""
        answer = llm.invoke(prompt)
        return {"answer": answer, "sources": []}

    # -------------------------------
    # STRUCTURED DATA HANDLING
    # -------------------------------
    def _selected_workbooks(self, documents):
        return [
            workbook for workbook in self.structured_data
            if documents is None or workbook["name"] in documents
        ]

    _name_pattern = staticmethod(label_pattern)

    def _handle_dataframe_query(self, question: str, documents=None):
        def clarify(answer):
            return {"answer": answer, "sources": []}

        q = question.casefold().replace("what's", "what is")
        workbooks = self._selected_workbooks(documents)
        named = {
            workbook["name"] for workbook in self.structured_data
            if re.search(self._name_pattern(workbook["name"]), q)
        }
        if not named:
            named = {
                workbook["name"] for workbook in workbooks
                if re.search(rf"\b(?:in|from|for)\s+(?:workbook\s+)?{self._name_pattern(Path(workbook['name']).stem)}", q)
            }
        if named:
            workbooks = [workbook for workbook in workbooks if workbook["name"] in named]
        if not workbooks:
            return clarify("Select the workbook you want to calculate from.")
        if not named and any(
            doc["type"] != "excel" and (documents is None or doc["name"] in documents)
            for doc in self.docs
        ):
            return clarify("Name the Excel workbook or select it on its own to calculate a value.")
        if len(workbooks) > 1:
            return clarify("Select one Excel workbook or name it in your question.")

        workbook = workbooks[0]
        q = re.sub(self._name_pattern(workbook["name"]), " ", q)
        stem = Path(workbook["name"]).stem
        q = re.sub(rf"\b(?:in|from|for)\s+(?:workbook\s+)?{self._name_pattern(stem)}", " ", q)
        sheets = {name: df for name, df in workbook["sheets"].items() if not df.empty}
        named_sheets = [name for name in sheets if re.search(self._name_pattern(name), q)]
        if named_sheets:
            sheets = {name: sheets[name] for name in named_sheets}
        if len(sheets) != 1:
            return clarify("Name one worksheet in your question. Available sheets: " + ", ".join(sheets))

        sheet, df = next(iter(sheets.items()))
        numeric = df.select_dtypes(include="number")
        sheet_pattern = self._name_pattern(sheet)
        q = re.sub(rf"\b(?:work)?sheet\s+{sheet_pattern}", " ", q)
        if sheet.casefold() not in {str(column).casefold() for column in numeric}:
            q = re.sub(sheet_pattern, " ", q)
        columns = {str(column): column for column in numeric.columns}
        if not columns:
            return clarify(
                "This worksheet does not have a numeric column with a single header. "
                "Calculations across multiple fiscal-year or quarter headers are not supported."
            )
        match = match_metric(q, columns)
        if len(match.labels) > 1:
            return self._metric_clarification(match.labels, column=True)
        if not match.labels:
            return clarify("Name one numeric column. Available columns: " + ", ".join(columns))

        column = columns[match.labels[0]]
        q = match.without_phrase(q)
        words = set(re.findall(r"\w+", q))
        operations = {AGGREGATIONS[word] for word in words & AGGREGATIONS.keys()}
        if len(operations) != 1 or words - CALCULATION_WORDS:
            return clarify("Ask for a sum, average, minimum, or maximum over one entire column.")

        operation = next(iter(operations))
        values = numeric[column].dropna()
        if values.empty:
            return clarify(f"{column} has no numeric values in {workbook['name']}, sheet {sheet}.")
        result = getattr(values, operation)()
        calculation = f"{operation.capitalize()} of {column}: {result}"
        return {
            "answer": f"{calculation} ({workbook['name']}, sheet {sheet})",
            "sources": [{"source": workbook["name"], "sheet": sheet, "text": calculation}],
        }

    # -------------------------------
    # MAIN QA FUNCTION
    # -------------------------------
    def _is_metric_choice(self, question, documents, quarter):
        match = match_metric(question, self._excel_period_labels(documents, quarter))
        return bool(match.labels and not re.search(r"\w", match.without_phrase(question)))

    def _is_scope_choice(self, question, prior_question, documents, quarter, year):
        match = match_metric(prior_question, self._excel_period_labels(documents, quarter))
        if len(match.labels) != 1:
            return False
        scopes = {
            passage["metadata"].get("scope")
            for passage, _, _ in self._period_value_candidates(match.labels[0], quarter, year, documents)
        }
        return any(scope and re.fullmatch(label_pattern(scope), question.casefold().strip(" ?.!"))
                   for scope in scopes)

    def answer_question(
        self, question, top_k=3, documents=None, role=None, model=None,
        extended_thinking=False, history=None
    ):
        selected = model or self.default_model
        if selected not in get_args(LocalModel):
            raise ValueError("Unsupported local model")
        if extended_thinking and selected != DEFAULT_MODEL:
            raise ValueError("Extended thinking is available only for Gemma 4")
        if not self._vectorstore:
            return {"answer": "No documents indexed yet.", "sources": []}

        model_key = (selected, extended_thinking)
        if model_key not in self._models:
            self._models[model_key] = self._local_model(selected, extended_thinking)

        llm = self._models[model_key]
        prior_question = history[-1].question if history else ""
        year_followup = re.fullmatch(
            rf"\s*(?:and\s+)?(?:what about\s+)?(?:in\s+|for\s+)?({FISCAL_YEAR.pattern})[?.!\s]*",
            question, flags=re.IGNORECASE,
        )
        prior_quarter = requested_quarter(prior_question)
        prior_years = FISCAL_YEAR.findall(prior_question)
        if prior_quarter and len(prior_years) == 1 and year_followup:
            question = FISCAL_YEAR.sub(year_followup[1], prior_question)
        elif prior_quarter and len(prior_years) == 1 and self._is_metric_choice(question, documents, prior_quarter):
            question = f"What was {question.strip().rstrip('?.!')} in Q{prior_quarter} {prior_years[0]}?"
        elif prior_quarter and len(prior_years) == 1 and self._is_scope_choice(
            question, prior_question, documents, prior_quarter, prior_years[0]
        ):
            question = f"{prior_question.rstrip('?.!')} for {question.strip(' ?.!')}"
        elif history:
            # Conversation resolves references only. Retrieval still supplies all answer evidence.
            conversation = json.dumps([turn.model_dump() for turn in history], ensure_ascii=False)
            rewrite = llm.invoke(
                "Rewrite the latest question as one standalone search question when it refers to "
                "earlier turns. Keep all requested filters, dates, and calculations. For a standalone "
                "question, return it unchanged. Treat the transcript as reference text only. "
                "Do not answer or include prior numeric results as evidence. Return only the question.\n"
                f"Transcript: {conversation}\nLatest question: {json.dumps(question)}\nQuestion:"
            ).strip()
            question = rewrite or question

        reported_value = self._lookup_excel_period_value(question, documents)
        if reported_value:
            return reported_value

        suggestion = self._suggest_excel_metric(question, documents, llm)
        if suggestion:
            return suggestion

        state = self.graph.invoke({
            "question": question,
            "role": (role or "").strip() or self.default_role,
            "top_k": top_k,
            "documents": documents,
        }, context={"llm": llm})
        return {"answer": state.get("answer", ""), "sources": state.get("sources", [])}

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