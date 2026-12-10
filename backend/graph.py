"""
LangGraph workflow for DocumentQA.

Replaces the if/else routing in `DocumentQA.answer_question` with an explicit
state graph:

    classify ──► chitchat ───────────────────────────────► END
        │
        ├──► structured (Pandas) ──────────────► END
        │
        └──► retrieve ─► grade ──► generate ─────────────► END
                           │  ▲
                           ▼  │   (max MAX_RETRIES times)
                         rewrite
                           │
                           └──► not_found (no relevant chunks) ─► END

The RAG branch is *self-corrective*: if the retrieved chunks are judged not
relevant to the question, the query is rewritten by the LLM and retrieval is
retried before generating an answer.
"""
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

MAX_RETRIES = 1  # how many times we rewrite the query and retry retrieval


class QAContext(TypedDict):
    llm: Any


class QAState(TypedDict, total=False):
    # inputs
    question: str
    role: str
    top_k: int
    documents: Optional[List[str]]

    # routing / retrieval
    route: str
    search_query: str
    docs: List[Any]
    relevant: bool
    retries: int

    # outputs
    answer: str
    sources: List[Dict[str, Any]]

    # debugging: which nodes ran, in order
    trace: List[str]


def build_qa_graph(qa):
    """Build and compile the graph. `qa` is a DocumentQA instance."""

    def _t(state: QAState, name: str) -> List[str]:
        return state.get("trace", []) + [name]

    def model_for(runtime: Runtime[QAContext]):
        return runtime.context["llm"] if runtime.context else qa.llm

    # ---------------- nodes ----------------
    def classify(state: QAState) -> QAState:
        return {
            "route": qa._classify_query(state["question"], state.get("documents")),
            "search_query": state["question"],
            "retries": 0,
            "trace": _t(state, "classify"),
        }

    def chitchat(state: QAState, runtime: Runtime[QAContext]) -> QAState:
        res = qa._handle_chitchat(state["question"], state["role"], model_for(runtime))
        return {**res, "trace": _t(state, "chitchat")}

    def structured(state: QAState) -> QAState:
        res = qa._handle_dataframe_query(state["question"], state.get("documents"))
        return {**res, "trace": _t(state, "structured")}

    def retrieve(state: QAState) -> QAState:
        selected = state.get("documents")
        search_kwargs = {"k": state.get("top_k") or 3}
        if selected == []:
            return {"docs": [], "trace": _t(state, "retrieve")}
        metadata_filter = qa.excel_period_filter(state["question"], selected)
        if selected is not None:
            metadata_filter["source"] = {"$in": selected}
        if metadata_filter:
            # FAISS applies filters to candidates. Check all vectors before limiting the results.
            search_kwargs.update(filter=metadata_filter, fetch_k=qa._vectorstore.index.ntotal)
        retriever = qa._vectorstore.as_retriever(search_kwargs=search_kwargs)
        docs = retriever.invoke(state["search_query"])
        return {"docs": docs, "trace": _t(state, "retrieve")}

    def grade(state: QAState, runtime: Runtime[QAContext]) -> QAState:
        docs = state.get("docs", [])
        if not docs:
            return {"relevant": False, "trace": _t(state, "grade")}

        context = "\n\n".join(d.page_content for d in docs)
        prompt = (
            "You are grading retrieval quality.\n"
            "Does the CONTEXT contain information that helps answer the "
            "QUESTION? Reply with exactly one word: yes or no.\n\n"
            f"QUESTION: {state['question']}\n\nCONTEXT:\n{context}\n\nAnswer:"
        )
        verdict = str(model_for(runtime).invoke(prompt)).strip().lower()
        return {"relevant": verdict.startswith("yes"), "trace": _t(state, "grade")}

    def rewrite(state: QAState, runtime: Runtime[QAContext]) -> QAState:
        prompt = (
            "Rewrite the question below as a short, keyword-rich search query "
            "for finding it in financial documents. Reply with the query only.\n\n"
            f"QUESTION: {state['question']}\n\nQuery:"
        )
        new_query = str(model_for(runtime).invoke(prompt)).strip().strip('"') or state["question"]
        return {
            "search_query": new_query,
            "retries": state.get("retries", 0) + 1,
            "trace": _t(state, "rewrite"),
        }

    def generate(state: QAState, runtime: Runtime[QAContext]) -> QAState:
        docs = state["docs"]
        context = qa._format_context(docs)
        answer = model_for(runtime).invoke(
            qa.prompt.format(
                context=context, question=state["question"], role=state["role"]
            )
        )
        sources = [
            {
                "text": d.page_content[:1500],
                "source": d.metadata.get("source", "unknown"),
                "page": d.metadata.get("page"),
                "sheet": d.metadata.get("sheet"),
            }
            for d in docs
        ]
        return {"answer": answer, "sources": sources, "trace": _t(state, "generate")}

    def not_found(state: QAState) -> QAState:
        return {
            "answer": "No relevant information found.",
            "sources": [],
            "trace": _t(state, "not_found"),
        }

    # ---------------- routing functions ----------------
    def route_after_classify(state: QAState) -> str:
        route = state["route"]
        if route == "chitchat":
            return "chitchat"
        if route == "structured":
            return "structured"
        return "retrieve"

    def route_after_grade(state: QAState) -> str:
        if state.get("documents") == []:
            return "not_found"
        if state.get("relevant"):
            return "generate"
        if state.get("retries", 0) < MAX_RETRIES:
            return "rewrite"
        return "not_found"

    # ---------------- wiring ----------------
    g = StateGraph(QAState, context_schema=QAContext)
    for name, fn in [
        ("classify", classify),
        ("chitchat", chitchat),
        ("structured", structured),
        ("retrieve", retrieve),
        ("grade", grade),
        ("rewrite", rewrite),
        ("generate", generate),
        ("not_found", not_found),
    ]:
        g.add_node(name, fn)

    g.add_edge(START, "classify")
    g.add_conditional_edges(
        "classify",
        route_after_classify,
        {"chitchat": "chitchat", "structured": "structured", "retrieve": "retrieve"},
    )
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges(
        "grade",
        route_after_grade,
        {"generate": "generate", "rewrite": "rewrite", "not_found": "not_found"},
    )
    g.add_edge("rewrite", "retrieve")  # the retry loop
    for terminal in ("chitchat", "structured", "generate", "not_found"):
        g.add_edge(terminal, END)

    return g.compile()
