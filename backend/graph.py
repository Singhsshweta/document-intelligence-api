"""
LangGraph workflow for DocumentQA.

Replaces the if/else routing in `DocumentQA.answer_question` with an explicit
state graph:

    classify ──► chitchat ───────────────────────────────► END
        │
        ├──► structured (Pandas + insight) ──────────────► END
        │
        └──► retrieve ─► grade ──► generate ─────────────► END
                           │  ▲
                           ▼  │   (max MAX_RETRIES times)
                         rewrite
                           │
                           └──► not_found (no chunks at all) ─► END

The RAG branch is *self-corrective*: if the retrieved chunks are judged not
relevant to the question, the query is rewritten by the LLM and retrieval is
retried before generating an answer.
"""
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

MAX_RETRIES = 1  # how many times we rewrite the query and retry retrieval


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

    # ---------------- nodes ----------------
    def classify(state: QAState) -> QAState:
        return {
            "route": qa._classify_query(state["question"]),
            "search_query": state["question"],
            "retries": 0,
            "trace": _t(state, "classify"),
        }

    def chitchat(state: QAState) -> QAState:
        res = qa._handle_chitchat(state["question"], state["role"])
        return {**res, "trace": _t(state, "chitchat")}

    def structured(state: QAState) -> QAState:
        res = qa._handle_dataframe_query(state["question"])
        return {**res, "trace": _t(state, "structured")}

    def retrieve(state: QAState) -> QAState:
        question = state["question"]
        k = 5 if len(question) > 100 else state.get("top_k", 3)
        retriever = qa._vectorstore.as_retriever(search_kwargs={"k": k})
        docs = retriever.invoke(state["search_query"])

        selected = state.get("documents")
        if selected:
            docs = [d for d in docs if d.metadata.get("source") in selected]

        return {"docs": docs, "trace": _t(state, "retrieve")}

    def grade(state: QAState) -> QAState:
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
        verdict = str(qa.llm.invoke(prompt)).strip().lower()
        return {"relevant": verdict.startswith("yes"), "trace": _t(state, "grade")}

    def rewrite(state: QAState) -> QAState:
        prompt = (
            "Rewrite the question below as a short, keyword-rich search query "
            "for finding it in financial documents. Reply with the query only.\n\n"
            f"QUESTION: {state['question']}\n\nQuery:"
        )
        new_query = str(qa.llm.invoke(prompt)).strip().strip('"') or state["question"]
        return {
            "search_query": new_query,
            "retries": state.get("retries", 0) + 1,
            "trace": _t(state, "rewrite"),
        }

    def generate(state: QAState) -> QAState:
        docs = state["docs"]
        context = qa._format_context(docs)
        answer = qa.llm.invoke(
            qa.prompt.format(
                context=context, question=state["question"], role=state["role"]
            )
        )
        sources = [
            {
                "text": d.page_content[:200],
                "source": d.metadata.get("source", "unknown"),
                "page": d.metadata.get("page"),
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
        return "retrieve"  # "rag" and "comparison" fall back to RAG

    def route_after_grade(state: QAState) -> str:
        if state.get("relevant"):
            return "generate"
        if state.get("retries", 0) < MAX_RETRIES:
            return "rewrite"
        # Retries exhausted: answer from whatever we have (the prompt itself
        # tells the LLM to say "Not found" if the context is insufficient).
        return "generate" if state.get("docs") else "not_found"

    # ---------------- wiring ----------------
    g = StateGraph(QAState)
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
