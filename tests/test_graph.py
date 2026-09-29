"""Tests for the LangGraph workflow. Uses a fake LLM / retriever, so no
Ollama or embedding model is needed."""
from types import SimpleNamespace

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

from backend.graph import build_qa_graph


class FakeLLM:
    """Returns scripted replies based on which prompt it sees."""
    def __init__(self, grade_replies):
        self.grade_replies = list(grade_replies)
        self.calls = []

    def invoke(self, prompt):
        self.calls.append(prompt)
        if "grading retrieval quality" in prompt:
            return self.grade_replies.pop(0)
        if "Rewrite the question" in prompt:
            return "total revenue fiscal year"
        return "FINAL ANSWER"


class FakeRetriever:
    def __init__(self, by_query):
        self.by_query, self.queries = by_query, []

    def invoke(self, q):
        self.queries.append(q)
        return self.by_query.get(q, self.by_query["*"])


def make_qa(grade_replies, by_query, route="rag"):
    retriever = FakeRetriever(by_query)
    qa = SimpleNamespace(
        llm=FakeLLM(grade_replies),
        prompt=PromptTemplate(
            template="{role}|{context}|{question}",
            input_variables=["context", "question", "role"],
        ),
        _vectorstore=SimpleNamespace(as_retriever=lambda **kw: retriever),
        _format_context=lambda docs: "\n".join(d.page_content for d in docs),
        _classify_query=lambda q: route,
        _handle_chitchat=lambda q, r: {"answer": "hi!", "sources": []},
        _handle_dataframe_query=lambda q: {"answer": "sum=42", "sources": []},
    )
    return qa, retriever


def run(qa, q="What was revenue?", **kw):
    g = build_qa_graph(qa)
    return g.invoke({"question": q, "role": "analyst", "top_k": 3, **kw})


DOC = Document(page_content="Revenue was 10M", metadata={"source": "a.pdf"})


def test_relevant_context_goes_straight_to_generate():
    qa, _ = make_qa(["yes"], {"*": [DOC]})
    out = run(qa)
    assert out["trace"] == ["classify", "retrieve", "grade", "generate"]
    assert out["answer"] == "FINAL ANSWER"
    assert out["sources"][0]["source"] == "a.pdf"


def test_irrelevant_context_triggers_rewrite_and_retry():
    qa, retriever = make_qa(["no", "yes"], {"*": [DOC]})
    out = run(qa)
    assert out["trace"] == [
        "classify", "retrieve", "grade", "rewrite", "retrieve", "grade", "generate"
    ]
    assert retriever.queries == ["What was revenue?", "total revenue fiscal year"]


def test_retries_are_capped_then_generates_with_best_docs():
    qa, retriever = make_qa(["no", "no"], {"*": [DOC]})
    out = run(qa)
    assert len(retriever.queries) == 2          # 1 original + MAX_RETRIES
    assert out["trace"][-1] == "generate"


def test_no_docs_after_retry_returns_not_found():
    qa, _ = make_qa([], {"*": []})
    out = run(qa)
    assert out["trace"][-1] == "not_found"
    assert out["answer"] == "No relevant information found."
    assert out["sources"] == []


def test_document_filter_is_applied():
    other = Document(page_content="x", metadata={"source": "b.pdf"})
    qa, _ = make_qa(["yes"], {"*": [DOC, other]})
    out = run(qa, documents=["a.pdf"])
    assert [s["source"] for s in out["sources"]] == ["a.pdf"]


def test_chitchat_and_structured_routes_skip_retrieval():
    qa, retriever = make_qa([], {"*": [DOC]}, route="chitchat")
    out = run(qa, q="hello")
    assert out["trace"] == ["classify", "chitchat"] and out["answer"] == "hi!"

    qa, retriever = make_qa([], {"*": [DOC]}, route="structured")
    out = run(qa, q="total sales")
    assert out["trace"] == ["classify", "structured"] and out["answer"] == "sum=42"
    assert retriever.queries == []
