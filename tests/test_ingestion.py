"""Ingestion tests: table-aware PDF extraction, page numbers, persistence."""
import io

import pytest
from langchain_core.embeddings.fake import DeterministicFakeEmbedding
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet

from backend.qa import DocumentQA


class FakeLLM:
    def invoke(self, prompt):
        return "yes" if "grading retrieval quality" in prompt else "Net profit was 1,250."


def make_pdf() -> bytes:
    buf = io.BytesIO()
    st = getSampleStyleSheet()["Normal"]
    table = Table(
        [["Particulars", "FY24", "FY23"],
         ["Revenue", "12,400", "10,900"],
         ["Net profit", "1,250", "980"]],
        style=TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]),
    )
    SimpleDocTemplate(buf, pagesize=A4).build([
        Paragraph("Management discussion. The company grew steadily during the "
                  "year, supported by strong demand across all segments.", st),
        PageBreak(),
        Paragraph("Consolidated statement of profit and loss for the year ended "
                  "31 March 2024, all figures in INR lakhs.", st),
        table,
    ])
    return buf.getvalue()


@pytest.fixture
def qa(tmp_path):
    return DocumentQA(
        embeddings=DeterministicFakeEmbedding(size=32),
        llm=FakeLLM(),
        data_dir=str(tmp_path / "data"),
    )


def test_table_extracted_as_markdown_with_page_number(qa):
    qa.add_file("report.pdf", make_pdf())
    tables = [p for p in qa._passages if p["metadata"]["type"] == "table"]
    assert len(tables) == 1
    assert tables[0]["metadata"]["page"] == 2
    assert "| Net profit | 1,250 | 980 |" in tables[0]["text"]
    assert "| Particulars | FY24 | FY23 |" in tables[0]["text"]


def test_table_numbers_not_duplicated_in_prose_chunks(qa):
    qa.add_file("report.pdf", make_pdf())
    prose = [p for p in qa._passages if p["metadata"]["type"] == "pdf"]
    assert prose and all("1,250" not in p["text"] for p in prose)
    assert {p["metadata"]["page"] for p in prose} == {1, 2}


def test_answer_returns_page_level_sources(qa):
    qa.add_file("report.pdf", make_pdf())
    res = qa.answer_question("What was net profit?", top_k=5)
    assert res["answer"]
    assert all("page" in s for s in res["sources"])
    assert {s["page"] for s in res["sources"]} <= {1, 2}


def test_state_survives_restart(qa, tmp_path):
    qa.add_file("report.pdf", make_pdf())
    n = len(qa._passages)

    reloaded = DocumentQA(
        embeddings=DeterministicFakeEmbedding(size=32),
        llm=FakeLLM(),
        data_dir=str(tmp_path / "data"),
    )
    assert [d["name"] for d in reloaded.get_indexed_docs()] == ["report.pdf"]
    assert len(reloaded._passages) == n
    res = reloaded.answer_question("net profit", top_k=3)
    assert res["sources"]


def test_reupload_replaces_and_delete_and_clear(qa):
    qa.add_file("report.pdf", make_pdf())
    n = len(qa._passages)
    qa.add_file("report.pdf", make_pdf())          # same name -> replaced, not doubled
    assert len(qa._passages) == n and len(qa.docs) == 1

    qa.delete_file("report.pdf")
    assert qa.docs == [] and qa._vectorstore is None
    assert qa.answer_question("anything")["answer"] == "No documents indexed yet."

    qa.add_file("report.pdf", make_pdf())
    qa.clear()
    assert qa.docs == [] and qa._passages == []


def test_unsupported_and_empty_files_rejected(qa):
    with pytest.raises(ValueError):
        qa.add_file("notes.txt", b"hello")
