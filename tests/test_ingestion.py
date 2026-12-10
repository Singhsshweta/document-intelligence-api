"""Ingestion tests: table-aware PDF extraction, page numbers, persistence."""
import io

import pandas as pd
import pytest
from pdfplumber.utils.exceptions import PdfminerException
from langchain_core.embeddings.fake import DeterministicFakeEmbedding
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet

from backend.excel_text import sheet_blocks
from backend.qa import DocumentQA
from backend.schemas import ChatTurn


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



def make_workbook(**sheets):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, values in sheets.items():
            pd.DataFrame(values).to_excel(writer, sheet_name=name, index=False)
    return buffer.getvalue()


def test_aggregate_uses_selected_workbook_sheet_and_column_after_restart(qa):
    qa.add_file("north.xlsx", make_workbook(
        Current={"Revenue": [10, 20], "Cost": [3, 4]},
        Prior={"Revenue": [1, 2]},
    ))
    qa.add_file("south.xlsx", make_workbook(Current={"Revenue": [100, 200]}))
    reloaded = DocumentQA(embeddings=qa.embeddings, llm=qa.llm, data_dir=qa.data_dir)

    result = reloaded.answer_question("Total revenue in Current", documents=["north.xlsx"])
    assert result["answer"] == "Sum of Revenue: 30 (north.xlsx, sheet Current)"
    assert result["sources"] == [{
        "source": "north.xlsx", "sheet": "Current", "text": "Sum of Revenue: 30",
    }]
    assert "Select one Excel workbook" in reloaded.answer_question("Total revenue")["answer"]
    assert "Name one worksheet" in reloaded.answer_question(
        "Total revenue", documents=["north.xlsx"]
    )["answer"]
    assert "Select the workbook" in reloaded.answer_question(
        "Total revenue in north.xlsx", documents=["south.xlsx"]
    )["answer"]
    assert "entire column" in reloaded.answer_question(
        "Average revenue in Current by region", documents=["north.xlsx"]
    )["answer"]


def test_rag_recovers_selected_passage_below_default_candidate_limit(qa):
    query = "Describe the financial outlook"
    passages = [
        {"text": query, "metadata": {"source": "unselected.pdf", "page": page}}
        for page in range(1, 26)
    ]
    passages.append({
        "text": "Management expects revenue to grow.",
        "metadata": {"source": "selected.pdf", "page": 2},
    })
    qa._add_to_vectorstore(passages)
    assert qa.answer_question(query, top_k=1)["sources"][0]["source"] == "unselected.pdf"

    result = qa.answer_question(query, top_k=1, documents=["selected.pdf"])
    assert [source["source"] for source in result["sources"]] == ["selected.pdf"]
    assert qa.answer_question(query, documents=[])["sources"] == []
    assert qa.answer_question(query, documents=["missing.pdf"])["sources"] == []


def test_invalid_replacement_preserves_original_document(qa):
    original = make_pdf()
    qa.add_file("report.pdf", original)
    with pytest.raises(PdfminerException):
        qa.add_file("report.pdf", b"not a PDF")
    assert [doc["name"] for doc in qa.get_indexed_docs()] == ["report.pdf"]
    assert qa.answer_question("Net profit", documents=["report.pdf"])["sources"]



def test_pdf_total_stays_in_rag_when_a_workbook_is_indexed(qa):
    qa.add_file("report.pdf", make_pdf())
    qa.add_file("north.xlsx", make_workbook(Current={"Revenue": [10, 20]}))

    result = qa.answer_question("What was the total revenue?", documents=["report.pdf"])
    assert result["sources"]
    assert {source["source"] for source in result["sources"]} == {"report.pdf"}
    assert "Name the Excel workbook" in qa.answer_question("What was the total revenue?")["answer"]


def test_model_and_thinking_choices_apply_to_only_the_current_question(tmp_path, monkeypatch):
    class NamedLLM:
        def __init__(self, name, extended_thinking=False):
            self.name = f"{name} with thinking" if extended_thinking else name

        def invoke(self, prompt):
            return "yes" if "grading retrieval quality" in prompt else self.name

    monkeypatch.delenv("DOCUMENT_OLLAMA_MODEL", raising=False)
    monkeypatch.setattr(DocumentQA, "_local_model", staticmethod(NamedLLM))
    qa = DocumentQA(embeddings=DeterministicFakeEmbedding(size=32), data_dir=tmp_path)
    qa.add_file("report.pdf", make_pdf())
    question = "What was net profit in FY24?"

    for model, thinking, expected in [
        (None, False, "gemma4:e4b"),
        (None, True, "gemma4:e4b with thinking"),
        ("llama3.2:latest", False, "llama3.2:latest"),
        (None, False, "gemma4:e4b"),
    ]:
        result = qa.answer_question(
            question, documents=["report.pdf"], model=model, extended_thinking=thinking
        )
        assert result["answer"] == expected
        assert {source["source"] for source in result["sources"]} == {"report.pdf"}

    with pytest.raises(ValueError, match="only for Gemma 4"):
        qa.answer_question(question, model="llama3.2:latest", extended_thinking=True)



def test_follow_up_retrieves_fresh_evidence_from_selected_document(qa, monkeypatch):
    qa.add_file("report.pdf", make_pdf())
    qa.add_file("other.pdf", make_pdf())
    calls = []

    def invoke(prompt):
        calls.append(prompt)
        if "Rewrite the latest question" in prompt:
            assert 'What was net profit in FY24?' in prompt
            assert 'And in FY23?' in prompt
            return "What was net profit in FY23?"
        if "grading retrieval quality" in prompt:
            assert "What was net profit in FY23?" in prompt
            return "yes"
        assert "Previous answer marker" not in prompt
        return "980 INR lakhs."

    monkeypatch.setattr(qa.llm, "invoke", invoke)
    result = qa.answer_question(
        "And in FY23?", documents=["report.pdf"],
        history=[ChatTurn(question="What was net profit in FY24?", answer="Previous answer marker")],
    )
    assert len(calls) == 3
    assert result["answer"] == "980 INR lakhs."
    assert {source["source"] for source in result["sources"]} == {"report.pdf"}



def test_upload_uses_portable_filename_and_replaces_case_variants(qa):
    name = qa.add_file(r"C:\reports\Quarterly.pdf", make_pdf())
    assert name == "Quarterly.pdf"
    assert qa.add_file("quarterly.PDF", make_pdf()) == name
    assert [doc["name"] for doc in qa.get_indexed_docs()] == [name]


@pytest.mark.parametrize("name", ["CON.pdf", "report:copy.pdf", "period.pdf."])
def test_upload_rejects_names_that_cannot_be_stored_on_windows(qa, name):
    with pytest.raises(ValueError, match="Filename cannot"):
        qa.add_file(name, make_pdf())



def test_excel_passages_keep_quarter_year_unit_and_revenue_value(qa):
    buf = io.BytesIO()
    rows = [
        ["Quarterly statement", None, None, None, None],
        [None, "1st Quarter", None, "2nd Quarter", None],
        ["Unit : billion yen", "FY2024", "FY2025", "FY2024", "FY2025"],
        ["Total revenues", 100, 150, 220, None],
        ["Net profit", 30, 40, 45, None],
        ["Net profit attributable to Example", 25, 32, 38, None],
        ["Net profit attributable to non-controlling interests", 5, 8, 7, None],
    ]
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="IFRS", index=False, header=False)
    qa.add_file("financials.xlsx", buf.getvalue())

    quarters = [passage["text"] for passage in qa._passages if "Total revenues" in passage["text"]]
    assert len(quarters) == 2
    assert "Q1" in quarters[0] and "billion yen" in quarters[0]
    assert "FY2025 = 150" in quarters[0]
    assert "Q2" in quarters[1] and "FY2024 = 220" in quarters[1]
    assert "nan" not in " ".join(quarters)
    question = "What were total revenues in Q1 FY2025?"
    assert qa._classify_query(question, ["financials.xlsx"]) == "rag"
    assert qa.excel_period_filter(question, ["financials.xlsx"]) == {
        "quarter": "1", "metric": {"$in": ["Total revenues"]},
    }
    answer = qa.answer_question(question, documents=["financials.xlsx"])
    assert answer["answer"].replace("150.0", "150") == "Total revenues in Q1 FY2025: 150 billion yen."
    assert answer["sources"][0]["sheet"] == "IFRS"
    followup = qa.answer_question(
        "And in FY2024?", documents=["financials.xlsx"],
        history=[ChatTurn(question=question, answer=answer["answer"])],
    )
    assert followup["answer"].replace("100.0", "100") == "Total revenues in Q1 FY2024: 100 billion yen."
    assert qa._lookup_excel_period_value(
        "What were total revenues in Q1 FY2025 in million yen?", ["financials.xlsx"]
    ) is None
    ambiguous = "What was the bottom line in Q1 FY2025?"
    clarification = qa.answer_question(ambiguous, documents=["financials.xlsx"])
    assert "Which metric" in clarification["answer"]
    assert "Net profit attributable to Example" in clarification["answer"]
    assert not clarification["sources"]
    clarified = qa.answer_question(
        "Consolidated net profit", documents=["financials.xlsx"],
        history=[ChatTurn(question=ambiguous, answer=clarification["answer"])],
    )
    assert clarified["answer"].replace("40.0", "40") == "Net profit in Q1 FY2025: 40 billion yen."
    assert clarified["sources"][0]["sheet"] == "IFRS"


def test_unfamiliar_wording_suggests_a_workbook_label_without_guessing(qa, monkeypatch):
    rows = [
        ["Quarterly statement", None, None],
        [None, "1st Quarter", None],
        ["Unit : billion yen", "FY2024", "FY2025"],
        ["Total revenues", 100, 150],
    ]
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="IFRS", index=False, header=False)
    qa.add_file("financials.xlsx", buf.getvalue())

    def suggest(prompt):
        assert "Only include labels" in prompt
        return '["Total revenues", "Made-up metric"]'

    monkeypatch.setattr(qa.llm, "invoke", suggest)
    question = "What was the amount billed to customers in Q1 FY2025?"
    result = qa.answer_question(question, documents=["financials.xlsx"])
    assert "Did you mean" in result["answer"]
    assert "Total revenues" in result["answer"]
    assert "Made-up metric" not in result["answer"]
    assert not result["sources"]

    answer = qa.answer_question(
        "Total revenues", documents=["financials.xlsx"],
        history=[ChatTurn(question=question, answer=result["answer"])],
    )
    assert answer["answer"].replace("150.0", "150") == "Total revenues in Q1 FY2025: 150 billion yen."


def test_simple_excel_passages_keep_column_label():
    assert "Revenue: 10" in [block.text for block in sheet_blocks(pd.DataFrame([["Revenue"], [10]]))]


def test_excel_numeric_column_accepts_sales_alias(qa):
    qa.add_file("budget.xlsx", make_workbook(Current={"Revenue": [10, 20], "Cost": [3, 4]}))
    result = qa.answer_question("What was the average sales?", documents=["budget.xlsx"])
    assert result["answer"] == "Mean of Revenue: 15.0 (budget.xlsx, sheet Current)"
    assert "Revenue" in result["sources"][0]["text"]
