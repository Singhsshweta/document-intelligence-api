import importlib

from fastapi.testclient import TestClient
from langchain_core.embeddings.fake import DeterministicFakeEmbedding

from backend import qa
from tests.test_ingestion import FakeLLM, make_pdf


def test_storage_choice_keeps_libraries_separate_and_survives_restart(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DOCUMENT_DATA_DIR", raising=False)
    monkeypatch.delenv("DOCUMENT_API_TOKEN", raising=False)
    original = qa.DocumentQA

    def make_qa(**kwargs):
        kwargs.setdefault("embeddings", DeterministicFakeEmbedding(size=32))
        kwargs.setdefault("llm", FakeLLM())
        return original(**kwargs)

    monkeypatch.setattr(qa, "DocumentQA", make_qa)
    from backend import main

    client = TestClient(main.app)
    assert client.get("/storage").json()["configured"] is False
    assert client.put("/storage", json={"folder": "relative"}).json()["status"] == "error"

    custom = tmp_path / "private files"
    custom.mkdir()
    response = client.put("/storage", json={"folder": str(custom)}).json()
    assert response["status"] == "success"
    assert response["path"] == str(custom / "Document Intelligence")
    upload = client.post("/upload", files={"file": ("first.pdf", make_pdf())})
    assert upload.json()["status"] == "success"

    client.put("/storage", json={"folder": None})
    assert client.get("/documents").json()["documents"] == []
    client.put("/storage", json={"folder": str(custom)})
    assert client.get("/documents").json()["documents"][0]["name"] == "first.pdf"

    importlib.reload(main)
    client = TestClient(main.app)
    assert client.get("/storage").json()["path"] == response["path"]
    assert client.get("/documents").json()["count"] == 1
