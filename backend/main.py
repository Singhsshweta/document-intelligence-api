import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from secrets import compare_digest
from threading import Lock

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from pydantic import BaseModel

from backend.qa import DocumentQA
from backend.schemas import (
    ChatRequest,
    ChatResponse,
    UploadResponse,
    DocumentListResponse,
    ClearResponse
)

# -------------------------------
# App Init
# -------------------------------
app = FastAPI(
    title="AI Financial Document Analyst API",
    description="RAG + Structured Data Hybrid AI System",
    version="2.1"
)

default_data_dir = Path("data").resolve()
storage_settings = default_data_dir / "storage.json"
managed_data_dir = os.getenv("DOCUMENT_DATA_DIR")
saved_data_dir = None
if storage_settings.is_file() and not managed_data_dir:
    saved_data_dir = json.loads(storage_settings.read_text(encoding="utf-8"))["path"]
qa_system = DocumentQA(data_dir=managed_data_dir or saved_data_dir or default_data_dir)
qa_lock = Lock()
api_token = os.getenv("DOCUMENT_API_TOKEN")


def require_api_token(authorization: str = Header(default="")):
    if api_token and not compare_digest(
        authorization.encode(), f"Bearer {api_token}".encode()
    ):
        raise HTTPException(
            status_code=401,
            detail="A valid API token is required",
            headers={"WWW-Authenticate": "Bearer"},
        )


# -------------------------------
# Health Check
# -------------------------------
@app.get("/")
def root():
    return {
        "message": "AI Financial Document Analyst API is running 🚀",
        "features": [
            "RAG-based QA",
            "Structured Data Analysis",
            "Query Classification"
        ]
    }


class StorageRequest(BaseModel):
    folder: str | None = None


def storage_details():
    return {
        "status": "success",
        "path": str(Path(qa_system.data_dir).resolve()),
        "default_path": str(default_data_dir),
        "configured": bool(managed_data_dir or saved_data_dir or qa_system.docs),
        "managed": bool(managed_data_dir),
    }


@app.get("/storage", dependencies=[Depends(require_api_token)])
def get_storage():
    with qa_lock:
        return storage_details()


@app.put("/storage", dependencies=[Depends(require_api_token)])
def set_storage(request: StorageRequest):
    global qa_system, saved_data_dir

    if managed_data_dir:
        return {"status": "error", "message": "The server controls the document storage location"}

    with qa_lock:
        try:
            target = default_data_dir
            if request.folder is not None:
                parent = Path(request.folder.strip()).expanduser()
                if not parent.is_absolute() or not parent.is_dir():
                    return {"status": "error", "message": "Enter the full path of an existing local folder"}
                parent = parent.resolve()
                if parent.is_relative_to(Path(qa_system.upload_dir).resolve()):
                    return {"status": "error", "message": "Choose a folder outside the app's uploads directory"}
                target = (parent / "Document Intelligence").resolve()
                if not target.is_relative_to(parent) or target.is_relative_to(Path(qa_system.upload_dir).resolve()):
                    return {"status": "error", "message": "The app folder must be inside the chosen folder and outside uploads"}
                if (
                    target.exists() and any(target.iterdir())
                    and not ((target / ".library").is_file() or (target / "state.json").is_file())
                ):
                    return {"status": "error", "message": "Choose a different folder. The app subfolder is already in use."}

            candidate = qa_system
            if target != Path(qa_system.data_dir).resolve():
                candidate = DocumentQA(
                    embeddings=qa_system.embeddings, llm=qa_system.llm, data_dir=target,
                    rebuild_index=True,
                )
            if request.folder is not None:
                (target / ".library").touch()

            with NamedTemporaryFile(
                dir=default_data_dir, mode="w", encoding="utf-8", delete=False
            ) as temporary:
                temp_path = Path(temporary.name)
                json.dump({"path": str(target)}, temporary)
            try:
                temp_path.replace(storage_settings)
            finally:
                temp_path.unlink(missing_ok=True)
            qa_system, saved_data_dir = candidate, str(target)
            return storage_details()
        except (OSError, ValueError) as exc:
            return {"status": "error", "message": f"Could not open the storage folder: {exc}"}


# -------------------------------
# Upload File
# -------------------------------
@app.post("/upload", response_model=UploadResponse, dependencies=[Depends(require_api_token)])
def upload_file(file: UploadFile = File(...)):
    try:
        content = file.file.read()

        if not file.filename:
            return {
                "status": "error",
                "filename": "",
                "message": "Invalid file"
            }

        with qa_lock:
            filename = qa_system.add_file(file.filename, content)

        return {
            "status": "success",
            "filename": filename,
            "message": "File indexed successfully"
        }

    except Exception as e:
        return {
            "status": "error",
            "filename": file.filename if file else "",
            "message": str(e)
        }


# -------------------------------
# Ask Question
# -------------------------------
@app.post("/ask", response_model=ChatResponse, dependencies=[Depends(require_api_token)])
def ask_question(request: ChatRequest):
    try:
        # Validation
        if not request.question.strip():
            return {
                "status": "error",
                "answer": "",
                "sources": []
            }

        with qa_lock:
            result = qa_system.answer_question(
                question=request.question,
                top_k=request.top_k,
                documents=request.documents,
                role=request.role,
                model=request.model,
                extended_thinking=request.extended_thinking,
                history=request.history
            )

        return {
            "status": "success",
            "answer": result.get("answer", ""),
            "sources": result.get("sources", [])
        }

    except Exception as e:
        return {
            "status": "error",
            "answer": str(e),
            "sources": []
        }


# -------------------------------
# List Documents
# -------------------------------
@app.get("/documents", response_model=DocumentListResponse, dependencies=[Depends(require_api_token)])
def list_documents():
    try:
        with qa_lock:
            docs = qa_system.get_indexed_docs()

        return {
            "status": "success",
            "documents": docs,
            "count": len(docs)
        }

    except Exception as e:
        return {
            "status": "error",
            "documents": [],
            "count": 0
        }


# -------------------------------
# Delete Single Document
# -------------------------------
@app.delete("/document/{name}", dependencies=[Depends(require_api_token)])
def delete_document(name: str):
    try:
        with qa_lock:
            qa_system.delete_file(name)

        return {
            "status": "success",
            "message": f"{name} deleted"
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }


# -------------------------------
# Clear All (useful for testing)
# -------------------------------
@app.delete("/clear", response_model=ClearResponse, dependencies=[Depends(require_api_token)])
def clear_documents():
    try:
        with qa_lock:
            qa_system.clear()

        return {
            "status": "success",
            "message": "All documents cleared"
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }
