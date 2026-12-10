# Document Intelligence API

A local financial document assistant with a FastAPI backend and a NiceGUI interface. Upload a PDF or Excel workbook, select the documents to search, and ask a question. Answers show the source filenames and, when available, PDF pages or Excel worksheet names.

## Demo

[![Watch the financial workbook demo](docs/media/financial-workbook-demo.jpg)](docs/media/financial-workbook-demo.mp4?raw=true)

The 36-second recording uses ITOCHU’s published quarterly Excel workbook. It shows a sales question in plain language, asks the user which net profit measure they mean, then opens the IFRS source excerpt for the confirmed answer. [Watch or download the MP4](docs/media/financial-workbook-demo.mp4?raw=true). [Source workbook](https://www.itochu.co.jp/en/ir/finance/financial_data/index.html).

## Run locally

Use Python 3.11 and a supported Ollama installation. The supported targets are Windows x64, macOS on both Apple Silicon and Intel, and standard glibc Linux on x64 or ARM64. Other systems require compatible Python dependencies and a local Ollama runtime.

### macOS and Linux

From the repository root:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### Windows PowerShell

From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Start the app

Install Ollama using the instructions for [Windows](https://docs.ollama.com/windows), [macOS](https://docs.ollama.com/macos), or [Linux](https://docs.ollama.com/linux). Start Ollama and pull the models:

```sh
ollama pull gemma4:e4b
ollama pull llama3.2:latest
```

Gemma 4 is selected by default. **Extended thinking** is off by default and available only for Gemma. Turning it on may increase response time. Use **Local model** in the UI to switch to Llama 3.2 for the next question. API callers can pass either model tag in the `model` field of `POST /ask` and set `extended_thinking` to `true` for Gemma. Set `DOCUMENT_OLLAMA_MODEL` to one of those tags to change the backend default for requests that omit that field. Run the backend and frontend commands in separate terminals from the repository root.

| System | Backend | Frontend |
| --- | --- | --- |
| macOS or Linux | `.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1` | `.venv/bin/python -m frontend.app` |
| Windows PowerShell | `.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1` | `.\.venv\Scripts\python.exe -m frontend.app` |

Open the UI at <http://127.0.0.1:8080>. The backend caches the MiniLM embedding model on first use. Run one backend worker against the local `data/` directory. Set `DOCUMENT_DATA_DIR` in the backend environment to put uploads and indexes on a different disk or in an encrypted folder. Use an absolute path when launching the backend from different directories.

## Choose document storage

On the first launch, choose the default folder or enter the full path to an existing folder on your computer. A custom location keeps the library in a `Document Intelligence` subfolder. The app remembers the choice on restart. Use **Storage location** in the sidebar to switch libraries. Files and indexes remain in the library where they were saved. The `DOCUMENT_DATA_DIR` environment variable sets a fixed location for managed installs.

## Try the demo

Choose **Load sample report**, then send the suggested question. The fictional Meridian Materials report gives FY24 net profit as **USD 14.2 million**. Open the page 2 source beneath the answer to check the report excerpt. The demo uses the same indexing and search pipeline as your own uploads.

## Run without internet

Install the Python dependencies, pull both Ollama models, and start the backend once while online so it can cache the MiniLM embedding model. Keep using the same model cache when offline. Start Ollama with [cloud features disabled](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features). Set `HF_HUB_OFFLINE=1` before starting the backend with the command above. In PowerShell, use `$env:HF_HUB_OFFLINE = "1"`. Run the frontend as usual.

## Ask questions

- For PDFs, try “What risks does management identify?” PDF text and tables are indexed with page numbers. Image-only PDFs require OCR before upload.
- For Excel, try “What is the sum of Revenue in the Current sheet?” Select one workbook or include its filename, and name the sheet if the workbook has multiple populated sheets. The calculation supports sum, average, minimum, and maximum over one numeric column. Filtered, grouped, and cross-workbook calculations are outside this workflow.
- For financial workbooks, use common terms such as “product sales,” “pre-tax earnings,” or “interest costs.” The app matches recognized terms to the workbook's labels. When a term can mean more than one metric, or a metric appears in several sections, reply with the label or section you want. For unfamiliar quarterly wording, the local model can suggest an existing label for confirmation before the app returns a figure.

- Use **Advanced options** if you want to set a response style for generated answers.

Ask follow-up questions in the same chat while using the same document selection. A follow-up uses recent turns to resolve references and searches the selected files again. Start a **New chat** to reset the context. Open **Chat history** to opt in to saving recent chats, including source excerpts, in this browser. Use **Clear saved chats** or turn off saving to remove them.

Uploads, chunk metadata, and the search index persist locally. The sidebar loads saved documents when it opens. RAG searches within the chosen documents, checks relevance, retries once with a rewritten query if needed, and reports when it finds no relevant information.

## API access

The UI and backend are intended for local, single-user use. The backend sends model requests to Ollama at `127.0.0.1:11434` and accepts only the two installed model tags above. Set the same `DOCUMENT_API_TOKEN` in both processes to require a bearer token for document routes. The API exposes a shared library, so a token grants access to the entire library. Use account and document-level authorization before offering access to separate users. The UI can reach a different backend URL through `DOCUMENT_API_URL`.

## Tests

```sh
pip install -r requirements-dev.txt
python -m pytest tests -q
```

The tests use fake embeddings and a fake LLM, so they do not need Ollama or a model download. The GitHub Actions matrix runs them on Windows, Linux, Apple Silicon macOS, and Intel macOS.

## Author

[Shweta Singh](https://github.com/Singhsshweta)
