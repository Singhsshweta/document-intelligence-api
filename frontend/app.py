import asyncio
import json
import os
from pathlib import Path
from time import perf_counter
from urllib.parse import quote
from uuid import uuid4

import requests
from nicegui import ui

API_URL = os.getenv("DOCUMENT_API_URL", "http://127.0.0.1:8000").rstrip("/")
API_TOKEN = os.getenv("DOCUMENT_API_TOKEN")
API_HEADERS = {"Authorization": f"Bearer {API_TOKEN}"} if API_TOKEN else {}
MODEL_LABELS = {"gemma4:e4b": "Gemma 4", "llama3.2:latest": "Llama 3.2"}
FRONTEND_DIR = Path(__file__).resolve().parent
HISTORY_KEY = "document-intelligence-chat-history-v1"
SAMPLE_REPORT = FRONTEND_DIR / "assets" / "Sample - Meridian FY24.pdf"
SAMPLE_QUESTIONS = (
    "What was FY24 net profit in USD millions?",
    "How did revenue change from FY23 to FY24?",
    "Which operating risks did management identify?",
)


async def api_request(method, path, **kwargs):
    response = await asyncio.to_thread(
        requests.request, method, f"{API_URL}{path}", headers=API_HEADERS, **kwargs
    )
    response.raise_for_status()
    data = response.json()
    if data.get("status") != "success":
        raise ValueError(data.get("message") or data.get("answer") or "Request failed")
    return data


def document_page():
    ui.colors(primary="#11624e")
    ui.add_css((FRONTEND_DIR / "workspace.css").read_text(encoding="utf-8"))
    doc_selection: dict[str, bool] = {}
    turns = []
    saved_chats = []
    save_history = False
    chat_id = uuid4().hex
    storage_path = None

    def selected_documents():
        return [name for name, selected in doc_selection.items() if selected]

    def reset_chat():
        nonlocal chat_id
        chat_id = uuid4().hex
        turns.clear()
        messages.clear()
        question_input.set_value("")
        welcome.set_visibility(True)
        update_scope()

    async def load_chat_history():
        nonlocal save_history
        try:
            await ui.context.client.connected()
            stored = await ui.run_javascript(
                f"return localStorage.getItem({json.dumps(HISTORY_KEY)})", timeout=3
            )
            if stored is not None:
                chats = json.loads(stored)
                if isinstance(chats, list):
                    saved_chats[:] = chats
                    save_history = True
        except (TimeoutError, ValueError):
            pass

    def write_chat_history():
        key = json.dumps(HISTORY_KEY)
        if save_history:
            serialized = json.dumps(json.dumps(saved_chats, ensure_ascii=True))
            ui.run_javascript(f"localStorage.setItem({key}, {serialized})")
        else:
            ui.run_javascript(f"localStorage.removeItem({key})")

    def remember_chat(documents):
        if not save_history or not turns or not documents:
            return
        saved_chats[:] = [
            {"id": chat_id, "title": turns[0]["question"], "library": storage_path,
             "documents": documents, "turns": turns[-16:]},
            *[chat for chat in saved_chats if chat["id"] != chat_id],
        ][:8]
        write_chat_history()

    def show_history():
        nonlocal save_history

        def set_history(event):
            nonlocal save_history
            save_history = event.value
            if save_history:
                remember_chat(selected_documents())
            else:
                saved_chats.clear()
            write_chat_history()
            populate()

        def clear_history():
            saved_chats.clear()
            write_chat_history()
            populate()

        def populate():
            saved_list.clear()
            with saved_list:
                if not saved_chats:
                    ui.label("No saved chats").classes("answer-details")
                for chat in saved_chats:
                    ui.button(
                        chat["title"][:90], icon="chat_bubble_outline",
                        on_click=lambda chat=chat: open_chat(dialog, chat),
                    ).props("flat no-caps align=left").classes("w-full")

        with ui.dialog() as dialog, ui.card().classes("evidence-card"):
            ui.label("Chat history").classes("text-lg font-semibold")
            ui.checkbox("Save chats in this browser", value=save_history, on_change=set_history)
            ui.label(
                "Saved chats include answers and source excerpts. Turning saving off removes chats from this browser."
            ).classes("answer-details")
            saved_list = ui.column().classes("w-full gap-1")
            with ui.row().classes("justify-between w-full"):
                ui.button("Clear saved chats", on_click=clear_history).props("flat no-caps color=negative")
                ui.button("Done", on_click=dialog.close).props("flat no-caps")
        dialog.on("hide", dialog.delete)
        populate()
        dialog.open()

    def open_chat(dialog, chat):
        nonlocal chat_id
        if not send_button.enabled:
            ui.notify("Wait for the current answer before opening another chat.", type="warning")
            return
        dialog.close()
        reset_chat()
        chat_id = chat["id"]
        documents = set(chat["documents"])
        available = chat.get("library") == storage_path and documents <= doc_selection.keys()
        for name in doc_selection:
            doc_selection[name] = available and name in documents
        turns.extend(chat["turns"])
        welcome.set_visibility(False)
        rebuild_sidebar()
        for turn in turns:
            add_question(turn["question"])
            add_answer(turn["answer"], turn["sources"], turn["model"], turn["elapsed"])
        if not available:
            ui.notify("This chat’s documents are unavailable in the current library.", type="warning")

    def update_scope():
        count = sum(doc_selection.values())
        scope.set_text(f"{count} of {len(doc_selection)} selected")
        clear_button.set_visibility(bool(doc_selection))
        prompt_grid.set_visibility(
            welcome.visible and (not doc_selection or doc_selection.get(SAMPLE_REPORT.name, False))
        )

    def select_document(name, selected):
        if doc_selection[name] != selected and (turns or not send_button.enabled):
            reset_chat()
        doc_selection[name] = selected
        update_scope()

    def rebuild_sidebar():
        docs_column.clear()
        with docs_column:
            if not doc_selection:
                ui.label("Your library is empty").classes("library-note")
            for name, selected in doc_selection.items():
                with ui.element("div").classes("doc-row"):
                    ui.checkbox(
                        value=selected,
                        on_change=lambda event, name=name: select_document(name, event.value),
                    ).props("dense dark color=light-green-4").tooltip(f"Search {name}")
                    ui.label(name).classes("doc-label").tooltip(name)
                    ui.button(
                        icon="close", on_click=lambda name=name: confirm_delete(name)
                    ).props("flat round dense size=sm color=white").tooltip(f"Remove {name}")
        update_scope()

    async def load_workspace():
        nonlocal storage_path
        try:
            storage = await api_request("GET", "/storage", timeout=10)
            storage_path = storage["path"] if storage["configured"] else None
            if storage_path:
                await load_documents()
            else:
                await choose_storage(storage)
        except Exception:
            ui.notify("Could not reach the local document API.", type="negative")

    async def choose_storage(storage=None):
        if storage is None:
            try:
                storage = await api_request("GET", "/storage", timeout=10)
            except Exception:
                ui.notify("Could not reach the local document API.", type="negative")
                return

        async def save(folder):
            nonlocal storage_path
            default_button.disable()
            custom_button.disable()
            cancel_button.disable()
            try:
                result = await api_request("PUT", "/storage", json={"folder": folder}, timeout=120)
                storage_path = result["path"]
                doc_selection.clear()
                reset_chat()
                await load_documents()
                dialog.close()
            except Exception as exc:
                error.set_text(str(exc))
            finally:
                default_button.enable()
                custom_button.set_enabled(bool((folder_input.value or "").strip()))
                cancel_button.enable()

        with ui.dialog() as dialog, ui.card().classes("evidence-card"):
            ui.label("Choose storage location").classes("text-lg font-semibold")
            ui.label("Documents and search indexes stay in this folder. Existing files stay in their original library.")
            if storage["configured"]:
                ui.label(f"Current library: {storage['path']}").classes("answer-details break-all")
            if storage["managed"]:
                ui.label("The server manages this folder.").classes("answer-details")
                ui.button("Done", on_click=dialog.close).props("flat no-caps")
            else:
                folder_input = ui.input(
                    label="Custom folder path", placeholder="Full path to an existing local folder"
                ).props("outlined dense aria-label='Custom folder path'").classes("w-full")
                ui.label("For a custom location, the app creates a Document Intelligence subfolder.").classes("answer-details")
                error = ui.label().classes("text-negative")
                ui.label(f"Default folder: {storage['default_path']}").classes("answer-details break-all")
                with ui.row().classes("w-full items-center justify-end"):
                    cancel_button = ui.button("Cancel", on_click=dialog.close).props("flat no-caps")
                    default_button = ui.button("Use default folder", on_click=lambda: save(None)).props("outline no-caps")
                    custom_button = ui.button(
                        "Use custom folder", on_click=lambda: save((folder_input.value or "").strip())
                    ).props("unelevated no-caps").bind_enabled_from(
                        folder_input, "value", lambda text: bool(text and text.strip())
                    )
        dialog.on("hide", dialog.delete)
        dialog.open()

    async def load_documents():
        try:
            data = await api_request("GET", "/documents", timeout=10)
            for doc in data["documents"]:
                doc_selection.setdefault(doc["name"], True)
            rebuild_sidebar()
        except Exception:
            ui.notify("Could not load the library. Check that the local API is running.", type="negative")

    async def index_file(name, content):
        data = await api_request("POST", "/upload", files={"file": (name, content)}, timeout=120)
        name = data["filename"]
        if turns or not send_button.enabled:
            reset_chat()
        doc_selection[name] = True
        rebuild_sidebar()
        return name

    async def upload_file(event):
        if storage_path is None:
            await choose_storage()
            ui.notify("Choose storage, then select the file again.", type="info")
            return
        try:
            name = await index_file(event.file.name, await event.file.read())
            ui.notify(f"{name} is ready to search", type="positive")
        except Exception as exc:
            ui.notify(f"Upload failed: {exc}", type="negative")

    async def load_sample(question=SAMPLE_QUESTIONS[0]):
        if storage_path is None:
            await choose_storage()
            return
        sample_button.disable()
        try:
            if SAMPLE_REPORT.name not in doc_selection:
                await index_file(SAMPLE_REPORT.name, SAMPLE_REPORT.read_bytes())
            if turns or not send_button.enabled:
                reset_chat()
            for name in doc_selection:
                doc_selection[name] = name == SAMPLE_REPORT.name
            rebuild_sidebar()
            question_input.set_value(question)
            question_input.run_method("focus")
            ui.notify("Sample report selected. Send the suggested question or edit it.", type="positive")
        except Exception as exc:
            ui.notify(f"Could not load the sample: {exc}", type="negative")
        finally:
            sample_button.enable()

    async def use_prompt(question):
        if not doc_selection:
            await load_sample(question)
        else:
            question_input.set_value(question)
            question_input.run_method("focus")

    def confirm_delete(name=None):
        target = name or "all indexed documents"
        with ui.dialog() as dialog, ui.card():
            ui.label(f"Delete {target}?").classes("text-base font-semibold")
            with ui.row().classes("justify-end w-full"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button(
                    "Delete" if name else "Delete all",
                    on_click=lambda: delete_documents(dialog, name),
                ).props("color=negative")
        dialog.on("hide", dialog.delete)
        dialog.open()

    async def delete_documents(dialog, name):
        dialog.close()
        path = "/clear" if name is None else f"/document/{quote(name, safe='')}"
        try:
            await api_request("DELETE", path, timeout=20)
            if turns or not send_button.enabled:
                reset_chat()
            if name is None:
                doc_selection.clear()
            else:
                doc_selection.pop(name, None)
            rebuild_sidebar()
            ui.notify(f"{name} removed" if name else "Library cleared", type="positive")
        except Exception as exc:
            ui.notify(f"Could not delete documents: {exc}", type="negative")

    def evidence_dialog(label, excerpts):
        with ui.dialog() as dialog, ui.card().classes("evidence-card"):
            with ui.row().classes("justify-between items-center w-full"):
                ui.label(label).classes("text-lg font-semibold")
                ui.button(icon="close", on_click=dialog.close).props("flat round dense aria-label='Close source'").tooltip("Close source")
            ui.label("Retrieved excerpts").classes("answer-details")
            for excerpt in excerpts:
                show_excerpt(excerpt)
        dialog.on("hide", dialog.delete)
        dialog.open()

    def show_excerpt(excerpt):
        lines = excerpt.splitlines()
        if len(lines) > 2 and lines[0].startswith("|") and lines[1].startswith("|---"):
            rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
            if all(len(row) == len(rows[0]) for row in rows):
                with ui.element("div").classes("excerpt-table"):
                    with ui.element("table"):
                        with ui.element("thead"), ui.element("tr"):
                            for cell in rows[0]:
                                with ui.element("th").props('scope="col"'):
                                    ui.label(cell)
                        with ui.element("tbody"):
                            for row in rows[2:]:
                                with ui.element("tr"):
                                    for cell in row:
                                        with ui.element("td"):
                                            ui.label(cell)
                return
        ui.label(excerpt).classes("evidence-text")

    def add_answer(answer, sources, model, elapsed):
        excerpts_by_label = {}
        for source in sources:
            label = source.get("source") or "Unknown document"
            if source.get("page"):
                label += f" · p.{source['page']}"
            elif source.get("sheet"):
                label += f" · {source['sheet']}"
            excerpts = excerpts_by_label.setdefault(label, [])
            if source["text"] not in excerpts:
                excerpts.append(source["text"])
        with messages, ui.element("section").classes("msg-bot"):
            with ui.element("div").classes("msg-bot-inner"):
                ui.markdown(answer)
            if excerpts_by_label:
                ui.label("Sources").classes("answer-details")
                with ui.element("div").classes("source-pills"):
                    for label, excerpts in excerpts_by_label.items():
                        ui.button(
                            label, icon="description",
                            on_click=lambda label=label, excerpts=excerpts: evidence_dialog(label, excerpts),
                        ).props("flat dense no-caps").classes("source-pill")
            ui.label(f"{MODEL_LABELS[model]} · {elapsed:.1f}s").classes("answer-details")

    def add_question(question):
        with messages, ui.element("div").classes("msg-user"):
            ui.label(question)

    async def send_question():
        if not send_button.enabled:
            return
        question = (question_input.value or "").strip()
        selected = selected_documents()
        if not question or not selected:
            ui.notify("Enter a question." if not question else "Select at least one document.", type="warning")
            return
        model = model_input.value
        thinking = model == "gemma4:e4b" and thinking_input.value
        role = (role_input.value or "").strip() or None
        welcome.set_visibility(False)
        prompt_grid.set_visibility(False)
        add_question(question)
        request_chat_id = chat_id
        question_input.set_value("")
        send_button.disable()
        status.set_text(f"{MODEL_LABELS[model]} is checking the selected documents…")
        status.set_visibility(True)
        start = perf_counter()
        try:
            result = await api_request(
                "POST", "/ask", json={
                    "question": question, "documents": selected,
                    "model": model, "extended_thinking": thinking, "role": role,
                    "history": [
                        {"question": turn["question"][:1200], "answer": turn["answer"][:2000]}
                        for turn in turns[-3:]
                    ],
                }, timeout=300 if thinking else 120,
            )
            if request_chat_id == chat_id:
                turn = {
                    "question": question, "answer": result["answer"], "sources": result["sources"],
                    "model": model, "elapsed": perf_counter() - start,
                }
                turns.append(turn)
                add_answer(turn["answer"], turn["sources"], model, turn["elapsed"])
                remember_chat(selected)
        except Exception as exc:
            if request_chat_id == chat_id:
                with messages:
                    ui.label(f"Could not answer: {exc}").classes("msg-error-inner")
                if not question_input.value:
                    question_input.set_value(question)
        finally:
            status.set_visibility(False)
            send_button.enable()

    with ui.element("main").classes("workspace"):
        with ui.element("aside").classes("library"):
            with ui.element("div").classes("brand"):
                with ui.element("div").classes("brand-mark"):
                    ui.icon("layers", size="21px")
                ui.label("DOC INTELLIGENCE").classes("brand-name")
            with ui.element("div").classes("library-heading"):
                ui.label("UPLOADED DOCUMENTS").classes("library-label")
                scope = ui.label().classes("scope")
            with ui.column().classes("w-full gap-2"):
                ui.upload(
                    on_upload=upload_file, multiple=True, auto_upload=True, label="Upload documents"
                ).props("flat dark accept='.pdf,.xls,.xlsx' no-thumbnails").classes("upload-box")
                ui.label("PDF, XLS or XLSX").classes("library-note")
            docs_column = ui.element("div").classes("docs-list")
            with ui.element("div").classes("library-footer"):
                ui.button(
                    "Storage location", icon="folder_open", on_click=lambda: choose_storage()
                ).props("flat no-caps dense color=white")
                clear_button = ui.button(
                    "Clear all documents", on_click=lambda: confirm_delete()
                ).props("flat no-caps dense color=white")

        with ui.element("div").classes("main-panel"):
            with ui.element("header").classes("main-header"):
                with ui.row().classes("items-center gap-2"):
                    ui.label("Document workspace").classes("workspace-title")
                    ui.button(icon="history", on_click=show_history).props(
                        "flat round dense aria-label='Chat history'"
                    ).tooltip("Chat history")
                    ui.button(icon="add_comment", on_click=reset_chat).props(
                        "flat round dense aria-label='New chat'"
                    ).tooltip("New chat")
                with ui.element("div").classes("model-controls"):
                    model_input = ui.select(
                        MODEL_LABELS, value="gemma4:e4b", label="Local model"
                    ).props("dense outlined").classes("model-select")
                    thinking_input = ui.checkbox("Extended thinking").props("dense color=teal")
                    thinking_input.tooltip("Gemma may take longer with extended thinking")
                    thinking_input.bind_visibility_from(model_input, "value", lambda model: model == "gemma4:e4b")

            with ui.element("div").classes("chat-scroll"):
                with ui.element("section").classes("welcome") as welcome:
                    ui.html("<h1>Read the evidence behind every answer.</h1>")
                    ui.label(
                        "Ask about a PDF or Excel workbook. Open the source excerpts to check the answer against the document."
                    ).classes("welcome-copy")
                    sample_button = ui.button("Load sample report", icon="arrow_forward", on_click=lambda: load_sample())
                    sample_button.props("unelevated no-caps").classes("sample-button")
                with ui.element("div").classes("prompt-grid") as prompt_grid:
                    for question in SAMPLE_QUESTIONS:
                        ui.button(
                            question, on_click=lambda question=question: use_prompt(question)
                        ).props("flat no-caps").classes("prompt-card")

                messages = ui.element("div").classes("chat-messages")

            with ui.element("footer").classes("composer"):
                with ui.element("div").classes("composer-inner"):
                    status = ui.label().classes("reply-status")
                    status.set_visibility(False)
                    with ui.element("div").classes("input-bar"):
                        question_input = ui.input(
                            placeholder="Ask about your documents…"
                        ).props("outlined dense aria-label='Question'").classes("question")
                        question_input.on("keydown.enter", send_question)
                        send_button = ui.button(
                            "Send", icon="arrow_upward", on_click=send_question
                        ).props("unelevated no-caps").classes("sample-button")
                    with ui.expansion("Advanced options", icon="tune").props("dense").classes("request-options"):
                        role_input = ui.input(
                            label="Assistant instructions", placeholder="Optional response style"
                        ).props("dense outlined").classes("w-full")

    rebuild_sidebar()
    ui.timer(0, load_workspace, once=True)
    ui.timer(0, load_chat_history, once=True)


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(document_page, title="Document Intelligence", host="127.0.0.1", reload=False)
