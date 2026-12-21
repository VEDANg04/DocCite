"""FastAPI endpoints for PDF ingestion and document question answering."""

import hashlib
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.answer import LLMUnavailableError, answer_question, is_unknown_answer
from src.config import settings
from src.ingest import read_pdf
from src.retrieve import create_store, retrieve

app = FastAPI(title="DocCite")
STATIC_DIR = Path(__file__).parent / "static"
_store = None
_store_lock = threading.Lock()


def get_store():
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                settings.data_dir.mkdir(parents=True, exist_ok=True)
                _store = create_store(settings.data_dir, settings.embedding_model, settings.hybrid_search)
    return _store


class AskRequest(BaseModel):
    question: str


@app.get("/", include_in_schema=False)
def home():
    """Serve the single-page web UI for uploading PDFs and asking questions."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


# A plain (sync) endpoint: FastAPI runs it in a worker thread, so slow PDF parsing
# and embedding do not block the event loop and other requests.
@app.post("/ingest")
def ingest(files: list[UploadFile] = File(...)):
    upload_dir = settings.data_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    for upload in files:
        if not upload.filename or Path(upload.filename).suffix.lower() != ".pdf":
            raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    # Parse every file before saving or indexing any, so one bad PDF leaves nothing half-done.
    store = get_store()
    temp_paths: list[Path] = []
    parsed: list[tuple[Path, Path, str, list[dict]]] = []  # (temp path, destination, file name, chunks)
    try:
        for upload in files:
            file_name = Path(upload.filename).name
            content = upload.file.read()
            content_hash = hashlib.sha256(content).hexdigest()
            if store.file_hash(file_name) == content_hash:
                continue  # this exact file is already indexed
            temp_path = upload_dir / f".{uuid.uuid4().hex}.upload"
            temp_paths.append(temp_path)
            temp_path.write_bytes(content)
            try:
                file_chunks = read_pdf(temp_path, settings.chunk_size, settings.chunk_overlap, file_name=file_name)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Could not read {file_name} as a PDF") from exc
            for chunk in file_chunks:
                chunk["file_hash"] = content_hash
            parsed.append((temp_path, upload_dir / file_name, file_name, file_chunks))

        chunks = [chunk for *_, file_chunks in parsed for chunk in file_chunks]
        store.add(chunks, replace_files=[file_name for _, _, file_name, _ in parsed])
        for temp_path, destination, _, _ in parsed:
            temp_path.replace(destination)
    finally:
        for temp_path in temp_paths:
            temp_path.unlink(missing_ok=True)  # no-op for files already moved into place
    return {"files": len(files), "chunks": len(chunks)}


@app.post("/ask")
def ask(request: AskRequest):
    try:
        chunks = retrieve(request.question, get_store(), settings.top_k, settings.similarity_threshold)
        text = answer_question(request.question, chunks)
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if is_unknown_answer(text):
        return {"answer": text, "sources": []}
    sources = []
    seen = set()
    for chunk in chunks:
        metadata = chunk["metadata"]
        citation = {"file_name": metadata["file_name"], "page_number": metadata["page_number"]}
        key = (citation["file_name"], citation["page_number"])
        if key not in seen:
            seen.add(key)
            sources.append(citation)
    return {"answer": text, "sources": sources}
