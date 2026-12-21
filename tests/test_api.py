import inspect
from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import api, embed
from src.answer import UNKNOWN_ANSWER, LLMUnavailableError
from src.embed import VectorStore


class FakeStore:
    def __init__(self):
        self.chunks = []

    def add(self, chunks, replace_files=()):
        self.chunks.extend(chunks)

    def file_hash(self, file_name):
        return None

    def search(self, question, top_k, threshold):
        return [{"text": "Meeting Tuesday", "metadata": {"file_name": "notes.pdf", "page_number": 1}, "score": 0.8}]


def test_health_endpoint():
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok"}


def test_home_serves_web_ui():
    response = TestClient(api.app).get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "DocCite" in response.text


def test_ingest_uploads_pdf_and_indexes_chunks(monkeypatch, tmp_path, fixture_pdf):
    store = FakeStore()
    monkeypatch.setattr(api, "get_store", lambda: store)
    monkeypatch.setattr(api, "settings", replace(api.settings, data_dir=tmp_path / "data"))
    response = TestClient(api.app).post(
        "/ingest",
        files={"files": ("notes.pdf", fixture_pdf.read_bytes(), "application/pdf")},
    )

    assert response.status_code == 200
    assert response.json() == {"files": 1, "chunks": 1}
    assert store.chunks[0]["metadata"] == {"file_name": "notes.pdf", "page_number": 1}


def test_ask_endpoint_with_mocked_llm(monkeypatch):
    monkeypatch.setattr(api, "get_store", lambda: FakeStore())
    monkeypatch.setattr(api, "answer_question", lambda question, chunks: "The meeting is Tuesday.")
    response = TestClient(api.app).post("/ask", json={"question": "When is the meeting?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "The meeting is Tuesday.",
        "sources": [{"file_name": "notes.pdf", "page_number": 1}],
    }


class TinyEmbedder:
    def encode(self, texts, convert_to_numpy=True):
        return np.array([[1.0, float(len(text) % 7)] for text in texts])


@pytest.fixture
def real_store(monkeypatch, tmp_path):
    """A real VectorStore with a tiny fake embedding model, wired into the API."""
    monkeypatch.setattr(embed, "SentenceTransformer", lambda _model_name: TinyEmbedder())
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    store = VectorStore("test-model", data_dir / "index.faiss", data_dir / "metadata.json")
    monkeypatch.setattr(api, "get_store", lambda: store)
    monkeypatch.setattr(api, "settings", replace(api.settings, data_dir=data_dir))
    return store


def _upload(*files):
    return TestClient(api.app).post(
        "/ingest", files=[("files", (name, content, "application/pdf")) for name, content in files]
    )


def test_reuploading_same_pdf_does_not_duplicate_chunks(real_store, fixture_pdf):
    content = fixture_pdf.read_bytes()
    assert _upload(("notes.pdf", content)).json()["chunks"] == 1
    second = _upload(("notes.pdf", content))

    assert second.status_code == 200
    assert second.json()["chunks"] == 0
    assert len(real_store.records) == 1
    assert real_store.index.ntotal == 1


def test_uploading_changed_pdf_replaces_its_old_chunks(real_store, fixture_pdf, other_pdf):
    _upload(("notes.pdf", fixture_pdf.read_bytes()))
    _upload(("notes.pdf", other_pdf.read_bytes()))

    assert len(real_store.records) == 1
    assert real_store.index.ntotal == 1
    assert "Thursday" in real_store.records[0]["text"]


def test_bad_pdf_in_batch_saves_and_indexes_nothing(real_store, fixture_pdf):
    response = _upload(("notes.pdf", fixture_pdf.read_bytes()), ("broken.pdf", b"not a pdf"))

    assert response.status_code == 400
    assert real_store.records == []
    assert list((api.settings.data_dir / "uploads").iterdir()) == []


def test_successful_upload_keeps_only_final_files(real_store, fixture_pdf):
    _upload(("notes.pdf", fixture_pdf.read_bytes()))

    assert [p.name for p in (api.settings.data_dir / "uploads").iterdir()] == ["notes.pdf"]


def test_ingest_runs_off_the_event_loop():
    assert not inspect.iscoroutinefunction(api.ingest)


def test_ask_returns_503_when_llm_is_unreachable(monkeypatch):
    def unavailable(question, chunks):
        raise LLMUnavailableError("Could not get an answer from Ollama")

    monkeypatch.setattr(api, "get_store", lambda: FakeStore())
    monkeypatch.setattr(api, "answer_question", unavailable)
    response = TestClient(api.app).post("/ask", json={"question": "When is the meeting?"})

    assert response.status_code == 503
    assert "Ollama" in response.json()["detail"]


@pytest.mark.parametrize("answer", [UNKNOWN_ANSWER, "I don\u2019t know based on the provided documents"])
def test_unknown_answer_has_no_sources(monkeypatch, answer):
    monkeypatch.setattr(api, "get_store", lambda: FakeStore())
    monkeypatch.setattr(api, "answer_question", lambda question, chunks: answer)
    response = TestClient(api.app).post("/ask", json={"question": "Who presents?"})

    assert response.status_code == 200
    assert response.json() == {"answer": answer, "sources": []}
