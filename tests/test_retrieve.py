from src.embed import VectorStore
from src.ingest import read_pdf
from src.retrieve import retrieve


def test_retrieval_uses_pdf_page_metadata_and_threshold(fixture_pdf, monkeypatch):
    class TinyEmbedder:
        def encode(self, texts, convert_to_numpy=True):
            import numpy as np

            return np.array([[1.0, 0.0] if text.lower() == "meeting" else [1.0, 1.0] for text in texts])

    from src import embed

    monkeypatch.setattr(embed, "SentenceTransformer", lambda _model_name: TinyEmbedder())
    store = VectorStore("test-model", fixture_pdf.parent / "index.faiss", fixture_pdf.parent / "metadata.json")
    store.add(read_pdf(fixture_pdf, 500, 100))

    found = retrieve("meeting", store, top_k=4, threshold=0.5)
    missing = retrieve("meeting", store, top_k=4, threshold=0.95)

    assert found[0]["metadata"] == {"file_name": "notes.pdf", "page_number": 1}
    assert missing == []


def test_store_persists_index_and_metadata(tmp_path, monkeypatch):
    import numpy as np
    import src.embed as embed

    class TinyEmbedder:
        def encode(self, texts, convert_to_numpy=True):
            return np.array([[1.0, 0.0] for _ in texts])

    monkeypatch.setattr(embed, "SentenceTransformer", lambda _model_name: TinyEmbedder())
    index_path = tmp_path / "index.faiss"
    metadata_path = tmp_path / "metadata.json"
    store = VectorStore("test-model", index_path, metadata_path)
    store.add([{"text": "Tuesday meeting", "metadata": {"file_name": "notes.pdf", "page_number": 1}}])

    loaded = VectorStore("test-model", index_path, metadata_path)

    assert loaded.search("meeting", top_k=4, threshold=0.5)[0]["metadata"]["page_number"] == 1


def _tiny_store(tmp_path, monkeypatch):
    import numpy as np
    import src.embed as embed

    class TinyEmbedder:
        def encode(self, texts, convert_to_numpy=True):
            return np.array([[1.0, 0.0] for _ in texts])

    monkeypatch.setattr(embed, "SentenceTransformer", lambda _model_name: TinyEmbedder())
    return VectorStore("test-model", tmp_path / "index.faiss", tmp_path / "metadata.json")


def _chunk(text, file_name="notes.pdf", page=1):
    return {"text": text, "metadata": {"file_name": file_name, "page_number": page}}


def test_add_replaces_chunks_of_the_same_file(tmp_path, monkeypatch):
    store = _tiny_store(tmp_path, monkeypatch)
    store.add([_chunk("old a"), _chunk("old b"), _chunk("keep", file_name="other.pdf")])
    store.add([_chunk("new")])

    assert sorted(r["text"] for r in store.records) == ["keep", "new"]
    assert store.index.ntotal == 2


def test_replace_files_clears_a_file_with_no_new_chunks(tmp_path, monkeypatch):
    store = _tiny_store(tmp_path, monkeypatch)
    store.add([_chunk("old")])
    store.add([], replace_files=["notes.pdf"])

    assert store.records == []
    assert store.index.ntotal == 0


def test_save_leaves_no_temp_files(tmp_path, monkeypatch):
    store = _tiny_store(tmp_path, monkeypatch)
    store.add([_chunk("text")])

    assert sorted(p.name for p in tmp_path.iterdir()) == ["index.faiss", "metadata.json"]


def test_load_rejects_index_and_metadata_out_of_sync(tmp_path, monkeypatch):
    import json

    import pytest

    store = _tiny_store(tmp_path, monkeypatch)
    store.add([_chunk("a"), _chunk("b", page=2)])
    (tmp_path / "metadata.json").write_text(json.dumps(store.records[:1]), encoding="utf-8")

    with pytest.raises(RuntimeError, match="out of sync|vectors but"):
        _tiny_store(tmp_path, monkeypatch)


def test_concurrent_adds_keep_index_and_metadata_in_step(tmp_path, monkeypatch):
    import threading

    store = _tiny_store(tmp_path, monkeypatch)
    threads = [
        threading.Thread(target=store.add, args=([_chunk(f"text {i}", file_name=f"file{i}.pdf")],))
        for i in range(20)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    reloaded = _tiny_store(tmp_path, monkeypatch)
    assert store.index.ntotal == len(store.records) == 20
    assert reloaded.index.ntotal == len(reloaded.records) == 20
