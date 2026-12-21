"""Sentence-transformer embeddings and FAISS persistence."""

import json
import os
import threading
from collections.abc import Iterable
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.keywords import BM25

# Reciprocal rank fusion constant: 60 is the value from the original RRF paper and the common default.
RRF_K = 60


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write data to a temp file next to path, then rename it into place."""
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


class VectorStore:
    def __init__(self, model_name: str, index_path: Path, metadata_path: Path, hybrid: bool = True):
        self.model = SentenceTransformer(model_name)
        self.hybrid = hybrid
        self._bm25: BM25 | None = None
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.index = None
        self.records: list[dict] = []
        self._lock = threading.RLock()
        self.load()

    def load(self) -> None:
        with self._lock:
            if self.index_path.exists() and self.metadata_path.exists():
                index = faiss.read_index(str(self.index_path))
                records = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                if index.ntotal != len(records):
                    raise RuntimeError(
                        f"{self.index_path} has {index.ntotal} vectors but {self.metadata_path} "
                        f"has {len(records)} records; re-ingest the PDFs into an empty data directory"
                    )
                self.index = index
                self.records = records
                self._bm25 = None

    def file_hash(self, file_name: str) -> str | None:
        """Return the stored content hash of an indexed file, or None if it is not indexed."""
        with self._lock:
            for record in self.records:
                if record["metadata"]["file_name"] == file_name:
                    return record.get("file_hash")
            return None

    def add(self, chunks: list[dict], replace_files: Iterable[str] = ()) -> None:
        """Index chunks, first removing every chunk already stored for the same files.

        Files named in replace_files are removed even when they have no new chunks,
        so re-uploading a file that now yields no text clears its old chunks.
        """
        names = set(replace_files) | {chunk["metadata"]["file_name"] for chunk in chunks}
        if not names:
            return
        vectors = None
        if chunks:
            # Encode outside the lock: it is the slow part and touches no shared state.
            vectors = self.model.encode([chunk["text"] for chunk in chunks], convert_to_numpy=True)
            vectors = np.asarray(vectors, dtype="float32")
            faiss.normalize_L2(vectors)
        with self._lock:
            stale = [i for i, record in enumerate(self.records) if record["metadata"]["file_name"] in names]
            if stale:
                self.index.remove_ids(np.asarray(stale, dtype="int64"))
                stale_set = set(stale)
                self.records = [record for i, record in enumerate(self.records) if i not in stale_set]
            if vectors is not None:
                if self.index is None:
                    self.index = faiss.IndexFlatIP(vectors.shape[1])
                self.index.add(vectors)
                self.records.extend(chunks)
            if stale or vectors is not None:
                self._bm25 = None
                self._save()

    def _save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        index_bytes = faiss.serialize_index(self.index).tobytes()
        metadata_bytes = json.dumps(self.records, ensure_ascii=False, indent=2).encode("utf-8")
        _atomic_write_bytes(self.index_path, index_bytes)
        _atomic_write_bytes(self.metadata_path, metadata_bytes)

    def _keyword_index(self) -> BM25:
        """The BM25 index over the current records, rebuilt lazily after a change. Call with the lock held."""
        if self._bm25 is None:
            self._bm25 = BM25([record["text"] for record in self.records])
        return self._bm25

    def search(self, question: str, top_k: int, threshold: float) -> list[dict]:
        """Return up to top_k chunks for the question, best first.

        Vector only: chunks whose cosine similarity is at least threshold.
        Hybrid (the default): a chunk also qualifies when it shares a keyword with the
        question, and the two rankings are merged with reciprocal rank fusion. Each result
        carries its cosine similarity as score and its BM25 score as keyword_score.
        """
        with self._lock:
            if self.index is None or self.index.ntotal == 0:
                return []
        vector = np.asarray(self.model.encode([question], convert_to_numpy=True), dtype="float32")
        faiss.normalize_L2(vector)
        with self._lock:
            if self.index is None or self.index.ntotal == 0:
                return []
            if not self.hybrid:
                scores, indices = self.index.search(vector, top_k)
                return [
                    {**self.records[int(idx)], "score": float(score)}
                    for score, idx in zip(scores[0], indices[0])
                    if idx >= 0 and float(score) >= threshold
                ]

            # Score every chunk both ways. The flat index already compares the question
            # with every vector, so asking for all of them costs only the sort.
            total = self.index.ntotal
            scores, indices = self.index.search(vector, total)
            dense = {int(idx): float(score) for score, idx in zip(scores[0], indices[0]) if idx >= 0}
            keyword = self._keyword_index().scores(question)

            dense_ranked = [idx for idx, score in sorted(dense.items(), key=lambda item: -item[1]) if score >= threshold]
            keyword_ranked = sorted((idx for idx in range(total) if keyword[idx] > 0), key=lambda idx: -keyword[idx])
            fused: dict[int, float] = {}
            for ranking in (dense_ranked, keyword_ranked):
                for rank, idx in enumerate(ranking):
                    fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
            best = sorted(fused, key=lambda idx: (-fused[idx], -dense.get(idx, 0.0)))[:top_k]
            return [
                {**self.records[idx], "score": dense.get(idx, 0.0), "keyword_score": keyword[idx]}
                for idx in best
            ]
