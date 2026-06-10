"""Tests for the LanceDB vector store."""

from __future__ import annotations

import time

import numpy as np

from localens.config import Config
from localens.store import create_store


def _record(path: str, modality: str, vector: np.ndarray, chunk_index: int | None = None) -> dict:
    return {
        "id": f"{path}:{chunk_index}:{modality}",
        "path": path,
        "parent_path": path,
        "modality": modality,
        "chunk_index": chunk_index,
        "page_number": None,
        "start_seconds": None,
        "end_seconds": None,
        "content_hash": f"hash-{path}",
        "mtime": 1234.0,
        "preview": f"preview {path}",
        "dim": 32,
        "model_id": "test-model",
        "indexed_at": time.time(),
        "vector": vector,
    }


def test_lancedb_search_returns_hits_and_filters(tmp_path):
    cfg = Config(
        model={"truncate_dim": 32},
        store={"path": str(tmp_path / "index")},
    )
    store = create_store(cfg)

    text_vec = np.zeros(32, dtype=np.float32)
    text_vec[0] = 1
    image_vec = np.zeros(32, dtype=np.float32)
    image_vec[1] = 1

    store.upsert([
        _record("/docs/a.txt", "text", text_vec, chunk_index=0),
        _record("/images/b.jpg", "image", image_vec),
    ])

    hits = store.search(text_vec, top_k=2)
    assert len(hits) == 2
    assert hits[0].path == "/docs/a.txt"
    assert hits[0].chunk_index == 0

    image_hits = store.search(text_vec, top_k=2, modality_filter=["image"])
    assert len(image_hits) == 1
    assert image_hits[0].path == "/images/b.jpg"

    docs_hits = store.search(text_vec, top_k=2, path_prefix="/docs")
    assert len(docs_hits) == 1
    assert docs_hits[0].path == "/docs/a.txt"

    high_score_hits = store.search(text_vec, top_k=2, min_score=0.5)
    assert len(high_score_hits) == 1
    assert high_score_hits[0].path == "/docs/a.txt"


def test_lancedb_clear_failure_removes_path_failures(tmp_path):
    cfg = Config(
        model={"truncate_dim": 32},
        store={"path": str(tmp_path / "index")},
    )
    store = create_store(cfg)

    store.log_failure("/docs/a.txt", "old error")
    store.log_failure("/docs/b.txt", "new error")

    assert store.failure_count() == 2
    assert store.clear_failure("/docs/a.txt") == 1
    assert store.failure_count() == 1
    assert store.get_failures()[0]["path"] == "/docs/b.txt"


Localens benchmark copy
copy_index: 112
source_path: /home/kaustubh/localens/tests/test_store.py
