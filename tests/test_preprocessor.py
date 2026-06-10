"""Tests for preprocessor: chunking, modality routing."""

import concurrent.futures
import os
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import pytest

from localens.config import load_config
from localens.preprocessor import chunk_text, preprocess_pdf, preprocess_text


def test_chunk_single_small():
    chunks = chunk_text("hello world", chunk_tokens=512, overlap=64)
    assert len(chunks) == 1
    assert chunks[0][0] == "hello world"
    assert chunks[0][1] == 0


def test_chunk_splits_long_text():
    text = " ".join(f"word{i}" for i in range(1000))
    chunks = chunk_text(text, chunk_tokens=100, overlap=10)
    assert len(chunks) > 1
    for chunk_text_str, idx in chunks:
        assert len(chunk_text_str) > 0
        assert isinstance(idx, int)


def test_chunk_overlap():
    words = [f"w{i}" for i in range(200)]
    text = " ".join(words)
    chunks = chunk_text(text, chunk_tokens=50, overlap=10)
    assert len(chunks) >= 2
    first_words = set(chunks[0][0].split())
    second_words = set(chunks[1][0].split())
    overlap = first_words & second_words
    assert len(overlap) > 0


def test_chunk_empty():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_preprocess_text_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("This is test content for preprocessing.")
        f.flush()

        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        cfg = load_config()
        items = preprocess_text(f.name, cfg, "hash123", 1234.0)
        assert len(items) == 1
        assert items[0].modality == "text"
        assert items[0].content_hash == "hash123"
        assert "test content" in items[0].preview
    os.unlink(f.name)


def test_preprocess_pdf_is_serialized(monkeypatch, tmp_path):
    active = 0
    max_active = 0
    lock = threading.Lock()

    class FakeBitmap:
        def to_pil(self):
            return object()

    class FakeTextPage:
        def get_text_range(self):
            return "pdf text"

    class FakePage:
        def render(self, scale):
            return FakeBitmap()

        def get_textpage(self):
            return FakeTextPage()

    class FakePdfDocument:
        def __init__(self, filepath):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.02)
            with lock:
                active -= 1

        def __len__(self):
            return 1

        def __getitem__(self, index):
            return FakePage()

        def close(self):
            return None

    monkeypatch.setitem(sys.modules, "pypdfium2", SimpleNamespace(PdfDocument=FakePdfDocument))
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    cfg = load_config()
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 fake")

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(preprocess_pdf, str(pdf_path), cfg, f"hash-{idx}", 123.0)
            for idx in range(2)
        ]
        results = [future.result() for future in futures]

    assert max_active == 1
    assert all(len(items) == 2 for items in results)
