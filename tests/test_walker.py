"""Tests for file walker."""

import os
import tempfile

import pytest

from localens.config import load_config
from localens.walker import compute_hash, detect_modality, walk_directories, FileItem


def test_detect_modality():
    assert detect_modality("test.jpg") == "image"
    assert detect_modality("test.mp4") == "video"
    assert detect_modality("test.wav") == "audio"
    assert detect_modality("test.pdf") == "pdf"
    assert detect_modality("test.py") == "text"
    assert detect_modality("test.unknown") is None


def test_hash_stability():
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f:
        f.write(b"hello world")
        f.flush()
        h1 = compute_hash(f.name)
        h2 = compute_hash(f.name)
        assert h1 == h2
    os.unlink(f.name)


def test_hash_changes_on_content():
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f:
        f.write(b"hello world")
        f.flush()
        h1 = compute_hash(f.name)

    with open(f.name, "wb") as fh:
        fh.write(b"hello world!")
    h2 = compute_hash(f.name)
    assert h1 != h2
    os.unlink(f.name)


def test_walk_finds_text_files():
    with tempfile.TemporaryDirectory() as tmpdir:
        for name in ["a.txt", "b.md", "c.py"]:
            with open(os.path.join(tmpdir, name), "w") as f:
                f.write("content " + name)

        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        cfg = load_config()
        cfg.index.directories = [tmpdir]

        items = walk_directories(cfg)
        assert len(items) == 3
        assert all(i.modality == "text" for i in items)


def test_walk_skips_empty_files():
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "empty.txt"), "w") as f:
            pass  # empty file

        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        cfg = load_config()
        cfg.index.directories = [tmpdir]

        items = walk_directories(cfg)
        assert len(items) == 0


def test_walk_respects_modality_filter():
    with tempfile.TemporaryDirectory() as tmpdir:
        for name in ["a.txt", "b.jpg", "c.mp3"]:
            with open(os.path.join(tmpdir, name), "wb") as f:
                f.write(b"x" * 100)

        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        cfg = load_config()
        cfg.index.directories = [tmpdir]
        cfg.index.modalities = ["text"]

        items = walk_directories(cfg)
        assert len(items) == 1
        assert items[0].modality == "text"


def test_walk_accepts_single_file_path():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("direct file indexing")
        f.flush()
        path = f.name

    try:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        cfg = load_config()
        cfg.index.directories = [path]

        items = walk_directories(cfg)
        assert len(items) == 1
        assert items[0].path == path
        assert items[0].modality == "text"
    finally:
        os.unlink(path)


def test_walk_single_file_respects_modality_filter():
    with tempfile.NamedTemporaryFile(mode="wb", suffix=".jpg", delete=False) as f:
        f.write(b"x" * 100)
        f.flush()
        path = f.name

    try:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        cfg = load_config()
        cfg.index.directories = [path]
        cfg.index.modalities = ["text"]

        items = walk_directories(cfg)
        assert items == []
    finally:
        os.unlink(path)


def test_walk_deduplicates_direct_file_and_directory():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "a.txt")
        with open(path, "w") as f:
            f.write("duplicate source")

        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        cfg = load_config()
        cfg.index.directories = [tmpdir, path]

        items = walk_directories(cfg)
        assert len(items) == 1
        assert items[0].path == path


def test_walk_reports_items_and_respects_max_items():
    with tempfile.TemporaryDirectory() as tmpdir:
        for name in ["a.txt", "b.txt", "c.txt"]:
            with open(os.path.join(tmpdir, name), "w") as f:
                f.write("content " + name)

        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        cfg = load_config()
        cfg.index.directories = [tmpdir]

        reported = []
        items = walk_directories(cfg, on_item=reported.append, max_items=2)

        assert len(items) == 2
        assert [i.path for i in reported] == [i.path for i in items]


def test_walk_stops_when_requested():
    with tempfile.TemporaryDirectory() as tmpdir:
        for name in ["a.txt", "b.txt", "c.txt"]:
            with open(os.path.join(tmpdir, name), "w") as f:
                f.write("content " + name)

        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        cfg = load_config()
        cfg.index.directories = [tmpdir]

        seen = []

        def on_item(item):
            seen.append(item.path)

        items = walk_directories(cfg, on_item=on_item, should_stop=lambda: len(seen) >= 1)

        assert len(items) == 1
