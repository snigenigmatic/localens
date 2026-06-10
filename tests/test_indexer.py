from __future__ import annotations

import os

import numpy as np
import pytest

from localens.config import load_config
from localens.indexer import IndexingEngine


class FakeEmbedding:
    def __init__(self, dim: int):
        self.dim = dim

    def embed_documents(self, items):
        vectors = np.zeros((len(items), self.dim), dtype=np.float32)
        vectors[:, 0] = 1.0
        return vectors


class FakeStore:
    def __init__(self):
        self.records = []
        self.failures = []
        self.metadata = {}
        self.hashes = {}
        self.deleted = []

    def delete_by_path(self, path):
        self.deleted.append(path)
        before = len(self.records)
        self.records = [r for r in self.records if r["path"] != path]
        return before - len(self.records)

    def get_hashes(self):
        return dict(self.hashes)

    def set_metadata(self, key, value):
        self.metadata[key] = value

    def clear_failure(self, path):
        before = len(self.failures)
        self.failures = [f for f in self.failures if f["path"] != path]
        return before - len(self.failures)

    def log_failure(self, path, error):
        self.failures.append({"path": path, "error": error})

    def upsert(self, records):
        self.records.extend(records)

    def list_paths(self):
        return {r["path"] for r in self.records}


def _config_for_dir(path):
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    cfg = load_config()
    cfg.index.directories = [str(path)]
    cfg.model.truncate_dim = 32
    return cfg


def _write_text_files(tmp_path, count):
    for i in range(count):
        (tmp_path / f"{i}.txt").write_text(f"file {i}", encoding="utf-8")


def _engine(cfg):
    return IndexingEngine(cfg, FakeEmbedding(cfg.model.truncate_dim), FakeStore())


def test_scan_index_enforces_min_files(tmp_path):
    _write_text_files(tmp_path, 2)
    cfg = _config_for_dir(tmp_path)
    engine = _engine(cfg)

    with pytest.raises(ValueError, match="min_files requires 3"):
        engine.scan_index(min_files=3)


def test_scan_index_reports_selected_files(tmp_path):
    _write_text_files(tmp_path, 3)
    cfg = _config_for_dir(tmp_path)
    engine = _engine(cfg)

    scan = engine.scan_index(max_files=2)

    assert scan.eligible_files == 3
    assert scan.selected_files == 2
    assert scan.selected_by_modality == {"text": 2}


def test_run_index_respects_max_files(tmp_path):
    _write_text_files(tmp_path, 3)
    cfg = _config_for_dir(tmp_path)
    engine = _engine(cfg)

    job = engine.start_index(max_files=2)
    engine.run_index(job.job_id, max_files=2)

    assert job.state == "done"
    assert job.phase == "done"
    assert job.scanned == 2
    assert job.selected == 2
    assert job.total == 2
    assert job.processed == 2
    assert len(engine.store.records) == 2


def test_run_index_can_cancel_after_current_file(tmp_path):
    _write_text_files(tmp_path, 3)
    cfg = _config_for_dir(tmp_path)
    engine = _engine(cfg)
    job = engine.start_index()
    calls = 0

    def index_and_cancel(_item):
        nonlocal calls
        calls += 1
        if calls == 1:
            assert engine.cancel_job(job.job_id) is True

    engine._index_file = index_and_cancel

    engine.run_index(job.job_id)

    assert job.state == "cancelled"
    assert job.phase == "cancelled"
    assert job.processed == 1
    assert calls == 1
