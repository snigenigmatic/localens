"""Vector store interface and LanceDB implementation."""

from __future__ import annotations

import logging
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import numpy as np
import pyarrow as pa

from localens.config import Config
from localens.models import IndexRecord, SearchHit

logger = logging.getLogger(__name__)

def _make_schema(dim: int = 1024) -> pa.Schema:
    return pa.schema([
        pa.field("id", pa.string()),
        pa.field("path", pa.string()),
        pa.field("parent_path", pa.string()),
        pa.field("modality", pa.string()),
        pa.field("chunk_index", pa.int32()),
        pa.field("page_number", pa.int32()),
        pa.field("start_seconds", pa.float32()),
        pa.field("end_seconds", pa.float32()),
        pa.field("content_hash", pa.string()),
        pa.field("mtime", pa.float64()),
        pa.field("preview", pa.string()),
        pa.field("dim", pa.int32()),
        pa.field("model_id", pa.string()),
        pa.field("indexed_at", pa.float64()),
        pa.field("vector", pa.list_(pa.float32(), list_size=dim)),
    ])


class VectorStore(ABC):
    @abstractmethod
    def initialize(self) -> None: ...
    @abstractmethod
    def upsert(self, records: list[dict]) -> None: ...
    @abstractmethod
    def delete_by_path(self, path: str) -> int: ...
    @abstractmethod
    def search(self, vector: np.ndarray, top_k: int = 20,
               modality_filter: list[str] | None = None,
               path_prefix: str | None = None,
               min_score: float = 0.0) -> list[SearchHit]: ...
    @abstractmethod
    def count(self) -> int: ...
    @abstractmethod
    def list_paths(self) -> set[str]: ...
    @abstractmethod
    def get_hashes(self) -> dict[str, str]: ...
    @abstractmethod
    def stats(self) -> dict: ...
    @abstractmethod
    def get_metadata(self) -> dict: ...
    @abstractmethod
    def set_metadata(self, key: str, value: str) -> None: ...
    @abstractmethod
    def failure_count(self) -> int: ...
    @abstractmethod
    def log_failure(self, path: str, error: str) -> None: ...
    @abstractmethod
    def clear_failure(self, path: str) -> int: ...
    @abstractmethod
    def get_failures(self) -> list[dict]: ...
    @abstractmethod
    def clear(self) -> None: ...


def _arrow_table_to_dicts(table: pa.Table) -> list[dict]:
    """Convert a pyarrow Table to a list of dicts without pandas."""
    cols = table.column_names
    arrays = {c: table.column(c).to_pylist() for c in cols}
    n = table.num_rows
    return [{c: arrays[c][i] for c in cols} for i in range(n)]


def _list_table_names(db) -> set[str]:
    if hasattr(db, "list_tables"):
        tables = db.list_tables()
        return set(tables.tables if hasattr(tables, "tables") else tables)
    return set(db.table_names())


class LanceDBStore(VectorStore):
    def __init__(self, config: Config):
        self.config = config
        self.db_path = config.store.resolved_path
        self.dim = config.model.truncate_dim
        self.schema = _make_schema(self.dim)
        self.db = None
        self._docs_table = None
        self._meta_table = None
        self._fail_table = None

    def initialize(self) -> None:
        import lancedb

        self.db_path.mkdir(parents=True, exist_ok=True)
        self.db = lancedb.connect(str(self.db_path))
        table_names = _list_table_names(self.db)

        if "documents" in table_names:
            self._docs_table = self.db.open_table("documents")
        else:
            self._docs_table = self.db.create_table("documents", schema=self.schema)

        meta_schema = pa.schema([
            pa.field("key", pa.string()),
            pa.field("value", pa.string()),
        ])
        if "metadata" in table_names:
            self._meta_table = self.db.open_table("metadata")
        else:
            self._meta_table = self.db.create_table("metadata", schema=meta_schema)

        fail_schema = pa.schema([
            pa.field("path", pa.string()),
            pa.field("error", pa.string()),
            pa.field("timestamp", pa.float64()),
        ])
        if "failures" in table_names:
            self._fail_table = self.db.open_table("failures")
        else:
            self._fail_table = self.db.create_table("failures", schema=fail_schema)

    def _read_table_arrow(self, tbl) -> pa.Table:
        """Read full table as pyarrow Table (works without pylance)."""
        return tbl.search().limit(1_000_000).to_arrow()

    def upsert(self, records: list[dict]) -> None:
        if not records:
            return
        for rec in records:
            vec = rec.get("vector")
            if vec is not None and not isinstance(vec, list):
                rec["vector"] = vec.tolist() if hasattr(vec, "tolist") else list(vec)
            for field in ("chunk_index", "page_number"):
                if rec.get(field) is None:
                    rec[field] = -1
            for field in ("start_seconds", "end_seconds"):
                if rec.get(field) is None:
                    rec[field] = -1.0

        ids = [r["id"] for r in records]
        try:
            self._docs_table.delete(f"id IN {ids!r}")
        except Exception:
            pass

        table = pa.Table.from_pylist(records, schema=self.schema)
        self._docs_table.add(table)

    def delete_by_path(self, path: str) -> int:
        before = self.count()
        try:
            self._docs_table.delete(f"path = '{_escape(path)}'")
        except Exception:
            pass
        return before - self.count()

    def search(self, vector: np.ndarray, top_k: int = 20,
               modality_filter: list[str] | None = None,
               path_prefix: str | None = None,
               min_score: float = 0.0) -> list[SearchHit]:
        if self.count() == 0:
            return []

        vec_list = vector.tolist() if hasattr(vector, "tolist") else list(vector)

        try:
            results_table = (
                self._docs_table
                .search(vec_list, vector_column_name="vector")
                .metric("cosine")
                .limit(top_k * 3)
                .to_arrow()
            )
        except Exception:
            return []

        if results_table.num_rows == 0:
            return []

        rows = _arrow_table_to_dicts(results_table)
        hits = []
        for row in rows:
            if "_distance" in row:
                score = 1.0 - row["_distance"]
            elif "_score" in row:
                score = row["_score"]
            else:
                score = 0.0

            if modality_filter and row["modality"] not in modality_filter:
                continue
            if path_prefix and not row["path"].startswith(path_prefix):
                continue
            if min_score > 0 and score < min_score:
                continue

            hits.append(SearchHit(
                path=row["path"],
                parent_path=row["parent_path"],
                modality=row["modality"],
                score=float(score),
                preview=row.get("preview", ""),
                chunk_index=None if row.get("chunk_index", -1) == -1 else int(row["chunk_index"]),
                page_number=None if row.get("page_number", -1) == -1 else int(row["page_number"]),
                start_seconds=None if row.get("start_seconds", -1.0) < 0 else float(row["start_seconds"]),
                end_seconds=None if row.get("end_seconds", -1.0) < 0 else float(row["end_seconds"]),
            ))
            if len(hits) >= top_k:
                break
        return hits

    def count(self) -> int:
        try:
            return self._docs_table.count_rows()
        except Exception:
            return 0

    def list_paths(self) -> set[str]:
        try:
            arrow_tbl = self._read_table_arrow(self._docs_table)
            return set(arrow_tbl.column("path").to_pylist())
        except Exception:
            return set()

    def get_hashes(self) -> dict[str, str]:
        """Return {path: content_hash} for all records."""
        try:
            arrow_tbl = self._read_table_arrow(self._docs_table)
            paths = arrow_tbl.column("path").to_pylist()
            hashes = arrow_tbl.column("content_hash").to_pylist()
            return dict(zip(paths, hashes))
        except Exception:
            return {}

    def stats(self) -> dict:
        try:
            arrow_tbl = self._read_table_arrow(self._docs_table)
            mods = arrow_tbl.column("modality").to_pylist()
            by_mod: dict[str, int] = {}
            for m in mods:
                by_mod[m] = by_mod.get(m, 0) + 1
        except Exception:
            by_mod = {}

        size = 0
        for root, _dirs, files in os.walk(self.db_path):
            for f in files:
                size += os.path.getsize(os.path.join(root, f))

        return {
            "total_docs": self.count(),
            "by_modality": by_mod,
            "index_size_bytes": size,
        }

    def get_metadata(self) -> dict:
        try:
            arrow_tbl = self._read_table_arrow(self._meta_table)
            keys = arrow_tbl.column("key").to_pylist()
            values = arrow_tbl.column("value").to_pylist()
            return dict(zip(keys, values))
        except Exception:
            return {}

    def set_metadata(self, key: str, value: str) -> None:
        try:
            self._meta_table.delete(f"key = '{_escape(key)}'")
        except Exception:
            pass
        table = pa.Table.from_pylist([{"key": key, "value": value}])
        self._meta_table.add(table)

    def failure_count(self) -> int:
        try:
            return self._fail_table.count_rows()
        except Exception:
            return 0

    def log_failure(self, path: str, error: str) -> None:
        table = pa.Table.from_pylist([{"path": path, "error": error, "timestamp": time.time()}])
        self._fail_table.add(table)

    def clear_failure(self, path: str) -> int:
        before = self.failure_count()
        try:
            self._fail_table.delete(f"path = '{_escape(path)}'")
        except Exception:
            pass
        return before - self.failure_count()

    def get_failures(self) -> list[dict]:
        try:
            arrow_tbl = self._read_table_arrow(self._fail_table)
            return _arrow_table_to_dicts(arrow_tbl)
        except Exception:
            return []

    def clear(self) -> None:
        if self.db is not None:
            for name in ("documents", "metadata", "failures"):
                try:
                    self.db.drop_table(name)
                except Exception:
                    pass
            self.initialize()


def _escape(s: str) -> str:
    return s.replace("'", "''")


def create_store(config: Config) -> VectorStore:
    if config.store.backend == "lancedb":
        store = LanceDBStore(config)
    else:
        raise NotImplementedError(f"Store backend {config.store.backend!r} not implemented yet")
    store.initialize()
    return store


Localens benchmark copy
copy_index: 176
source_path: /home/kaustubh/localens/localens/store.py
