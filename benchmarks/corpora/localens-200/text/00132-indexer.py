"""Indexing engine: orchestrates walking, preprocessing, embedding, and upserting."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Optional

import numpy as np

from localens.config import Config
from localens.embedding import EmbeddingService
from localens.models import IndexJob, IndexRecord
from localens.preprocessor import PreparedItem, preprocess_file
from localens.store import VectorStore
from localens.walker import FileItem, walk_directories

logger = logging.getLogger(__name__)


class IndexingEngine:
    def __init__(self, config: Config, embedding: EmbeddingService, store: VectorStore):
        self.config = config
        self.embedding = embedding
        self.store = store
        self.jobs: dict[str, IndexJob] = {}
        self._is_indexing = False

    @property
    def is_indexing(self) -> bool:
        return self._is_indexing

    def start_index(
        self,
        paths: list[str] | None = None,
        full: bool = False,
    ) -> IndexJob:
        job_id = uuid.uuid4().hex[:12]
        job = IndexJob(job_id=job_id, state="queued")
        self.jobs[job_id] = job
        return job

    def run_index(self, job_id: str, paths: list[str] | None = None, full: bool = False) -> None:
        """Run indexing synchronously. In practice called in a background thread."""
        job = self.jobs.get(job_id)
        if not job:
            return

        job.state = "running"
        self._is_indexing = True

        try:
            if paths:
                from localens.config import Config as _C
                import copy
                cfg = copy.deepcopy(self.config)
                cfg.index.directories = paths
            else:
                cfg = self.config

            file_items = walk_directories(cfg)
            job.total = len(file_items)

            if full:
                for item in file_items:
                    self.store.delete_by_path(item.path)
            else:
                existing_hashes = self.store.get_hashes()
                items_to_process = []
                for item in file_items:
                    existing = existing_hashes.get(item.path)
                    if existing == item.content_hash:
                        job.processed += 1
                        continue
                    elif existing is not None:
                        self.store.delete_by_path(item.path)
                    items_to_process.append(item)
                file_items = items_to_process

            self.store.set_metadata("model_id", self.config.model.id)
            self.store.set_metadata("dim", str(self.config.model.truncate_dim))
            self.store.set_metadata("last_index_time", str(time.time()))

            for item in file_items:
                try:
                    self._index_file(item)
                    self.store.clear_failure(item.path)
                    job.processed += 1
                except Exception as e:
                    logger.error("Failed to index %s: %s", item.path, e, exc_info=True)
                    job.failed += 1
                    self.store.log_failure(item.path, str(e))

            job.state = "done"
            logger.info("Indexing complete: %d processed, %d failed out of %d total",
                        job.processed, job.failed, job.total)

        except Exception as e:
            logger.error("Indexing job %s failed: %s", job_id, e, exc_info=True)
            job.state = "error"
        finally:
            self._is_indexing = False

    def _index_file(self, item: FileItem) -> None:
        prepared = preprocess_file(
            item.path, item.modality, self.config,
            item.content_hash, item.mtime,
        )
        if not prepared:
            return

        contents = [p.content for p in prepared]

        text_items = [p for p in prepared if isinstance(p.content, str)]
        media_items = [p for p in prepared if not isinstance(p.content, str)]

        records = []

        if text_items:
            text_contents = [p.content for p in text_items]
            vectors = self.embedding.embed_documents(text_contents)
            for p, vec in zip(text_items, vectors):
                record = self._make_record(p, vec)
                records.append(record)

        for p in media_items:
            vec = self.embedding.embed_documents([p.content])
            if vec.shape[0] > 0:
                record = self._make_record(p, vec[0])
                records.append(record)

        if records:
            self.store.upsert(records)

    def _make_record(self, p: PreparedItem, vector: np.ndarray) -> dict:
        rec_id = IndexRecord.make_id(p.path, p.chunk_index, p.modality)
        return {
            "id": rec_id,
            "path": p.path,
            "parent_path": p.parent_path,
            "modality": p.modality,
            "chunk_index": p.chunk_index,
            "page_number": p.page_number,
            "start_seconds": p.start_seconds,
            "end_seconds": p.end_seconds,
            "content_hash": p.content_hash,
            "mtime": p.mtime,
            "preview": p.preview,
            "dim": self.config.model.truncate_dim,
            "model_id": self.config.model.id,
            "indexed_at": time.time(),
            "vector": vector,
        }

    def sweep_deleted(self) -> int:
        """Remove records whose files no longer exist on disk."""
        import os
        paths = self.store.list_paths()
        deleted = 0
        for path in paths:
            if not os.path.exists(path):
                count = self.store.delete_by_path(path)
                deleted += count
                logger.info("Swept deleted file: %s (%d records)", path, count)
        return deleted


Localens benchmark copy
copy_index: 132
source_path: /home/kaustubh/localens/localens/indexer.py
