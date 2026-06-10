"""Indexing engine: orchestrates walking, preprocessing, embedding, and upserting."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait

import numpy as np

from localens.config import Config
from localens.embedding import EmbeddingService
from localens.models import IndexJob, IndexRecord, IndexScanResponse
from localens.preprocessor import PreparedItem, preprocess_file
from localens.store import VectorStore
from localens.walker import FileItem, walk_directories

logger = logging.getLogger(__name__)

LARGE_INDEX_THRESHOLD = 10_000


class IndexJobAlreadyRunning(RuntimeError):
    """Raised when a new indexing job is requested while another is active."""

    def __init__(self, job_id: str):
        self.job_id = job_id
        super().__init__(f"Index job already running: {job_id}")


class IndexingEngine:
    def __init__(self, config: Config, embedding: EmbeddingService, store: VectorStore):
        self.config = config
        self.embedding = embedding
        self.store = store
        self.jobs: dict[str, IndexJob] = {}
        self._is_indexing = False
        self._active_job_id: str | None = None
        self._state_lock = threading.Lock()

    @property
    def is_indexing(self) -> bool:
        with self._state_lock:
            return self._is_indexing

    def start_index(
        self,
        paths: list[str] | None = None,
        full: bool = False,
        min_files: int = 0,
        max_files: int = 0,
        confirm_large: bool = False,
    ) -> IndexJob:
        self._validate_bounds(min_files, max_files)
        with self._state_lock:
            active_job_id = self._active_job_id
            if active_job_id is not None:
                active_job = self.jobs.get(active_job_id)
                if active_job and active_job.state not in ("done", "error", "cancelled"):
                    raise IndexJobAlreadyRunning(active_job_id)
                self._active_job_id = None

            job_id = uuid.uuid4().hex[:12]
            job = IndexJob(job_id=job_id, state="queued")
            self.jobs[job_id] = job
            self._active_job_id = job_id
            self._is_indexing = True
            return job

    def cancel_job(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if not job:
            return False
        if job.state in ("done", "error", "cancelled"):
            return False
        job.cancel_requested = True
        job.message = "Cancellation requested"
        if job.state == "queued":
            job.state = "cancelled"
            job.phase = "cancelled"
            self._release_active_job(job_id)
        return True

    def scan_index(
        self,
        paths: list[str] | None = None,
        min_files: int = 0,
        max_files: int = 0,
    ) -> IndexScanResponse:
        self._validate_bounds(min_files, max_files)
        cfg = self._config_for_paths(paths)
        scan_limit = max_files + 1 if max_files > 0 else None
        file_items = walk_directories(cfg, max_items=scan_limit)
        truncated = max_files > 0 and len(file_items) > max_files
        selected = self._selected_items(file_items, max_files)
        self._validate_min_files(selected, min_files)
        return self._make_scan_response(
            cfg.index.directories,
            file_items,
            selected,
            min_files,
            max_files,
            truncated,
        )

    def run_index(
        self,
        job_id: str,
        paths: list[str] | None = None,
        full: bool = False,
        min_files: int = 0,
        max_files: int = 0,
        confirm_large: bool = False,
    ) -> None:
        """Run indexing synchronously. In practice called in a background thread."""
        job = self.jobs.get(job_id)
        if not job:
            return
        if job.cancel_requested or job.state == "cancelled":
            self._cancel_job(job, "Cancelled before indexing started")
            self._release_active_job(job_id)
            return
        if job.state in ("done", "error"):
            return

        job.state = "running"
        job.phase = "walking"
        job.message = None
        with self._state_lock:
            self._active_job_id = job_id
            self._is_indexing = True

        try:
            self._validate_bounds(min_files, max_files)
            cfg = self._config_for_paths(paths)

            def on_item(_item: FileItem) -> None:
                job.scanned += 1

            file_items = walk_directories(
                cfg,
                on_item=on_item,
                should_stop=lambda: job.cancel_requested,
                max_items=max_files or None,
            )

            if job.cancel_requested:
                job.state = "cancelled"
                job.phase = "cancelled"
                job.message = "Cancelled during file scan"
                return

            selected = self._selected_items(file_items, max_files)
            self._validate_min_files(selected, min_files)
            if max_files == 0 and len(selected) > LARGE_INDEX_THRESHOLD and not confirm_large:
                raise ValueError(
                    f"Refusing to index {len(selected)} files without confirmation. "
                    f"Pass confirm_large=true or max_files<= {LARGE_INDEX_THRESHOLD}."
                )

            job.phase = "filtering"
            job.selected = len(selected)
            job.total = len(selected)

            if full:
                for item in selected:
                    if job.cancel_requested:
                        job.state = "cancelled"
                        job.phase = "cancelled"
                        job.message = "Cancelled while deleting old records"
                        return
                    self.store.delete_by_path(item.path)
            else:
                existing_hashes = self.store.get_hashes()
                items_to_process = []
                for item in selected:
                    if job.cancel_requested:
                        job.state = "cancelled"
                        job.phase = "cancelled"
                        job.message = "Cancelled while filtering unchanged files"
                        return
                    existing = existing_hashes.get(item.path)
                    if existing == item.content_hash:
                        job.processed += 1
                        continue
                    elif existing is not None:
                        self.store.delete_by_path(item.path)
                    items_to_process.append(item)
                selected = items_to_process

            self.store.set_metadata("model_id", self.config.model.id)
            self.store.set_metadata("dim", str(self.config.model.truncate_dim))
            self.store.set_metadata("last_index_time", str(time.time()))

            job.phase = "indexing"
            if not self._index_selected_items(selected, job):
                return

            job.state = "done"
            job.phase = "done"
            job.message = "Indexing complete"
            logger.info("Indexing complete: %d processed, %d failed out of %d total",
                        job.processed, job.failed, job.total)

        except Exception as e:
            logger.error("Indexing job %s failed: %s", job_id, e, exc_info=True)
            job.state = "error"
            job.phase = "error"
            job.message = str(e)
        finally:
            self._release_active_job(job_id)

    def _index_selected_items(self, selected: list[FileItem], job: IndexJob) -> bool:
        workers = max(1, self.config.index.preprocess_workers)
        if workers == 1:
            return self._index_items_serial(selected, job)
        return self._index_items_parallel(selected, job, workers)

    def _index_items_serial(self, selected: list[FileItem], job: IndexJob) -> bool:
        for item in selected:
            if job.cancel_requested:
                self._cancel_job(job, "Cancelled during indexing")
                return False
            try:
                self._index_file(item)
                self.store.clear_failure(item.path)
                job.processed += 1
            except Exception as e:
                self._record_item_failure(job, item, e, exc_info=True)
        return True

    def _index_items_parallel(self, selected: list[FileItem], job: IndexJob, workers: int) -> bool:
        max_in_flight = max(workers, self.config.index.queue_size)
        pending: dict[Future[list[PreparedItem]], FileItem] = {}
        iterator = iter(selected)
        exhausted = False
        ready_files: list[tuple[FileItem, list[PreparedItem]]] = []

        def submit_until_full(executor: ThreadPoolExecutor) -> None:
            nonlocal exhausted
            while not exhausted and len(pending) < max_in_flight and not job.cancel_requested:
                try:
                    item = next(iterator)
                except StopIteration:
                    exhausted = True
                    return
                pending[executor.submit(self._preprocess_item, item)] = item

        def flush_ready(force: bool = False) -> bool:
            nonlocal ready_files
            prepared_count = sum(len(prepared) for _item, prepared in ready_files)
            if not force and prepared_count < self.config.index.embed_batch_size:
                return True
            if not ready_files:
                return True
            batch = ready_files
            ready_files = []
            return self._index_preprocessed_batch(batch, job)

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="localens-preprocess") as executor:
            submit_until_full(executor)

            while pending:
                if job.cancel_requested:
                    for future in pending:
                        future.cancel()
                    self._cancel_job(job, "Cancelled during preprocessing")
                    return False

                done, _pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                if not done:
                    continue

                for future in done:
                    item = pending.pop(future)
                    try:
                        prepared = future.result()
                    except Exception as e:
                        self._record_item_failure(job, item, e, exc_info=True)
                        continue

                    ready_files.append((item, prepared))
                    if not flush_ready():
                        return False

                submit_until_full(executor)

        return flush_ready(force=True)

    def _preprocess_item(self, item: FileItem) -> list[PreparedItem]:
        return preprocess_file(
            item.path,
            item.modality,
            self.config,
            item.content_hash,
            item.mtime,
        )

    def _index_preprocessed_batch(
        self,
        batch: list[tuple[FileItem, list[PreparedItem]]],
        job: IndexJob,
    ) -> bool:
        if job.cancel_requested:
            self._cancel_job(job, "Cancelled during indexing")
            return False

        prepared_items = [prepared for _item, prepared_list in batch for prepared in prepared_list]
        try:
            records = self._records_for_prepared_items(prepared_items)
            self._upsert_records(records)
        except Exception as e:
            logger.error("Failed to index batch of %d files: %s", len(batch), e, exc_info=True)
            return self._index_preprocessed_files_individually(batch, job)

        for item, _prepared in batch:
            self.store.clear_failure(item.path)
            job.processed += 1
        return True

    def _index_preprocessed_files_individually(
        self,
        batch: list[tuple[FileItem, list[PreparedItem]]],
        job: IndexJob,
    ) -> bool:
        for item, prepared in batch:
            if job.cancel_requested:
                self._cancel_job(job, "Cancelled during indexing")
                return False
            try:
                records = self._records_for_prepared_items(prepared)
                self._upsert_records(records)
                self.store.clear_failure(item.path)
                job.processed += 1
            except Exception as e:
                self._record_item_failure(job, item, e, exc_info=True)
        return True

    def _index_file(self, item: FileItem) -> None:
        prepared = preprocess_file(
            item.path, item.modality, self.config,
            item.content_hash, item.mtime,
        )
        records = self._records_for_prepared_items(prepared)
        self._upsert_records(records)

    def _records_for_prepared_items(self, prepared: list[PreparedItem]) -> list[dict]:
        text_items = [p for p in prepared if isinstance(p.content, str)]
        media_items = [p for p in prepared if not isinstance(p.content, str)]

        records = []

        for text_batch in self._chunks(text_items, self.config.index.embed_batch_size):
            text_contents = [p.content for p in text_batch]
            vectors = self.embedding.embed_documents(text_contents)
            for p, vec in zip(text_batch, vectors):
                record = self._make_record(p, vec)
                records.append(record)

        for p in media_items:
            vec = self.embedding.embed_documents([p.content])
            if vec.shape[0] > 0:
                record = self._make_record(p, vec[0])
                records.append(record)

        return records

    def _upsert_records(self, records: list[dict]) -> None:
        for record_batch in self._chunks(records, self.config.index.upsert_batch_size):
            self.store.upsert(record_batch)

    def _chunks(self, items: list, size: int):
        for start in range(0, len(items), max(1, size)):
            yield items[start:start + max(1, size)]

    def _record_item_failure(self, job: IndexJob, item: FileItem, error: Exception, exc_info: bool = False) -> None:
        logger.error("Failed to index %s: %s", item.path, error, exc_info=exc_info)
        job.failed += 1
        self.store.log_failure(item.path, str(error))

    def _cancel_job(self, job: IndexJob, message: str) -> None:
        job.state = "cancelled"
        job.phase = "cancelled"
        job.message = message

    def _release_active_job(self, job_id: str) -> None:
        with self._state_lock:
            if self._active_job_id == job_id:
                self._active_job_id = None
            self._is_indexing = self._active_job_id is not None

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

    def _config_for_paths(self, paths: list[str] | None) -> Config:
        if not paths:
            return self.config
        import copy
        cfg = copy.deepcopy(self.config)
        cfg.index.directories = paths
        return cfg

    def _validate_bounds(self, min_files: int, max_files: int) -> None:
        if min_files < 0 or max_files < 0:
            raise ValueError("min_files and max_files must be non-negative")
        if max_files > 0 and min_files > max_files:
            raise ValueError("min_files cannot be greater than max_files")

    def _selected_items(self, items: list[FileItem], max_files: int) -> list[FileItem]:
        if max_files > 0:
            return items[:max_files]
        return items

    def _validate_min_files(self, items: list[FileItem], min_files: int) -> None:
        if min_files > 0 and len(items) < min_files:
            raise ValueError(
                f"Selected {len(items)} eligible files, but min_files requires {min_files}."
            )

    def _make_scan_response(
        self,
        input_paths: list[str],
        eligible: list[FileItem],
        selected: list[FileItem],
        min_files: int,
        max_files: int,
        truncated: bool = False,
    ) -> IndexScanResponse:
        eligible_counts = Counter(item.modality for item in eligible)
        selected_counts = Counter(item.modality for item in selected)
        return IndexScanResponse(
            input_paths=input_paths,
            eligible_files=len(eligible),
            selected_files=len(selected),
            eligible_size_bytes=sum(item.size for item in eligible),
            selected_size_bytes=sum(item.size for item in selected),
            eligible_by_modality=dict(sorted(eligible_counts.items())),
            selected_by_modality=dict(sorted(selected_counts.items())),
            min_files=min_files,
            max_files=max_files,
            truncated=truncated,
            path_preview=[item.path for item in selected[:30]],
        )
