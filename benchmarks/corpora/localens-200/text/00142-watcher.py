"""File system watcher for incremental indexing."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

from localens.config import Config, EXTENSION_TO_MODALITY
from localens.embedding import EmbeddingService
from localens.indexer import IndexingEngine
from localens.preprocessor import preprocess_file
from localens.store import VectorStore
from localens.walker import FileItem, compute_hash, detect_modality

logger = logging.getLogger(__name__)


class FileWatcher:
    def __init__(self, config: Config, indexer: IndexingEngine):
        self.config = config
        self.indexer = indexer
        self._observer = None

    def start(self) -> None:
        from watchdog.observers import Observer
        from watchdog.events import FileSystemEventHandler

        debounce_ms = self.config.watch.debounce_ms
        pending: dict[str, float] = {}

        class Handler(FileSystemEventHandler):
            def __init__(self, watcher: FileWatcher):
                self.watcher = watcher

            def on_created(self, event):
                if not event.is_directory:
                    self._handle(event.src_path)

            def on_modified(self, event):
                if not event.is_directory:
                    self._handle(event.src_path)

            def on_deleted(self, event):
                if not event.is_directory:
                    path = event.src_path
                    logger.info("File deleted: %s", path)
                    self.watcher.indexer.store.delete_by_path(path)

            def _handle(self, path: str):
                modality = detect_modality(path)
                if modality is None:
                    return
                now = time.time()
                if path in pending and (now - pending[path]) < debounce_ms / 1000:
                    return
                pending[path] = now
                logger.info("File changed: %s (%s)", path, modality)
                try:
                    content_hash = compute_hash(path, self.watcher.config.index.max_file_mb)
                    mtime = os.path.getmtime(path)
                    item = FileItem(
                        path=path,
                        modality=modality,
                        content_hash=content_hash,
                        mtime=mtime,
                        size=os.path.getsize(path),
                    )
                    self.watcher.indexer.store.delete_by_path(path)
                    self.watcher.indexer._index_file(item)
                except Exception as e:
                    logger.error("Watch handler failed for %s: %s", path, e)

        observer = Observer()
        handler = Handler(self)
        for d in self.config.index.directories:
            d = os.path.expanduser(d)
            if os.path.isdir(d):
                observer.schedule(handler, d, recursive=True)
                logger.info("Watching directory: %s", d)

        observer.start()
        self._observer = observer
        logger.info("File watcher started (debounce=%dms)", debounce_ms)

    def stop(self) -> None:
        if self._observer:
            self._observer.stop()
            self._observer.join()
            logger.info("File watcher stopped")


Localens benchmark copy
copy_index: 142
source_path: /home/kaustubh/localens/localens/watcher.py
