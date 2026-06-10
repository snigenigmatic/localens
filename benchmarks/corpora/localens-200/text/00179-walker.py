"""File walker: scans directories, filters, hashes, detects modality."""

from __future__ import annotations

import fnmatch
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import xxhash

from localens.config import (
    ALL_EXTENSIONS,
    EXTENSION_TO_MODALITY,
    Config,
)

logger = logging.getLogger(__name__)

_WSL_MOUNT_PREFIX = "/mnt/"


@dataclass
class FileItem:
    path: str
    modality: str
    content_hash: str
    mtime: float
    size: int


def compute_hash(filepath: str, max_file_mb: int = 200) -> str:
    """Compute a fast content hash. For files > 50MB, use partial hashing."""
    size = os.path.getsize(filepath)
    partial_threshold = 50 * 1024 * 1024

    h = xxhash.xxh3_128()

    if size <= partial_threshold:
        with open(filepath, "rb") as f:
            while chunk := f.read(1024 * 1024):
                h.update(chunk)
    else:
        h.update(str(size).encode())
        h.update(str(os.path.getmtime(filepath)).encode())
        with open(filepath, "rb") as f:
            h.update(f.read(1024 * 1024))
            f.seek(max(0, size - 1024 * 1024))
            h.update(f.read(1024 * 1024))

    return h.hexdigest()


def detect_modality(filepath: str) -> str | None:
    ext = Path(filepath).suffix.lower()
    return EXTENSION_TO_MODALITY.get(ext)


def _matches_any(path: str, patterns: list[str]) -> bool:
    for pattern in patterns:
        if fnmatch.fnmatch(path, pattern):
            return True
    return False


def _make_file_item(filepath: str, config: Config, max_bytes: int, enabled_modalities: set[str]) -> FileItem | None:
    if _matches_any(filepath, config.index.exclude_globs):
        return None
    if config.index.include_globs and not _matches_any(filepath, config.index.include_globs):
        return None

    try:
        stat = os.stat(filepath)
    except OSError:
        return None

    if stat.st_size > max_bytes or stat.st_size == 0:
        return None

    modality = detect_modality(filepath)
    if modality is None or modality not in enabled_modalities:
        return None

    try:
        content_hash = compute_hash(filepath, config.index.max_file_mb)
    except OSError as e:
        logger.warning("Failed to hash %s: %s", filepath, e)
        return None

    return FileItem(
        path=filepath,
        modality=modality,
        content_hash=content_hash,
        mtime=stat.st_mtime,
        size=stat.st_size,
    )


def walk_directories(config: Config) -> list[FileItem]:
    """Walk configured paths and return file items to process.

    Entries in ``index.directories`` may be directories or individual files.
    """
    items: list[FileItem] = []
    seen: set[str] = set()
    max_bytes = config.index.max_file_mb * 1024 * 1024
    enabled_modalities = set(config.index.modalities)

    for dir_path in config.index.directories:
        dir_path = os.path.expanduser(dir_path)
        if os.path.isfile(dir_path):
            item = _make_file_item(dir_path, config, max_bytes, enabled_modalities)
            if item is not None:
                real_path = os.path.realpath(item.path)
                if real_path not in seen:
                    seen.add(real_path)
                    items.append(item)
            continue

        if not os.path.isdir(dir_path):
            logger.warning("Skipping non-existent path: %s", dir_path)
            continue

        if dir_path.startswith(_WSL_MOUNT_PREFIX):
            logger.warning(
                "Directory %s is under /mnt/ (Windows filesystem via 9p bridge). "
                "Indexing will be slow. Recommend using Linux filesystem paths.",
                dir_path,
            )

        for root, dirs, files in os.walk(dir_path, followlinks=False):
            dirs[:] = [
                d for d in dirs
                if not _matches_any(os.path.join(root, d) + "/", config.index.exclude_globs)
                and not d.startswith(".")
            ]

            for filename in files:
                filepath = os.path.join(root, filename)
                item = _make_file_item(filepath, config, max_bytes, enabled_modalities)
                if item is None:
                    continue
                real_path = os.path.realpath(item.path)
                if real_path in seen:
                    continue
                seen.add(real_path)
                items.append(item)

    logger.info("Walker found %d files across %d directories", len(items), len(config.index.directories))
    return items


Localens benchmark copy
copy_index: 179
source_path: /home/kaustubh/localens/localens/walker.py
