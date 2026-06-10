#!/usr/bin/env python3
"""Create a deterministic Localens benchmark corpus with an exact file count."""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
from collections import Counter
from pathlib import Path

from localens.config import load_config
from localens.walker import FileItem, walk_directories


DEFAULT_SOURCE_PATHS = [
    "/home/kaustubh/localens/fixtures",
    "/home/kaustubh/localens/localens",
    "/home/kaustubh/localens/tests",
    "/home/kaustubh/localens/scripts",
    "/home/kaustubh/localens/README.md",
    "/home/kaustubh/localens/SPECIFICATION.md",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an exact-size corpus for Localens benchmark runs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default="benchmarks/dot-100.localens.toml")
    parser.add_argument("--source-path", action="append", default=[], help="Source path to sample from. May be repeated.")
    parser.add_argument("--output", required=True, help="Output directory for generated corpus.")
    parser.add_argument("--files", type=int, required=True, help="Exact number of files to create.")
    parser.add_argument("--no-clean", action="store_true", help="Do not remove the output directory before writing.")
    return parser.parse_args()


def safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "-", value)
    value = value.strip(".-")
    return value[:80] or "file"


def scan_sources(config_path: str, source_paths: list[str], output_dir: Path) -> list[FileItem]:
    cfg = copy.deepcopy(load_config(config_path))
    cfg.index.directories = source_paths
    output_resolved = output_dir.resolve()
    items = []
    for item in walk_directories(cfg):
        try:
            item_path = Path(item.path).resolve()
            if item_path == output_resolved or output_resolved in item_path.parents:
                continue
        except OSError:
            pass
        items.append(item)
    return sorted(items, key=lambda item: (item.modality, item.path))


def write_copy(src: FileItem, dest: Path, copy_index: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    src_path = Path(src.path)
    if src.modality == "text":
        text = src_path.read_text(encoding="utf-8", errors="replace")
        text += (
            "\n\n"
            "Localens benchmark copy\n"
            f"copy_index: {copy_index}\n"
            f"source_path: {src.path}\n"
        )
        dest.write_text(text, encoding="utf-8")
        return
    shutil.copy2(src_path, dest)


def build_corpus(source_items: list[FileItem], output_dir: Path, file_count: int, clean: bool) -> list[Path]:
    if file_count < 1:
        raise ValueError("--files must be positive")
    if not source_items:
        raise ValueError("no eligible source files found")

    if clean and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for i in range(file_count):
        src = source_items[i % len(source_items)]
        src_path = Path(src.path)
        stem = safe_name(src_path.stem)
        suffix = src_path.suffix.lower()
        dest = output_dir / src.modality / f"{i + 1:05d}-{stem}{suffix}"
        write_copy(src, dest, i + 1)
        written.append(dest)
    return written


def main() -> int:
    args = parse_args()
    source_paths = args.source_path or DEFAULT_SOURCE_PATHS
    output_dir = Path(args.output).expanduser().resolve()
    source_items = scan_sources(args.config, source_paths, output_dir)
    written = build_corpus(source_items, output_dir, args.files, clean=not args.no_clean)

    src_counts = Counter(item.modality for item in source_items)
    out_counts = Counter(path.parent.name for path in written)
    summary = {
        "output": str(output_dir),
        "files": len(written),
        "source_files": len(source_items),
        "source_by_modality": dict(sorted(src_counts.items())),
        "output_by_modality": dict(sorted(out_counts.items())),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


Localens benchmark copy
copy_index: 182
source_path: /home/kaustubh/localens/scripts/make_benchmark_corpus.py
