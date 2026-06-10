"""Per-modality preprocessing: text chunking, PDF rendering, thumbnails, etc."""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from localens.config import Config

logger = logging.getLogger(__name__)
_PDF_PREPROCESS_LOCK = threading.Lock()


@dataclass
class PreparedItem:
    """A single unit ready for embedding."""
    path: str
    parent_path: str
    modality: str
    content: Any  # str for text, path for media, PIL Image for rendered PDF page
    chunk_index: int | None = None
    page_number: int | None = None
    start_seconds: float | None = None
    end_seconds: float | None = None
    preview: str = ""
    content_hash: str = ""
    mtime: float = 0.0
    extra: dict = field(default_factory=dict)


def chunk_text(text: str, chunk_tokens: int = 512, overlap: int = 64) -> list[tuple[str, int]]:
    """Split text into overlapping chunks by approximate token count.

    Uses a simple word-based approximation (1 token ≈ 0.75 words).
    Returns list of (chunk_text, chunk_index).
    """
    words = text.split()
    words_per_chunk = int(chunk_tokens * 0.75)
    words_overlap = int(overlap * 0.75)

    if not words:
        return []

    if len(words) <= words_per_chunk:
        return [(text, 0)]

    chunks = []
    start = 0
    idx = 0
    while start < len(words):
        end = min(start + words_per_chunk, len(words))
        chunk = " ".join(words[start:end])
        chunks.append((chunk, idx))
        idx += 1
        start = end - words_overlap
        if start >= len(words) - words_overlap:
            break

    return chunks


def preprocess_text(filepath: str, config: Config, content_hash: str, mtime: float) -> list[PreparedItem]:
    """Read and chunk a text file."""
    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except Exception as e:
        logger.warning("Failed to read text file %s: %s", filepath, e)
        return []

    if not text.strip():
        return []

    chunks = chunk_text(text, config.index.text_chunk_tokens, config.index.text_chunk_overlap)
    items = []
    for chunk_text_str, chunk_idx in chunks:
        preview = chunk_text_str[:200].replace("\n", " ").strip()
        items.append(PreparedItem(
            path=filepath,
            parent_path=filepath,
            modality="text",
            content=chunk_text_str,
            chunk_index=chunk_idx,
            preview=preview,
            content_hash=content_hash,
            mtime=mtime,
        ))
    return items


def preprocess_image(filepath: str, config: Config, content_hash: str, mtime: float) -> list[PreparedItem]:
    """Prepare an image for embedding."""
    ext = Path(filepath).suffix.lower()
    if ext == ".svg":
        try:
            import cairosvg
            from PIL import Image
            import io
            png_data = cairosvg.svg2png(url=filepath)
            img = Image.open(io.BytesIO(png_data))
            return [PreparedItem(
                path=filepath,
                parent_path=filepath,
                modality="image",
                content=img,
                preview=f"[SVG] {Path(filepath).name}",
                content_hash=content_hash,
                mtime=mtime,
            )]
        except Exception as e:
            logger.warning("Failed to convert SVG %s: %s", filepath, e)
            return []

    return [PreparedItem(
        path=filepath,
        parent_path=filepath,
        modality="image",
        content=filepath,
        preview=f"[Image] {Path(filepath).name}",
        content_hash=content_hash,
        mtime=mtime,
    )]


def preprocess_pdf(filepath: str, config: Config, content_hash: str, mtime: float) -> list[PreparedItem]:
    """Render PDF pages as images and optionally extract text."""
    with _PDF_PREPROCESS_LOCK:
        return _preprocess_pdf_locked(filepath, config, content_hash, mtime)


def _preprocess_pdf_locked(filepath: str, config: Config, content_hash: str, mtime: float) -> list[PreparedItem]:
    """PDF preprocessing guarded by a process-local lock.

    libpdfium has crashed under concurrent threaded preprocessing in WSL, so
    Localens serializes PDF rendering while still allowing other modalities to
    preprocess in parallel.
    """
    items = []
    pdf = None
    try:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(filepath)
        n_pages = len(pdf)

        for page_idx in range(n_pages):
            page = pdf[page_idx]
            bitmap = page.render(scale=2)
            pil_image = bitmap.to_pil()

            items.append(PreparedItem(
                path=filepath,
                parent_path=filepath,
                modality="pdf",
                content=pil_image,
                page_number=page_idx,
                preview=f"[PDF p.{page_idx + 1}/{n_pages}] {Path(filepath).name}",
                content_hash=content_hash,
                mtime=mtime,
            ))

            if config.pdf.extract_text:
                try:
                    text = page.get_textpage().get_text_range()
                    if text and text.strip():
                        items.append(PreparedItem(
                            path=filepath,
                            parent_path=filepath,
                            modality="text",
                            content=text,
                            page_number=page_idx,
                            chunk_index=0,
                            preview=f"[PDF text p.{page_idx + 1}] {text[:150].strip()}",
                            content_hash=content_hash,
                            mtime=mtime,
                        ))
                except Exception:
                    pass

    except Exception as e:
        logger.warning("Failed to process PDF %s: %s", filepath, e)
    finally:
        if pdf is not None:
            try:
                pdf.close()
            except Exception:
                pass
    return items


def preprocess_audio(filepath: str, config: Config, content_hash: str, mtime: float) -> list[PreparedItem]:
    """Prepare audio file(s) for embedding."""
    try:
        import librosa
        duration = librosa.get_duration(path=filepath)
    except Exception:
        duration = 0.0

    window = config.audio.window_seconds
    if window > 0 and duration > window:
        items = []
        start = 0.0
        idx = 0
        while start < duration:
            end = min(start + window, duration)
            items.append(PreparedItem(
                path=filepath,
                parent_path=filepath,
                modality="audio",
                content=filepath,
                chunk_index=idx,
                start_seconds=start,
                end_seconds=end,
                preview=f"[Audio {start:.1f}s-{end:.1f}s] {Path(filepath).name}",
                content_hash=content_hash,
                mtime=mtime,
                extra={"start": start, "end": end},
            ))
            start += window
            idx += 1
        return items

    return [PreparedItem(
        path=filepath,
        parent_path=filepath,
        modality="audio",
        content=filepath,
        preview=f"[Audio {duration:.1f}s] {Path(filepath).name}",
        content_hash=content_hash,
        mtime=mtime,
    )]


def preprocess_video(filepath: str, config: Config, content_hash: str, mtime: float) -> list[PreparedItem]:
    """Prepare video file(s) for embedding."""
    try:
        import av
        with av.open(filepath) as container:
            stream = container.streams.video[0]
            duration = float(stream.duration * stream.time_base) if stream.duration else 0.0
    except Exception:
        duration = 0.0

    segment = config.video.segment_seconds
    if segment > 0 and duration > segment:
        items = []
        start = 0.0
        idx = 0
        while start < duration:
            end = min(start + segment, duration)
            items.append(PreparedItem(
                path=filepath,
                parent_path=filepath,
                modality="video",
                content=filepath,
                chunk_index=idx,
                start_seconds=start,
                end_seconds=end,
                preview=f"[Video {start:.1f}s-{end:.1f}s] {Path(filepath).name}",
                content_hash=content_hash,
                mtime=mtime,
                extra={"start": start, "end": end},
            ))
            start += segment
            idx += 1
        return items

    return [PreparedItem(
        path=filepath,
        parent_path=filepath,
        modality="video",
        content=filepath,
        preview=f"[Video {duration:.1f}s] {Path(filepath).name}",
        content_hash=content_hash,
        mtime=mtime,
    )]


PREPROCESSORS = {
    "text": preprocess_text,
    "image": preprocess_image,
    "pdf": preprocess_pdf,
    "audio": preprocess_audio,
    "video": preprocess_video,
}


def preprocess_file(filepath: str, modality: str, config: Config,
                     content_hash: str, mtime: float) -> list[PreparedItem]:
    """Route a file to its modality-specific preprocessor."""
    preprocessor = PREPROCESSORS.get(modality)
    if preprocessor is None:
        logger.warning("No preprocessor for modality %s", modality)
        return []
    return preprocessor(filepath, config, content_hash, mtime)
