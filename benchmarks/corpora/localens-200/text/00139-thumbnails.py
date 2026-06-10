"""Thumbnail generation and serving for images, videos, PDFs."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

from localens.config import Config

logger = logging.getLogger(__name__)

THUMB_SIZE = (256, 256)


def get_thumb_dir(config: Config) -> Path:
    base = config.store.resolved_path / "thumbnails"
    base.mkdir(parents=True, exist_ok=True)
    return base


def thumb_path_for(config: Config, source_path: str, suffix: str = "") -> Path:
    h = hashlib.sha256((source_path + suffix).encode()).hexdigest()[:16]
    return get_thumb_dir(config) / f"{h}.jpg"


def generate_image_thumbnail(config: Config, source_path: str) -> str | None:
    out = thumb_path_for(config, source_path)
    if out.exists():
        return str(out)
    try:
        from PIL import Image
        img = Image.open(source_path)
        img.thumbnail(THUMB_SIZE)
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        img.save(str(out), "JPEG", quality=80)
        return str(out)
    except Exception as e:
        logger.warning("Failed to generate thumbnail for %s: %s", source_path, e)
        return None


def generate_video_thumbnail(config: Config, source_path: str) -> str | None:
    out = thumb_path_for(config, source_path, "_vid")
    if out.exists():
        return str(out)
    try:
        import av
        from PIL import Image

        with av.open(source_path) as container:
            stream = container.streams.video[0]
            duration = float(stream.duration * stream.time_base) if stream.duration else 0.0
            mid = duration / 2
            container.seek(int(mid * 1_000_000), any_frame=False)
            for frame in container.decode(video=0):
                img = frame.to_image()
                img.thumbnail(THUMB_SIZE)
                if img.mode in ("RGBA", "P"):
                    img = img.convert("RGB")
                img.save(str(out), "JPEG", quality=80)
                return str(out)
    except Exception as e:
        logger.warning("Failed to generate video thumbnail for %s: %s", source_path, e)
    return None


def generate_pdf_thumbnail(config: Config, source_path: str, page: int = 0) -> str | None:
    out = thumb_path_for(config, source_path, f"_pdf_p{page}")
    if out.exists():
        return str(out)
    try:
        import pypdfium2 as pdfium
        from PIL import Image

        pdf = pdfium.PdfDocument(source_path)
        if page >= len(pdf):
            return None
        p = pdf[page]
        bitmap = p.render(scale=1)
        img = bitmap.to_pil()
        img.thumbnail(THUMB_SIZE)
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        img.save(str(out), "JPEG", quality=80)
        pdf.close()
        return str(out)
    except Exception as e:
        logger.warning("Failed to generate PDF thumbnail for %s: %s", source_path, e)
    return None


Localens benchmark copy
copy_index: 139
source_path: /home/kaustubh/localens/localens/thumbnails.py
