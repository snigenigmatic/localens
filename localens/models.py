"""Data models for index records, search requests/responses."""

from __future__ import annotations

import hashlib
import time
from typing import Optional

from pydantic import BaseModel, Field


class IndexRecord(BaseModel):
    """One record per indexed unit (chunk, page, image, audio window, video segment)."""
    id: str
    path: str
    parent_path: str
    modality: str  # text | image | audio | video | pdf
    chunk_index: Optional[int] = None
    page_number: Optional[int] = None
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None
    content_hash: str
    mtime: float
    preview: str = ""
    dim: int
    model_id: str
    indexed_at: float = Field(default_factory=time.time)

    @staticmethod
    def make_id(path: str, chunk_index: int | None, modality: str) -> str:
        key = f"{path}:{chunk_index}:{modality}"
        return hashlib.sha256(key.encode()).hexdigest()[:32]


class SearchRequest(BaseModel):
    query: Optional[str] = None
    query_file: Optional[str] = None
    query_files: Optional[list[str]] = None
    modalities: list[str] = Field(default_factory=lambda: ["text", "image", "audio", "video", "pdf"])
    top_k: int = 20
    min_score: float = 0.0
    dir: Optional[str] = None
    group_by_file: bool = False


class SearchHit(BaseModel):
    path: str
    parent_path: str
    modality: str
    score: float
    preview: str = ""
    chunk_index: Optional[int] = None
    page_number: Optional[int] = None
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None


class GroupedHit(BaseModel):
    parent_path: str
    modality: str
    best_score: float
    hits: list[SearchHit]


class SearchResponse(BaseModel):
    hits: list[SearchHit | GroupedHit]
    took_ms: float


class IndexRequest(BaseModel):
    paths: Optional[list[str]] = None
    full: bool = False
    min_files: int = Field(default=0, ge=0)
    max_files: int = Field(default=0, ge=0)
    confirm_large: bool = False


class IndexScanRequest(BaseModel):
    paths: Optional[list[str]] = None
    min_files: int = Field(default=0, ge=0)
    max_files: int = Field(default=0, ge=0)


class IndexScanResponse(BaseModel):
    input_paths: list[str]
    eligible_files: int
    selected_files: int
    eligible_size_bytes: int
    selected_size_bytes: int
    eligible_by_modality: dict[str, int]
    selected_by_modality: dict[str, int]
    min_files: int = 0
    max_files: int = 0
    truncated: bool = False
    path_preview: list[str] = Field(default_factory=list)


class IndexJob(BaseModel):
    job_id: str
    state: str = "queued"  # queued | running | done | error | cancelled
    phase: str = "queued"  # queued | walking | filtering | indexing | done | error | cancelled
    processed: int = 0
    total: int = 0
    scanned: int = 0
    selected: int = 0
    failed: int = 0
    eta_seconds: Optional[float] = None
    cancel_requested: bool = False
    message: Optional[str] = None


class StatsResponse(BaseModel):
    model_id: str
    dim: int
    total_docs: int
    by_modality: dict[str, int]
    index_size_bytes: int
    last_index_time: Optional[float] = None
    failure_count: int = 0


class HealthResponse(BaseModel):
    status: str = "ok"
    model_id: str
    dim: int
    doc_count: int
    indexing: bool
