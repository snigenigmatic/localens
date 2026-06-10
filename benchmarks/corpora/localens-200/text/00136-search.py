"""Search service: any-to-any query routing."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from localens.config import Config
from localens.embedding import EmbeddingService
from localens.models import GroupedHit, SearchHit, SearchResponse
from localens.store import VectorStore

logger = logging.getLogger(__name__)


class SearchService:
    def __init__(self, config: Config, embedding: EmbeddingService, store: VectorStore):
        self.config = config
        self.embedding = embedding
        self.store = store

    def search(
        self,
        query: str | None = None,
        query_file: str | None = None,
        query_files: list[str] | None = None,
        modalities: list[str] | None = None,
        top_k: int = 20,
        min_score: float = 0.0,
        dir: str | None = None,
        group_by_file: bool = False,
    ) -> SearchResponse:
        start = time.time()

        self._validate_index()

        if query is not None:
            query_input = query
        elif query_file is not None:
            query_input = query_file
        elif query_files is not None and len(query_files) > 0:
            query_input = tuple(query_files)
        else:
            raise ValueError("Exactly one of query, query_file, or query_files must be set")

        vector = self.embedding.embed_query(query_input)

        hits = self.store.search(
            vector=vector,
            top_k=top_k,
            modality_filter=modalities,
            path_prefix=dir,
            min_score=min_score,
        )

        took_ms = (time.time() - start) * 1000

        if group_by_file:
            grouped = self._group_hits(hits)
            return SearchResponse(hits=grouped, took_ms=took_ms)

        return SearchResponse(hits=hits, took_ms=took_ms)

    def _validate_index(self) -> None:
        meta = self.store.get_metadata()
        stored_model = meta.get("model_id")
        stored_dim = meta.get("dim")

        if stored_model and stored_model != self.config.model.id:
            raise IndexModelMismatch(
                f"Index was built with model {stored_model!r} but config uses {self.config.model.id!r}. "
                "Reindex required."
            )
        if stored_dim and int(stored_dim) != self.config.model.truncate_dim:
            raise IndexModelMismatch(
                f"Index was built with dim={stored_dim} but config uses dim={self.config.model.truncate_dim}. "
                "Reindex required."
            )

    def _group_hits(self, hits: list[SearchHit]) -> list[GroupedHit]:
        groups: dict[str, list[SearchHit]] = defaultdict(list)
        for hit in hits:
            groups[hit.parent_path].append(hit)

        result = []
        for parent_path, group_hits in groups.items():
            group_hits.sort(key=lambda h: h.score, reverse=True)
            result.append(GroupedHit(
                parent_path=parent_path,
                modality=group_hits[0].modality,
                best_score=group_hits[0].score,
                hits=group_hits,
            ))
        result.sort(key=lambda g: g.best_score, reverse=True)
        return result


class IndexModelMismatch(Exception):
    pass


Localens benchmark copy
copy_index: 136
source_path: /home/kaustubh/localens/localens/search.py
