"""Embedding service wrapping jina-embeddings-v5-omni via sentence-transformers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Union

import numpy as np

from localens.config import Config

logger = logging.getLogger(__name__)

Modal = Union[str, Path, Any]  # text, file path, PIL Image, ndarray, or tuple for fused


class EmbeddingService:
    """Wraps the jina-v5-omni model for document and query encoding."""

    def __init__(self, config: Config):
        self.config = config
        self.model_id = config.model.id
        self.truncate_dim = config.model.truncate_dim
        self._model = None

    def load(self) -> None:
        """Load the model. Call once at startup."""
        import torch
        from sentence_transformers import SentenceTransformer

        device = self.config.model.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cpu":
                logger.warning("CUDA not available, falling back to CPU. Expect slower performance.")

        logger.info("Loading model %s on %s (modality=%s, dim=%d)",
                     self.model_id, device, self.config.model.modality_load, self.truncate_dim)

        self._model = SentenceTransformer(
            self.model_id,
            trust_remote_code=True,
            model_kwargs={
                "default_task": "retrieval",
                "modality": self.config.model.modality_load,
            },
            device=device,
        )
        self._validate_loaded_model()
        logger.info("Model loaded successfully.")

    @property
    def model(self):
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        return self._model

    def embed_documents(self, items: list[Modal]) -> np.ndarray:
        """Encode items using the document-side encoder. Returns (N, truncate_dim) unit-norm array."""
        if not items:
            return np.empty((0, self.truncate_dim), dtype=np.float32)

        try:
            vectors = self.model.encode_document(
                items,
                batch_size=self.config.model.batch_size_text,
            )
        except AttributeError:
            vectors = self.model.encode(
                items,
                batch_size=self.config.model.batch_size_text,
                prompt_name="retrieval.passage",
            )
        except TypeError as e:
            if not _is_signature_type_error(e):
                raise
            vectors = self.model.encode(
                items,
                batch_size=self.config.model.batch_size_text,
                prompt_name="retrieval.passage",
            )

        vectors = np.array(vectors, dtype=np.float32)
        vectors = self._truncate_and_normalize(vectors)
        return vectors

    def embed_query(self, item: Modal) -> np.ndarray:
        """Encode a single query using the query-side encoder. Returns (truncate_dim,) unit-norm vector."""
        try:
            vector = self.model.encode_query(item)
        except AttributeError:
            vector = self.model.encode(
                item,
                prompt_name="retrieval.query",
            )
        except TypeError as e:
            if not _is_signature_type_error(e):
                raise
            vector = self.model.encode(
                item,
                prompt_name="retrieval.query",
            )

        vector = np.array(vector, dtype=np.float32)
        if vector.ndim == 2:
            vector = vector[0]
        vector = self._truncate_and_normalize_single(vector)
        return vector

    def _truncate_and_normalize(self, vectors: np.ndarray) -> np.ndarray:
        """Matryoshka truncation + L2 re-normalization."""
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        vectors = vectors[:, :self.truncate_dim]
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return vectors / norms

    def _truncate_and_normalize_single(self, vector: np.ndarray) -> np.ndarray:
        vector = vector[:self.truncate_dim]
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector

    def _validate_loaded_model(self) -> None:
        if self.config.model.modality_load == "text":
            return

        try:
            first_module = self.model[0]
        except Exception:
            return

        if getattr(first_module, "processor", None) is not None:
            return

        raise RuntimeError(
            "The multimodal processor failed to load for "
            f"{self.model_id!r}. Install the matching torchvision package "
            "for the active torch version, or set model.modality_load='text' "
            "and index.modalities=['text'] for text-only use."
        )


def _is_signature_type_error(exc: TypeError) -> bool:
    message = str(exc)
    return (
        "unexpected keyword argument" in message
        or "got an unexpected keyword" in message
        or "missing 1 required positional argument" in message
    )


Localens benchmark copy
copy_index: 169
source_path: /home/kaustubh/localens/localens/embedding.py
