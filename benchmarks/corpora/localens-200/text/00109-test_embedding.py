"""Tests for embedding service glue behavior."""

import pytest

from localens.config import Config
from localens.embedding import EmbeddingService, _is_signature_type_error


class _FakeModel:
    def __init__(self, first_module):
        self.first_module = first_module

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return self.first_module


class _FakeModule:
    def __init__(self, processor):
        self.processor = processor


def test_validate_loaded_model_rejects_missing_multimodal_processor():
    service = EmbeddingService(Config())
    service._model = _FakeModel(_FakeModule(processor=None))

    with pytest.raises(RuntimeError, match="multimodal processor failed to load"):
        service._validate_loaded_model()


def test_validate_loaded_model_allows_text_only_without_processor():
    service = EmbeddingService(
        Config(model={"modality_load": "text"}, index={"modalities": ["text"]})
    )
    service._model = _FakeModel(_FakeModule(processor=None))

    service._validate_loaded_model()


def test_signature_type_error_detection_is_narrow():
    assert _is_signature_type_error(TypeError("got an unexpected keyword argument 'prompt_name'"))
    assert not _is_signature_type_error(TypeError("'NoneType' object is not callable"))


Localens benchmark copy
copy_index: 109
source_path: /home/kaustubh/localens/tests/test_embedding.py
