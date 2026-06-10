"""Tests for config loading and validation."""

import os
import tempfile
from pathlib import Path

import pytest

from localens.config import Config, load_config, EXTENSION_TO_MODALITY, VALID_TRUNCATE_DIMS


def test_default_config_loads():
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    cfg = load_config()
    assert cfg.model.id == "jinaai/jina-embeddings-v5-omni-small"
    assert cfg.model.truncate_dim == 1024
    assert cfg.server.host == "127.0.0.1"
    assert cfg.server.port == 8077


def test_modality_detection():
    assert EXTENSION_TO_MODALITY[".jpg"] == "image"
    assert EXTENSION_TO_MODALITY[".mp4"] == "video"
    assert EXTENSION_TO_MODALITY[".wav"] == "audio"
    assert EXTENSION_TO_MODALITY[".pdf"] == "pdf"
    assert EXTENSION_TO_MODALITY[".py"] == "text"
    assert EXTENSION_TO_MODALITY[".md"] == "text"


def test_invalid_truncate_dim():
    with pytest.raises(Exception):
        Config(model={"truncate_dim": 999})


def test_valid_truncate_dims():
    for dim in VALID_TRUNCATE_DIMS:
        cfg = Config(model={"truncate_dim": dim})
        assert cfg.model.truncate_dim == dim


def test_nonloopback_without_token_fails():
    with pytest.raises(Exception, match="server.token is required"):
        Config(server={"host": "0.0.0.0", "token": ""})


def test_nonloopback_with_token_ok():
    cfg = Config(server={"host": "0.0.0.0", "token": "secret123"})
    assert cfg.server.token == "secret123"


def test_custom_config_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".toml", delete=False) as f:
        f.write('[model]\ntruncate_dim = 512\n')
        f.flush()
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        cfg = load_config(f.name)
        assert cfg.model.truncate_dim == 512
    os.unlink(f.name)


def test_env_override():
    os.environ["LOCALENS_DEVICE"] = "cpu"
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    try:
        cfg = load_config()
        assert cfg.model.device == "cpu"
    finally:
        os.environ.pop("LOCALENS_DEVICE", None)


Localens benchmark copy
copy_index: 184
source_path: /home/kaustubh/localens/tests/test_config.py
