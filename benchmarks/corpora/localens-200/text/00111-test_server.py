"""Tests for REST API path-traversal and basic validation."""

import os
import pytest

from localens.server import _is_safe_path, state
from localens.config import load_config


@pytest.fixture(autouse=True)
def _setup_state():
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    state.config = load_config()
    state.config.index.directories = ["/home/user/docs", "/home/user/media"]
    yield


def test_safe_path_inside_indexed():
    assert _is_safe_path("/home/user/docs/file.txt") is True
    assert _is_safe_path("/home/user/media/photo.jpg") is True


def test_safe_path_rejects_outside():
    assert _is_safe_path("/etc/passwd") is False
    assert _is_safe_path("/home/user/secrets/key.pem") is False


def test_safe_path_rejects_traversal():
    assert _is_safe_path("/home/user/docs/../secrets/key.pem") is False
    assert _is_safe_path("/home/user/docs/../../etc/passwd") is False


Localens benchmark copy
copy_index: 111
source_path: /home/kaustubh/localens/tests/test_server.py
