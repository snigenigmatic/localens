"""Tests for REST API path-traversal and basic validation."""

import os
import pytest
from fastapi.testclient import TestClient

from localens.config import load_config
from localens.indexer import IndexJobAlreadyRunning
from localens.server import _is_safe_path, app, state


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


def test_start_index_returns_409_when_indexer_busy():
    class BusyIndexer:
        def start_index(self, **kwargs):
            raise IndexJobAlreadyRunning("job-busy")

    state.indexer = BusyIndexer()
    client = TestClient(app)

    response = client.post("/index", json={})

    assert response.status_code == 409
    assert response.json()["detail"] == "Index job already running: job-busy"
