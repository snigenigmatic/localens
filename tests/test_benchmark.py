from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _load_benchmark_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("localens_benchmark_script", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_markdown_report_includes_error_section():
    benchmark = _load_benchmark_module()

    report = benchmark.markdown_report({
        "timestamp": "2026-06-10T00:00:00+00:00",
        "base_url": "http://127.0.0.1:8077",
        "environment": {
            "host": "test-host",
            "platform": "linux",
            "python": "3.13",
        },
        "health": None,
        "stats": None,
        "scan": None,
        "index": None,
        "warmup": None,
        "load": [],
        "resources": None,
        "error": {
            "type": "ReadError",
            "message": "server disconnected",
        },
    })

    assert "## Error" in report
    assert "ReadError" in report
    assert "server disconnected" in report


def test_markdown_report_includes_scan_truncation():
    benchmark = _load_benchmark_module()

    report = benchmark.markdown_report({
        "timestamp": "2026-06-10T00:00:00+00:00",
        "base_url": "http://127.0.0.1:8077",
        "environment": {
            "host": "test-host",
            "platform": "linux",
            "python": "3.13",
        },
        "health": None,
        "stats": None,
        "scan": {
            "input_paths": ["/tmp"],
            "eligible_files": 6,
            "eligible_size_bytes": 6,
            "eligible_by_modality": {"text": 6},
            "min_index_files": 5,
            "max_index_files": 5,
            "truncated": True,
            "selected_files": 5,
            "selected_size_bytes": 5,
            "selected_by_modality": {"text": 5},
        },
        "index": None,
        "warmup": None,
        "load": [],
        "resources": None,
    })

    assert "Truncated: `True`" in report


@pytest.mark.asyncio
async def test_run_index_posts_guardrails(monkeypatch):
    benchmark = _load_benchmark_module()
    seen = {}

    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def json(self):
            return self.payload

        def raise_for_status(self):
            return None

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def post(self, url, json):
            seen["url"] = url
            seen["json"] = json
            return FakeResponse({"job_id": "job-1"})

        async def get(self, url):
            return FakeResponse({
                "job_id": "job-1",
                "state": "done",
                "processed": 2,
                "total": 2,
                "failed": 0,
            })

    monkeypatch.setattr(benchmark.httpx, "AsyncClient", FakeAsyncClient)

    result = await benchmark.run_index(
        "http://127.0.0.1:8077",
        "secret",
        ["/tmp/a.txt", "/tmp/b.txt"],
        full=True,
        min_files=2,
        max_files=2,
        confirm_large=True,
        index_timeout=0,
        poll_interval=0,
    )

    assert seen == {
        "url": "http://127.0.0.1:8077/index",
        "json": {
            "paths": ["/tmp/a.txt", "/tmp/b.txt"],
            "full": True,
            "min_files": 2,
            "max_files": 2,
            "confirm_large": True,
        },
    }
    assert result["min_index_files"] == 2
    assert result["max_index_files"] == 2
    assert result["confirm_large"] is True


@pytest.mark.asyncio
async def test_run_index_treats_cancelled_as_terminal(monkeypatch):
    benchmark = _load_benchmark_module()
    get_calls = 0

    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def json(self):
            return self.payload

        def raise_for_status(self):
            return None

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def post(self, url, json=None):
            return FakeResponse({"job_id": "job-1"})

        async def get(self, url):
            nonlocal get_calls
            get_calls += 1
            return FakeResponse({
                "job_id": "job-1",
                "state": "cancelled",
                "processed": 1,
                "total": 2,
                "failed": 0,
            })

    monkeypatch.setattr(benchmark.httpx, "AsyncClient", FakeAsyncClient)

    result = await benchmark.run_index(
        "http://127.0.0.1:8077",
        "",
        ["/tmp/a.txt"],
        full=False,
        min_files=0,
        max_files=1,
        confirm_large=False,
        index_timeout=0,
        poll_interval=0,
    )

    assert get_calls == 1
    assert result["job"]["state"] == "cancelled"
