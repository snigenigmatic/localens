from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from localens.config import Config
from localens.indexer import IndexJobAlreadyRunning
from localens.mcp_server import _build_tools, _call_tool, _list_benchmark_reports
from localens.models import IndexJob, IndexScanResponse, SearchHit, SearchResponse


def _json(content):
    return json.loads(content[0].text)


class FakeSearch:
    def __init__(self):
        self.calls = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        preview = "x" * 250
        return SearchResponse(
            hits=[
                SearchHit(
                    path="/docs/a.txt",
                    parent_path="/docs/a.txt",
                    modality="text",
                    score=0.98765,
                    preview=preview,
                    chunk_index=1,
                )
            ],
            took_ms=12.3,
        )


class FakeStore:
    def stats(self):
        return {
            "total_docs": 3,
            "by_modality": {"text": 3},
            "index_size_bytes": 2 * 1024 * 1024,
        }

    def get_metadata(self):
        return {"last_index_time": "1234.5"}

    def failure_count(self):
        return 1


class FakeIndexer:
    def __init__(self):
        self.jobs = {}
        self.scan_calls = []
        self.start_calls = []
        self.run_calls = []
        self.cancel_calls = []

    def scan_index(self, **kwargs):
        self.scan_calls.append(kwargs)
        return IndexScanResponse(
            input_paths=kwargs.get("paths") or ["/configured"],
            eligible_files=10,
            selected_files=2,
            eligible_size_bytes=100,
            selected_size_bytes=20,
            eligible_by_modality={"text": 10},
            selected_by_modality={"text": 2},
            min_files=kwargs.get("min_files", 0),
            max_files=kwargs.get("max_files", 0),
            truncated=True,
            path_preview=[f"/docs/{i}.txt" for i in range(20)],
        )

    def start_index(self, **kwargs):
        self.start_calls.append(kwargs)
        job = IndexJob(job_id="job-1", state="queued")
        self.jobs[job.job_id] = job
        return job

    def run_index(self, job_id, **kwargs):
        self.run_calls.append((job_id, kwargs))
        job = self.jobs[job_id]
        job.state = "done"
        job.phase = "done"
        job.message = "done"

    def cancel_job(self, job_id):
        self.cancel_calls.append(job_id)
        job = self.jobs[job_id]
        job.cancel_requested = True
        return True


class BusyIndexer(FakeIndexer):
    def start_index(self, **kwargs):
        self.start_calls.append(kwargs)
        raise IndexJobAlreadyRunning("job-busy")


def test_mcp_tools_hide_indexing_when_disabled():
    config = Config(mcp={"allow_index": False})

    names = {tool.name for tool in _build_tools(config)}

    assert {"search_files", "search_by_file", "get_index_stats", "list_benchmark_reports"} <= names
    assert "scan_index" not in names
    assert "reindex" not in names
    assert "cancel_index" not in names


def test_mcp_tools_include_bounded_indexing_when_enabled():
    config = Config(mcp={"allow_index": True})

    names = {tool.name for tool in _build_tools(config)}

    assert {
        "list_benchmark_reports",
        "scan_index",
        "reindex",
        "get_index_job",
        "cancel_index",
    } <= names


@pytest.mark.asyncio
async def test_mcp_rejects_indexing_tools_when_disabled():
    config = Config(mcp={"allow_index": False})
    indexer = FakeIndexer()

    response = await _call_tool("reindex", {}, config, indexer, FakeSearch(), FakeStore())

    assert _json(response) == {
        "error": "Indexing tools are disabled. Set mcp.allow_index=true to enable them."
    }
    assert indexer.start_calls == []


@pytest.mark.asyncio
async def test_mcp_search_output_is_capped_and_trimmed():
    search = FakeSearch()
    config = Config()

    response = await _call_tool(
        "search_files",
        {"query": "hello", "top_k": 999},
        config,
        FakeIndexer(),
        search,
        FakeStore(),
    )

    assert search.calls[0]["top_k"] == 50
    payload = _json(response)
    assert payload[0]["score"] == 0.9877
    assert payload[0]["chunk"] == 1
    assert len(payload[0]["preview"]) == 200


@pytest.mark.asyncio
async def test_mcp_stats_include_agent_health_fields():
    config = Config(model={"truncate_dim": 32})

    response = await _call_tool("get_index_stats", {}, config, FakeIndexer(), FakeSearch(), FakeStore())

    assert _json(response) == {
        "total_docs": 3,
        "by_modality": {"text": 3},
        "index_size_mb": 2.0,
        "model_id": "jinaai/jina-embeddings-v5-omni-small",
        "dim": 32,
        "failure_count": 1,
        "last_index_time": 1234.5,
    }


def test_mcp_benchmark_discovery_handles_missing_directory(tmp_path):
    config = Config(mcp={"benchmark_dir": str(tmp_path / "missing")})

    payload = _list_benchmark_reports(config, limit=5)

    assert payload["reports"] == []
    assert payload["message"] == "Benchmark directory does not exist."


@pytest.mark.asyncio
async def test_mcp_benchmark_discovery_returns_compact_summaries(tmp_path):
    report_path = tmp_path / "benchmark-20260610T160841Z-corpus-200.json"
    report_path.write_text(
        json.dumps({
            "timestamp": "2026-06-10T16:08:41+00:00",
            "config": "benchmarks/corpus-200.localens.toml",
            "environment": {
                "host": "host-a",
                "platform": "linux",
                "python": "3.13.7",
            },
            "health": {
                "status": "ok",
                "model_id": "model-a",
                "dim": 1024,
                "doc_count": 423,
            },
            "stats": {"failure_count": 0},
            "index": {
                "job": {
                    "state": "done",
                    "processed": 200,
                    "total": 200,
                    "failed": 0,
                },
                "full": True,
                "wall_seconds": 72.5834,
                "processed_per_second": 2.7554,
                "paths": ["/large/path/list/that/should/not/leak.txt"],
            },
            "scan": {
                "eligible_files": 200,
                "selected_files": 200,
                "min_index_files": 200,
                "max_index_files": 200,
                "selected_by_modality": {"text": 153},
                "selected_paths_preview": ["/large/path/list/that/should/not/leak.txt"],
            },
            "load": [
                {
                    "concurrency": 4,
                    "summary": {
                        "requests": 60,
                        "ok": 60,
                        "error_rate": 0.0,
                        "throughput_rps": 6.991,
                        "latency_ms": {"p95": 711.94},
                        "server_took_ms": {"p95": 150.72},
                    },
                }
            ],
            "resources": {
                "sample_count": 93,
                "cpu_percent": {"mean": 106.148, "max": 140.74},
                "rss_mb": {"mean": 3844.11, "max": 3935.72},
                "gpu_used_mb": {"mean": None, "max": None},
                "gpu_util_percent": {"mean": 54.96, "max": 100.0},
            },
            "server_log_tail": ["not for agents"],
        }),
        encoding="utf-8",
    )
    config = Config(mcp={"benchmark_dir": str(tmp_path)})

    response = await _call_tool(
        "list_benchmark_reports",
        {"limit": 99},
        config,
        FakeIndexer(),
        FakeSearch(),
        FakeStore(),
    )

    payload = _json(response)
    assert len(payload["reports"]) == 1
    report = payload["reports"][0]
    assert report["file"] == report_path.name
    assert report["label"] == "corpus-200"
    assert report["index"]["throughput_files_s"] == 2.76
    assert report["search_load"][0]["queue_gap_p95_ms"] == 561.22
    assert report["resources"]["rss_max_mb"] == 3935.72
    assert "paths" not in report["index"]
    assert "server_log_tail" not in report
    assert "/large/path/list" not in json.dumps(payload)


@pytest.mark.asyncio
async def test_mcp_scan_passes_bounds_and_trims_preview():
    config = Config(mcp={"allow_index": True})
    indexer = FakeIndexer()

    response = await _call_tool(
        "scan_index",
        {"paths": ["/docs"], "min_files": 2, "max_files": 2},
        config,
        indexer,
        FakeSearch(),
        FakeStore(),
    )

    assert indexer.scan_calls == [{"paths": ["/docs"], "min_files": 2, "max_files": 2}]
    payload = _json(response)
    assert payload["eligible_files"] == 10
    assert payload["selected_files"] == 2
    assert payload["truncated"] is True
    assert payload["path_preview"] == [f"/docs/{i}.txt" for i in range(10)]


@pytest.mark.asyncio
async def test_mcp_reindex_uses_guardrails_and_reports_job():
    config = Config(mcp={"allow_index": True})
    indexer = FakeIndexer()

    response = await _call_tool(
        "reindex",
        {
            "paths": ["/docs"],
            "full": True,
            "min_files": 2,
            "max_files": 5,
            "confirm_large": True,
        },
        config,
        indexer,
        FakeSearch(),
        FakeStore(),
    )

    deadline = time.time() + 1
    while not indexer.run_calls and time.time() < deadline:
        time.sleep(0.01)

    assert indexer.start_calls == [
        {
            "paths": ["/docs"],
            "full": True,
            "min_files": 2,
            "max_files": 5,
            "confirm_large": True,
        }
    ]
    assert indexer.run_calls == [
        (
            "job-1",
            {
                "paths": ["/docs"],
                "full": True,
                "min_files": 2,
                "max_files": 5,
                "confirm_large": True,
            },
        )
    ]
    payload = _json(response)
    assert payload["job_id"] == "job-1"
    assert payload["state"] in {"queued", "done"}


@pytest.mark.asyncio
async def test_mcp_reindex_reports_busy_indexer():
    config = Config(mcp={"allow_index": True})
    indexer = BusyIndexer()

    response = await _call_tool("reindex", {}, config, indexer, FakeSearch(), FakeStore())

    assert _json(response) == {"error": "Index job already running: job-busy"}


@pytest.mark.asyncio
async def test_mcp_job_status_and_cancel():
    config = Config(mcp={"allow_index": True})
    indexer = FakeIndexer()
    job = indexer.start_index(paths=["/docs"])

    status = await _call_tool("get_index_job", {"job_id": job.job_id}, config, indexer, FakeSearch(), FakeStore())
    assert _json(status)["job_id"] == "job-1"

    cancelled = await _call_tool("cancel_index", {"job_id": job.job_id}, config, indexer, FakeSearch(), FakeStore())
    assert indexer.cancel_calls == ["job-1"]
    assert _json(cancelled)["cancel_requested"] is True


@pytest.mark.asyncio
async def test_mcp_stdio_smoke_lists_tools_and_calls_search_stats():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    root = Path(__file__).resolve().parents[1]
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "tests.mcp_stdio_fixture"],
        cwd=str(root),
    )

    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            tools = await session.list_tools()
            names = {tool.name for tool in tools.tools}
            assert {"search_files", "search_by_file", "get_index_stats", "list_benchmark_reports"} <= names
            assert "reindex" not in names

            search = await session.call_tool("search_files", {"query": "agent note"})
            search_payload = _json(search.content)
            assert search_payload[0]["path"] == "/docs/agent-note.txt"
            assert search_payload[0]["preview"] == "agent-ready local search result"

            stats = await session.call_tool("get_index_stats", {})
            stats_payload = _json(stats.content)
            assert stats_payload["total_docs"] == 1
            assert stats_payload["dim"] == 32
            assert stats_payload["failure_count"] == 0

            reports = await session.call_tool("list_benchmark_reports", {"limit": 1})
            reports_payload = _json(reports.content)
            assert "benchmark_dir" in reports_payload
            assert isinstance(reports_payload["reports"], list)
