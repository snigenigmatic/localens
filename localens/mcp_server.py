"""MCP server exposing localens search to agents (Claude Desktop, Hermes, OpenClaw)."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from localens.config import Config, load_config
from localens.embedding import EmbeddingService
from localens.indexer import IndexingEngine, IndexJobAlreadyRunning
from localens.search import SearchService
from localens.store import create_store

logger = logging.getLogger(__name__)

_MAX_AGENT_RESULTS = 50
_MAX_BENCHMARK_REPORTS = 20
_PREVIEW_CHARS = 200


def _create_services(config_path: str | None = None):
    config = load_config(config_path)
    embedding = EmbeddingService(config)
    embedding.load()
    store = create_store(config)
    indexer = IndexingEngine(config, embedding, store)
    search = SearchService(config, embedding, store)
    return config, embedding, store, indexer, search


def _tool_response(data: Any) -> list["TextContent"]:
    from mcp.types import TextContent

    return [TextContent(type="text", text=json.dumps(data, indent=2))]


def _error_response(message: str) -> list["TextContent"]:
    return _tool_response({"error": message})


def _bounded_top_k(value: Any, default: int = 10) -> int:
    try:
        top_k = int(value if value is not None else default)
    except (TypeError, ValueError):
        top_k = default
    return min(max(top_k, 1), _MAX_AGENT_RESULTS)


def _bounded_limit(value: Any, default: int = 5, maximum: int = _MAX_BENCHMARK_REPORTS) -> int:
    try:
        limit = int(value if value is not None else default)
    except (TypeError, ValueError):
        limit = default
    return min(max(limit, 1), maximum)


def _round_number(value: Any, ndigits: int = 2) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), ndigits)
    except (TypeError, ValueError):
        return None


def _metric_value(metrics: dict[str, Any] | None, key: str) -> float | None:
    if not isinstance(metrics, dict):
        return None
    return _round_number(metrics.get(key))


def _job_payload(job) -> dict[str, Any]:
    return {
        "job_id": job.job_id,
        "state": job.state,
        "phase": job.phase,
        "processed": job.processed,
        "total": job.total,
        "scanned": job.scanned,
        "selected": job.selected,
        "failed": job.failed,
        "cancel_requested": job.cancel_requested,
        "message": job.message,
    }


def _scan_payload(scan) -> dict[str, Any]:
    return {
        "input_paths": scan.input_paths,
        "eligible_files": scan.eligible_files,
        "selected_files": scan.selected_files,
        "eligible_size_bytes": scan.eligible_size_bytes,
        "selected_size_bytes": scan.selected_size_bytes,
        "eligible_by_modality": scan.eligible_by_modality,
        "selected_by_modality": scan.selected_by_modality,
        "min_files": scan.min_files,
        "max_files": scan.max_files,
        "truncated": scan.truncated,
        "path_preview": scan.path_preview[:10],
    }


def _benchmark_label(path: Path) -> str:
    stem = path.stem
    prefix = "benchmark-"
    if not stem.startswith(prefix):
        return stem
    rest = stem[len(prefix):]
    parts = rest.split("-", 1)
    if len(parts) == 1:
        return ""
    return parts[1]


def _summarize_load(load: Any) -> list[dict[str, Any]]:
    if not isinstance(load, list):
        return []

    summaries = []
    for entry in load:
        if not isinstance(entry, dict):
            continue
        summary = entry.get("summary") or {}
        latency = summary.get("latency_ms") or {}
        server = summary.get("server_took_ms") or {}
        client_p95 = _metric_value(latency, "p95")
        server_p95 = _metric_value(server, "p95")
        summaries.append({
            "concurrency": entry.get("concurrency"),
            "requests": summary.get("requests"),
            "ok": summary.get("ok"),
            "error_rate": _round_number(summary.get("error_rate"), 4),
            "rps": _round_number(summary.get("throughput_rps")),
            "client_p95_ms": client_p95,
            "server_p95_ms": server_p95,
            "queue_gap_p95_ms": (
                _round_number(client_p95 - server_p95)
                if client_p95 is not None and server_p95 is not None
                else None
            ),
        })
    return summaries


def _summarize_benchmark_report(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning("Skipping unreadable benchmark report: %s", path)
        return None

    index = data.get("index") if isinstance(data.get("index"), dict) else {}
    index_job = index.get("job") if isinstance(index.get("job"), dict) else {}
    scan = data.get("scan") if isinstance(data.get("scan"), dict) else {}
    resources = data.get("resources") if isinstance(data.get("resources"), dict) else {}
    cpu = resources.get("cpu_percent") if isinstance(resources.get("cpu_percent"), dict) else {}
    rss = resources.get("rss_mb") if isinstance(resources.get("rss_mb"), dict) else {}
    gpu_mem = resources.get("gpu_used_mb") if isinstance(resources.get("gpu_used_mb"), dict) else {}
    gpu_util = resources.get("gpu_util_percent") if isinstance(resources.get("gpu_util_percent"), dict) else {}
    health = data.get("health") if isinstance(data.get("health"), dict) else {}
    stats = data.get("stats") if isinstance(data.get("stats"), dict) else {}
    environment = data.get("environment") if isinstance(data.get("environment"), dict) else {}

    report = {
        "file": path.name,
        "label": _benchmark_label(path),
        "timestamp": data.get("timestamp"),
        "config": data.get("config"),
        "environment": {
            "host": environment.get("host"),
            "platform": environment.get("platform"),
            "python": environment.get("python"),
        },
        "health": {
            "status": health.get("status"),
            "model_id": health.get("model_id") or stats.get("model_id"),
            "dim": health.get("dim") or stats.get("dim"),
            "doc_count": health.get("doc_count") or stats.get("total_docs"),
            "failure_count": stats.get("failure_count"),
        },
        "index": {
            "state": index_job.get("state"),
            "processed": index_job.get("processed"),
            "total": index_job.get("total"),
            "failed": index_job.get("failed"),
            "full": index.get("full"),
            "wall_seconds": _round_number(index.get("wall_seconds")),
            "throughput_files_s": _round_number(index.get("processed_per_second")),
        } if index else None,
        "scan": {
            "eligible_files": scan.get("eligible_files"),
            "selected_files": scan.get("selected_files"),
            "min_index_files": scan.get("min_index_files"),
            "max_index_files": scan.get("max_index_files"),
            "selected_by_modality": scan.get("selected_by_modality"),
        } if scan else None,
        "search_load": _summarize_load(data.get("load")),
        "resources": {
            "samples": resources.get("sample_count"),
            "cpu_mean_percent": _metric_value(cpu, "mean"),
            "cpu_max_percent": _metric_value(cpu, "max"),
            "rss_mean_mb": _metric_value(rss, "mean"),
            "rss_max_mb": _metric_value(rss, "max"),
            "gpu_mem_mean_mb": _metric_value(gpu_mem, "mean"),
            "gpu_mem_max_mb": _metric_value(gpu_mem, "max"),
            "gpu_util_mean_percent": _metric_value(gpu_util, "mean"),
            "gpu_util_max_percent": _metric_value(gpu_util, "max"),
        },
    }
    return report


def _list_benchmark_reports(config: Config, limit: int) -> dict[str, Any]:
    benchmark_dir = Path(config.mcp.benchmark_dir).expanduser()
    if not benchmark_dir.is_absolute():
        benchmark_dir = Path.cwd() / benchmark_dir
    benchmark_dir = benchmark_dir.resolve()

    if not benchmark_dir.exists() or not benchmark_dir.is_dir():
        return {
            "benchmark_dir": str(benchmark_dir),
            "reports": [],
            "message": "Benchmark directory does not exist.",
        }

    reports = []
    for path in sorted(benchmark_dir.glob("benchmark-*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        summary = _summarize_benchmark_report(path)
        if summary is None:
            continue
        reports.append(summary)
        if len(reports) >= limit:
            break

    return {
        "benchmark_dir": str(benchmark_dir),
        "reports": reports,
    }


def _build_tools(config: Config) -> list["Tool"]:
    from mcp.types import Tool

    tools = [
        Tool(
            name="search_files",
            description=(
                "Search local indexed files by text query. Returns matching files "
                "across all modalities (text, image, audio, video, PDF). "
                "Each hit includes path, modality, relevance score, and a short preview."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Text search query"},
                    "modalities": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["text", "image", "audio", "video", "pdf"]},
                        "description": "Filter results to these modalities (default: all)",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": f"Max results (default: 10, max: {_MAX_AGENT_RESULTS})",
                        "default": 10,
                        "minimum": 1,
                        "maximum": _MAX_AGENT_RESULTS,
                    },
                    "dir": {"type": "string", "description": "Restrict to this directory prefix"},
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="search_by_file",
            description="Search by a file already on disk (image, audio, video). Finds similar content.",
            inputSchema={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute path to the query file"},
                    "modalities": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Filter results to these modalities",
                    },
                    "top_k": {
                        "type": "integer",
                        "default": 10,
                        "minimum": 1,
                        "maximum": _MAX_AGENT_RESULTS,
                    },
                },
                "required": ["path"],
            },
        ),
        Tool(
            name="get_index_stats",
            description="Get compact index statistics and health for agent planning.",
            inputSchema={"type": "object", "properties": {}},
        ),
        Tool(
            name="list_benchmark_reports",
            description=(
                "List compact summaries of recent Localens benchmark reports. "
                "Returns performance evidence without raw path lists or logs."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "default": 5,
                        "minimum": 1,
                        "maximum": _MAX_BENCHMARK_REPORTS,
                    },
                },
            },
        ),
    ]

    if config.mcp.allow_index:
        tools.extend([
            Tool(
                name="scan_index",
                description=(
                    "Scan paths and report eligible files without indexing. Use before "
                    "agent-triggered indexing to verify bounded work size."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "paths": {"type": "array", "items": {"type": "string"}},
                        "min_files": {"type": "integer", "default": 0, "minimum": 0},
                        "max_files": {"type": "integer", "default": 0, "minimum": 0},
                    },
                },
            ),
            Tool(
                name="reindex",
                description=(
                    "Trigger bounded re-indexing. Requires mcp.allow_index=true and "
                    "supports the same min/max/confirm guardrails as the REST API."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "paths": {"type": "array", "items": {"type": "string"}},
                        "full": {"type": "boolean", "default": False},
                        "min_files": {"type": "integer", "default": 0, "minimum": 0},
                        "max_files": {"type": "integer", "default": 0, "minimum": 0},
                        "confirm_large": {"type": "boolean", "default": False},
                    },
                },
            ),
            Tool(
                name="get_index_job",
                description="Get status for an indexing job started by Localens.",
                inputSchema={
                    "type": "object",
                    "properties": {"job_id": {"type": "string"}},
                    "required": ["job_id"],
                },
            ),
            Tool(
                name="cancel_index",
                description="Request cancellation of a running indexing job.",
                inputSchema={
                    "type": "object",
                    "properties": {"job_id": {"type": "string"}},
                    "required": ["job_id"],
                },
            ),
        ])

    return tools


async def _call_tool(
    name: str,
    arguments: dict[str, Any],
    config: Config,
    indexer: IndexingEngine,
    search_svc: SearchService,
    store,
) -> list["TextContent"]:
    if name == "search_files":
        result = search_svc.search(
            query=arguments["query"],
            modalities=arguments.get("modalities"),
            top_k=_bounded_top_k(arguments.get("top_k")),
            dir=arguments.get("dir"),
        )
        hits = []
        for h in result.hits:
            hit_data = {
                "path": h.path,
                "modality": h.modality,
                "score": round(h.score, 4),
                "preview": h.preview[:_PREVIEW_CHARS] if h.preview else "",
            }
            if h.page_number is not None:
                hit_data["page"] = h.page_number
            if h.chunk_index is not None:
                hit_data["chunk"] = h.chunk_index
            hits.append(hit_data)
        return _tool_response(hits)

    if name == "search_by_file":
        result = search_svc.search(
            query_file=arguments["path"],
            modalities=arguments.get("modalities"),
            top_k=_bounded_top_k(arguments.get("top_k")),
        )
        hits = [
            {
                "path": h.path,
                "modality": h.modality,
                "score": round(h.score, 4),
                "preview": h.preview[:_PREVIEW_CHARS] if h.preview else "",
            }
            for h in result.hits
        ]
        return _tool_response(hits)

    if name == "get_index_stats":
        s = store.stats()
        meta = store.get_metadata()
        data = {
            "total_docs": s["total_docs"],
            "by_modality": s["by_modality"],
            "index_size_mb": round(s["index_size_bytes"] / (1024 * 1024), 1),
            "model_id": config.model.id,
            "dim": config.model.truncate_dim,
            "failure_count": store.failure_count(),
            "last_index_time": float(meta["last_index_time"]) if "last_index_time" in meta else None,
        }
        return _tool_response(data)

    if name == "list_benchmark_reports":
        return _tool_response(_list_benchmark_reports(
            config,
            _bounded_limit(arguments.get("limit")),
        ))

    if name in {"scan_index", "reindex", "get_index_job", "cancel_index"} and not config.mcp.allow_index:
        return _error_response("Indexing tools are disabled. Set mcp.allow_index=true to enable them.")

    if name == "scan_index":
        scan = indexer.scan_index(
            paths=arguments.get("paths"),
            min_files=arguments.get("min_files", 0),
            max_files=arguments.get("max_files", 0),
        )
        return _tool_response(_scan_payload(scan))

    if name == "reindex":
        paths = arguments.get("paths")
        full = bool(arguments.get("full", False))
        min_files = int(arguments.get("min_files", 0))
        max_files = int(arguments.get("max_files", 0))
        confirm_large = bool(arguments.get("confirm_large", False))
        try:
            job = indexer.start_index(
                paths=paths,
                full=full,
                min_files=min_files,
                max_files=max_files,
                confirm_large=confirm_large,
            )
        except IndexJobAlreadyRunning as e:
            return _error_response(str(e))

        def run() -> None:
            indexer.run_index(
                job.job_id,
                paths=paths,
                full=full,
                min_files=min_files,
                max_files=max_files,
                confirm_large=confirm_large,
            )

        threading.Thread(target=run, daemon=True).start()
        return _tool_response(_job_payload(job))

    if name == "get_index_job":
        job = indexer.jobs.get(arguments["job_id"])
        if job is None:
            return _error_response("Job not found")
        return _tool_response(_job_payload(job))

    if name == "cancel_index":
        job = indexer.jobs.get(arguments["job_id"])
        if job is None:
            return _error_response("Job not found")
        indexer.cancel_job(arguments["job_id"])
        return _tool_response(_job_payload(job))

    return _error_response(f"Unknown tool: {name}")


def _build_server(config: Config, indexer: IndexingEngine, search_svc: SearchService, store):
    from mcp.server import Server

    server = Server("localens")

    @server.list_tools()
    async def list_tools():
        return _build_tools(config)

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]):
        try:
            return await _call_tool(name, arguments, config, indexer, search_svc, store)
        except Exception as e:
            return _error_response(str(e))

    return server


async def _run_stdio_server(server) -> None:
    from mcp.server.stdio import stdio_server

    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def run_mcp_stdio(config_path: str | None = None) -> None:
    """Run MCP server over stdio transport."""
    import asyncio

    config, _embedding, store, indexer, search_svc = _create_services(config_path)
    server = _build_server(config, indexer, search_svc, store)

    asyncio.run(_run_stdio_server(server))
