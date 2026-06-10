"""MCP server exposing localens search to agents (Claude Desktop, Hermes, OpenClaw)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from localens.config import Config, load_config
from localens.embedding import EmbeddingService
from localens.indexer import IndexingEngine
from localens.search import SearchService
from localens.store import create_store

logger = logging.getLogger(__name__)


def _create_services(config_path: str | None = None):
    config = load_config(config_path)
    embedding = EmbeddingService(config)
    embedding.load()
    store = create_store(config)
    indexer = IndexingEngine(config, embedding, store)
    search = SearchService(config, embedding, store)
    return config, embedding, store, indexer, search


def run_mcp_stdio(config_path: str | None = None) -> None:
    """Run MCP server over stdio transport."""
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import Tool, TextContent
    import asyncio

    config, embedding, store, indexer, search_svc = _create_services(config_path)

    server = Server("localens")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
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
                        "top_k": {"type": "integer", "description": "Max results (default: 10)", "default": 10},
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
                        "top_k": {"type": "integer", "default": 10},
                    },
                    "required": ["path"],
                },
            ),
            Tool(
                name="get_index_stats",
                description="Get index statistics: document counts by modality, index size, health.",
                inputSchema={"type": "object", "properties": {}},
            ),
        ]

        if config.mcp.allow_index:
            tools.append(Tool(
                name="reindex",
                description="Trigger re-indexing of configured directories or specific paths.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "paths": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Specific paths to index (default: configured directories)",
                        },
                    },
                },
            ))

        return tools

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
        try:
            if name == "search_files":
                result = search_svc.search(
                    query=arguments["query"],
                    modalities=arguments.get("modalities"),
                    top_k=arguments.get("top_k", 10),
                    dir=arguments.get("dir"),
                )
                hits = []
                for h in result.hits:
                    hit_data = {
                        "path": h.path,
                        "modality": h.modality,
                        "score": round(h.score, 4),
                        "preview": h.preview[:200] if h.preview else "",
                    }
                    if h.page_number is not None:
                        hit_data["page"] = h.page_number
                    if h.chunk_index is not None:
                        hit_data["chunk"] = h.chunk_index
                    hits.append(hit_data)
                return [TextContent(type="text", text=json.dumps(hits, indent=2))]

            elif name == "search_by_file":
                result = search_svc.search(
                    query_file=arguments["path"],
                    modalities=arguments.get("modalities"),
                    top_k=arguments.get("top_k", 10),
                )
                hits = [
                    {"path": h.path, "modality": h.modality, "score": round(h.score, 4), "preview": h.preview[:200]}
                    for h in result.hits
                ]
                return [TextContent(type="text", text=json.dumps(hits, indent=2))]

            elif name == "get_index_stats":
                s = store.stats()
                meta = store.get_metadata()
                data = {
                    "total_docs": s["total_docs"],
                    "by_modality": s["by_modality"],
                    "index_size_mb": round(s["index_size_bytes"] / (1024 * 1024), 1),
                    "model_id": config.model.id,
                    "dim": config.model.truncate_dim,
                    "failures": store.failure_count(),
                }
                return [TextContent(type="text", text=json.dumps(data, indent=2))]

            elif name == "reindex" and config.mcp.allow_index:
                paths = arguments.get("paths")
                job = indexer.start_index(paths=paths)

                import threading
                def run():
                    indexer.run_index(job.job_id, paths=paths)
                threading.Thread(target=run, daemon=True).start()

                return [TextContent(type="text", text=json.dumps({"job_id": job.job_id, "state": "started"}))]

            else:
                return [TextContent(type="text", text=json.dumps({"error": f"Unknown tool: {name}"}))]

        except Exception as e:
            return [TextContent(type="text", text=json.dumps({"error": str(e)}))]

    async def main():
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    asyncio.run(main())


Localens benchmark copy
copy_index: 171
source_path: /home/kaustubh/localens/localens/mcp_server.py
