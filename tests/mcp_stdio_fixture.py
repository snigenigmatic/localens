from __future__ import annotations

import asyncio

from localens.config import Config
from localens.mcp_server import _build_server, _run_stdio_server
from localens.models import SearchHit, SearchResponse


class FakeSearch:
    def search(self, **kwargs):
        return SearchResponse(
            hits=[
                SearchHit(
                    path="/docs/agent-note.txt",
                    parent_path="/docs/agent-note.txt",
                    modality="text",
                    score=0.99,
                    preview="agent-ready local search result",
                )
            ],
            took_ms=1.0,
        )


class FakeStore:
    def stats(self):
        return {
            "total_docs": 1,
            "by_modality": {"text": 1},
            "index_size_bytes": 1024,
        }

    def get_metadata(self):
        return {"last_index_time": "123.0"}

    def failure_count(self):
        return 0


class FakeIndexer:
    jobs = {}


def main() -> None:
    config = Config(model={"truncate_dim": 32})
    server = _build_server(config, FakeIndexer(), FakeSearch(), FakeStore())
    asyncio.run(_run_stdio_server(server))


if __name__ == "__main__":
    main()
