# Architecture Notes

Localens is an all-Python local search service. One process hosts the FastAPI
HTTP API, model runtime, indexer, vector store adapter, and web UI. The MCP
server is a separate stdio process that builds the same services and talks to
the same configured vector store.

## Main Components

- `localens/config.py` loads defaults, user config, and environment overrides.
- `localens/server.py` exposes health, stats, indexing, search, file, and
  thumbnail endpoints.
- `localens/cli.py` wraps the HTTP API for operators and scripts.
- `localens/mcp_server.py` exposes a compact agent tool surface over stdio.
- `localens/indexer.py` owns scan, filtering, preprocessing, embedding, and
  vector-store writes.
- `localens/preprocessor.py` turns files into prepared text or media items.
- `localens/embedding.py` owns the local embedding model.
- `localens/store.py` abstracts LanceDB and failure metadata.
- `localens/walker.py` walks configured directories and yields eligible files.

## Indexing Pipeline

The indexing path is intentionally staged:

```text
operator/API/MCP request
        |
        v
validate min/max bounds
        |
        v
walk directories and count scanned files
        |
        v
select eligible files, capped by max_files
        |
        v
filter unchanged files or delete old records for full index
        |
        v
preprocess files
        |
        v
embed prepared items
        |
        v
upsert records into the vector store
```

The API exposes `/index/scan` so operators and agents can inspect the file count
and modality mix without loading the expensive embedding path. The same
`min_files` and `max_files` guardrails are accepted by scan, index, benchmark,
CLI, and MCP surfaces.

Bounded scans stop walking after `max_files + 1` eligible files. This lets
operators prove a cap before a large run without traversing an entire home
directory or filesystem. The scan response includes `truncated=true` when more
eligible files were seen than the selected cap.

Only one indexing job can be active at a time. `start_index` reserves the active
slot while the job is still queued, the HTTP API returns `409` for overlapping
index requests, and MCP returns a compact error instead of starting another
heavy job.

## Bounded Parallelism

Parallelism is limited to preprocessing. Embedding and vector-store writes stay
in the main indexing flow so model calls and upserts remain batchable,
observable, and easier to cancel.

Relevant config:

```toml
[index]
preprocess_workers = 1
queue_size = 32
embed_batch_size = 32
upsert_batch_size = 128
```

- `preprocess_workers = 1` uses the serial path.
- `preprocess_workers > 1` starts a `ThreadPoolExecutor` named
  `localens-preprocess`.
- `queue_size` caps the number of submitted-but-not-yet-embedded files. The
  effective in-flight bound is at least the worker count.
- `embed_batch_size` controls how many prepared text items are sent to the model
  per batch.
- `upsert_batch_size` controls vector-store write batch size.

The threaded path overlaps file parsing and media/text preprocessing with model
work, but it does not allow preprocessing to run away and fill memory. Prepared
items are flushed to embedding when the ready queue reaches `embed_batch_size`
or when no more files remain.

PDF rendering is serialized with a process-local lock even when threaded
preprocessing is enabled. This keeps `pypdfium2`/`libpdfium` from running
concurrently after a 500-file threaded benchmark exposed a native PDFium
segfault under WSL.

## Failure Handling

Per-file failures are recorded through `store.log_failure(path, error)`, counted
on the job, and do not stop the whole index. A batch-level failure falls back to
individual file indexing so one bad file does not poison every file in the
batch.

The stats and MCP health paths expose failure count so agents can tell the
difference between an empty index and a degraded one.

## Progress And Cancellation

`IndexJob` tracks:

- `state`: `queued`, `running`, `done`, `error`, or `cancelled`.
- `phase`: `queued`, `walking`, `filtering`, `indexing`, `done`, `error`, or
  `cancelled`.
- `scanned`, `selected`, `processed`, `failed`, `cancel_requested`, and
  `message`.

Cancellation is cooperative. The walker checks a stop callback, the filtering
loop checks between files, the threaded preprocessor cancels pending futures
when possible, and embedding/upsert checks happen at batch boundaries. A single
model call may still need to finish before cancellation becomes visible.

## Agent/MCP Boundary

The MCP server defaults to read-oriented tools only:

- `search_files`
- `search_by_file`
- `get_index_stats`
- `list_benchmark_reports`

Indexing tools are exposed only when `mcp.allow_index = true`. Even then, agents
are expected to scan first, cap `max_files`, and poll/cancel jobs instead of
starting unbounded filesystem work.

MCP outputs are intentionally compact: result count is capped, previews are
trimmed, benchmark reports omit raw path lists and log tails, and health is
returned as small structured JSON.

## Current Constraints

- The model is process-local and loaded at startup for both `serve` and `mcp`.
- CPU fallback works, but large indexing runs are much slower on CPU.
- The bounded threaded path improves preprocessing overlap; it does not make the
  embedding model itself multi-GPU or fully parallel.
- Full-filesystem indexing must remain a staged operator workflow until scan and
  benchmark evidence prove the machine can handle the selected corpus.
