# PRD: Airgapped Multimodal Local File Search (Linux / WSL)

**Codename:** suggest `omnifind` or `localsense` (rename as you like)
**Owner:** Kau
**Status:** Draft v1, ready for build
**Target builder:** autonomous coding agent
**Last updated:** 2026-06-08

---

## 1. One-line summary

A fully local, airgapped search engine that indexes text, PDF, image, audio, and video files on a Linux or WSL machine, lets you search any modality with a query of any modality (text, image, audio, or video), and exposes the index over a local HTTP API plus an MCP server so local agents (OpenClaw, Hermes, Claude Desktop, etc.) can use it as a tool.

This is a Linux/WSL port of an existing macOS tool that used `jina-v5-omni` embeddings with a Swift UI and an `mlx-swift` core. The embedding model and the any2any search behaviour carry over directly. The runtime, UI, and packaging change for Linux.

---

## 2. Background and what changes for the port

The macOS original had four properties:

1. Airgapped and fully local. Indexes text, PDF, image, audio, video.
2. any2any search: `{text, image, audio, video} <> {text, image, audio, video}`.
3. Swift-native UI, `mlx-swift-transformer` core, no Python, Apple Silicon optimized.
4. A local HTTP server that exposes the index to agents.

Properties 1, 2, and 4 carry over unchanged. Property 3 does not translate. The reference implementation of `jina-embeddings-v5-omni` is PyTorch plus custom model code loaded with `trust_remote_code`. There is no ONNX, GGUF, or Rust port of this specific architecture today, and the vision and audio towers are non-trivial to re-implement. A "no-Python" Linux build is not realistic right now without doing that export work yourself first.

So the honest stack call is: **the embedding core is Python.** See Section 6 for two architecture options, including one that keeps a native (Rust or Go) shell and isolates Python to a thin embedding worker, if you want to stay close to the original's lean-runtime ethos.

---

## 3. Goals

- Index a set of local directories across all five file groups with one command.
- Cross-modal retrieval: a text query returns matching images/audio/video/PDFs, an image query returns matching images/video frames/text captions, and so on, in any combination.
- Incremental reindex: only changed files get re-embedded.
- Local HTTP API and MCP server, both localhost-bound, for agent and programmatic use.
- Runs offline after a one-time model download. No network calls at query or index time.
- Works on a Linux box with an NVIDIA GPU, on CPU-only, and inside WSL2.

## 4. Non-goals

- No cloud sync, no remote indexing, no multi-user auth beyond a single local token.
- No fine-tuning or training of the embedding model.
- No OCR-quality document parsing pipeline. PDFs go through the model's vision pathway and optional plain text extraction, nothing heavier.
- No transcription product. Audio is embedded directly by the model, not transcribed to text (transcription is an optional enrichment, see Open Questions).
- Not a general RAG chat app. This is search and an index API. Agents do the reasoning.

## 5. Users and primary use cases

Primary user: a single developer on their own machine.

- "Find every file related to X" where X is typed text, a dropped image, a hummed/clip of audio, or a short video.
- "Find the moment in my video library that matches this text."
- An agent (OpenClaw/Hermes/Claude Desktop) calls `search_files` mid-task to ground itself in the user's local corpus.
- Find near-duplicate or visually similar assets.

---

## 6. Stack decisions

### Embedding model (fixed)

`jinaai/jina-embeddings-v5-omni-small` (base repo, holds all four task adapters).

| Property | Value |
| --- | --- |
| Parameters | ~1.74B |
| Embedding dim | 1024, Matryoshka-truncatable to 768 / 512 / 256 / 128 / 64 / 32 |
| Modalities | text, image, video, audio, PDF (one shared space) |
| Max sequence length | 32768 |
| Pooling | last-token, L2-normalized output |
| Weights | bf16 |
| Backbone | Qwen3 + frozen vision/audio towers |
| License | CC BY-NC 4.0 (non-commercial). Personal/research use is fine. Commercial use needs a license from Jina. |

Lighter fallback for low-VRAM or CPU machines: `jinaai/jina-embeddings-v5-omni-nano` (~0.95B). Same API, lower quality, smaller footprint. Make the model id a config value.

Key model behaviours the implementation must respect:

- Retrieval is **asymmetric**. Use the document-side encoder for indexed items and the query-side encoder for queries. In `sentence-transformers` these are `encode_document(...)` and `encode_query(...)`. A bare `encode(text)` does not know which side you meant.
- Modalities can be **mixed in one embedding**. Passing a tuple like `(caption_text, image_path, video_path)` produces a single fused vector in one forward pass. Use this to index a video together with its filename/transcript, or to run fused queries.
- **Matryoshka truncation** with L2 re-normalization keeps vectors unit-norm. Pick one `truncate_dim` for the whole index and never mix dims in one table.
- **Selective modality loading** saves memory: load `modality="omni" | "vision" | "audio" | "text"`. Default to `omni`; expose as config.
- Supported file types (use exactly these extension sets for the file walker):
  - images: `.jpg .jpeg .png .gif .webp .bmp .tif .tiff .avif .heic .svg`
  - video: `.mp4 .avi .mov .mkv .webm .flv .wmv`
  - audio: `.wav .mp3 .flac .ogg .m4a .opus`
  - documents: `.pdf`
  - text: `.txt .md .markdown .rst .csv .json .log .html .xml` plus source code extensions (configurable; treated as plain text)
- Video is internally reduced to 32 uniformly sampled frames. Audio is resampled to 16kHz and run through a Whisper feature extractor by the processor. PDF pages go through the vision pathway. The implementation does not need to do this sampling itself when using the `sentence-transformers` path; it passes file paths.

### Python deps (from the model card)

- Core: `transformers>=4.57` (use `>=5.1` for the small variant), `torch>=2.5`, `pillow`, `numpy`
- Audio: `librosa`, `soundfile`
- Video: `av`, `imageio`, `imageio-ffmpeg`
- PDF: `pypdfium2` (self-contained renderer), optionally `pdf2image`
- SVG: `cairosvg`
- One-call multimodal API: `sentence-transformers` (use this as the embedding entry point)
- Optional high-throughput serving: `vllm==0.20.1` (CUDA only)

System deps: `ffmpeg` (broad audio/video codec coverage for `librosa`/`av`). On WSL2, CUDA comes from the Windows NVIDIA driver, not a driver installed inside WSL. Use `uv` for the Python environment.

### Architecture Option A: all-Python (recommended for fastest build)

Single Python process (FastAPI) does ingestion, embedding, vector store, REST, and serves the web UI. A separate small process runs the MCP server and the CLI talks to the REST API. Simplest to build and debug. Pick this unless you specifically want B.

### Architecture Option B: native shell + Python embedding worker (closer to the original ethos)

A Rust or Go binary owns the file walker, the vector store calls, the REST/MCP server, and the CLI. A thin Python worker holds the model and exposes a single `embed` call over a local Unix domain socket (or gRPC). The orchestrator batches requests to the worker. More moving parts, more work, but the hot paths and the long-running server are native and only the model lives in Python. Given your background with Go and Rust services this is viable, but it is strictly more effort. Default to A; treat B as a later refactor unless you decide up front.

The rest of this PRD is written stack-neutral. Where it says "service" or "module," map it to a Python module (A) or a native component plus the embedding worker (B).

### Vector store

`LanceDB`. Embedded, on-disk, no server process, cosine similarity, metadata columns, incremental upsert and delete, and it handles the scale of a personal corpus comfortably. It also fits your existing familiarity with the project, so the integration will be quick.

Lightweight alternative for a minimal build or pure CPU: `sqlite-vec` (single file, no extra service). Make the store an interface (`VectorStore`) with at least `upsert`, `delete_by_path`, `search`, `count`, `list_paths` so either backend can sit behind it. LanceDB is the default.

---

## 7. System architecture

```
                 +-------------------+
   files  --->   |  File Walker      |  scan dirs, glob filter, hash, detect modality
                 +---------+---------+
                           |
                           v
                 +-------------------+
                 |  Preprocessors    |  per-modality prep (text chunking, pdf render, etc.)
                 +---------+---------+
                           |
                           v
                 +-------------------+
                 |  Embedding Service|  jina-v5-omni, document-side encoder, batched
                 +---------+---------+
                           |
                           v
                 +-------------------+
                 |  Vector Store     |  LanceDB: vectors + metadata, upsert/delete
                 +---------+---------+
                           ^
                           |
   query (any modality) -> |  Search Service |  query-side encoder, ANN, modality filter, fuse
                           |
        +------------------+------------------+
        |                  |                  |
        v                  v                  v
   REST API           MCP Server           CLI
   (FastAPI)          (stdio + HTTP)        (wraps REST)
        |
        v
   Local Web UI (served by the same process)
```

Data flow, indexing: walker finds candidate files, filters by glob and size, computes a content hash, compares against the store to skip unchanged files, routes each file to its preprocessor, the embedding service produces a document-side vector, the store upserts the record keyed by path plus chunk index.

Data flow, query: caller submits a query (text string, or a path/bytes for image/audio/video, or a tuple for fused), the search service produces a query-side vector, runs ANN search in the store with an optional modality filter, and returns ranked hits with metadata and a preview.

---

## 8. Component specs

### 8.1 Configuration

Single config file (`config.toml` or `config.yaml`) plus env overrides. Keys:

- `index.directories`: list of absolute paths to index
- `index.include_globs`, `index.exclude_globs`: defaults exclude `node_modules`, `.git`, dotdirs, and files over `index.max_file_mb` (default 200)
- `index.modalities`: which of text/image/audio/video/pdf are enabled (default all)
- `index.text_chunk_tokens` (default 512), `index.text_chunk_overlap` (default 64)
- `model.id`: default `jinaai/jina-embeddings-v5-omni-small`
- `model.device`: `cuda` | `cpu` | `auto` (default `auto`)
- `model.modality_load`: `omni` | `vision` | `audio` | `text` (default `omni`)
- `model.truncate_dim`: one of the Matryoshka dims (default 1024)
- `model.batch_size_text` (default 32). Image/audio/video are forwarded per sample.
- `store.backend`: `lancedb` | `sqlite-vec` (default `lancedb`)
- `store.path`: data directory (default `~/.local/share/<app>/index`)
- `server.host` (default `127.0.0.1`), `server.port` (default `8077`), `server.token` (required if host is not loopback)
- `watch.enabled` (default false), `watch.debounce_ms` (default 1500)
- `offline`: bool, when true set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` at startup (default true)

Validate config on startup and fail loudly with a clear message on bad paths or an unknown model id.

### 8.2 File walker and ingestion

- Walk `directories`, apply include/exclude globs, skip files over the size cap, skip unsupported extensions.
- For each candidate, compute a fast content hash (BLAKE3 or xxhash over the bytes; for very large media, hash size + mtime + first and last 1MB to avoid full reads, and make this configurable).
- Look up the path in the store. If the hash matches the stored hash, skip. If the path exists with a different hash, delete old records for that path and re-embed. If the path is gone from disk, delete its records (handled in a sweep pass).
- Detect modality from extension first, content-sniff as a fallback (the model also content-sniffs extensionless files, but the walker should classify for routing).
- Emit ingestion work items to the preprocessors. Support a bounded queue and a configurable worker count for I/O-bound prep.

### 8.3 Per-modality preprocessing

- **Text**: read as UTF-8 (best-effort decode), chunk by tokens with overlap. Each chunk becomes one document record with `chunk_index` and a `parent_path`. Keep a short preview (first ~200 chars).
- **PDF**: two records per page is the high-quality option: (a) render the page to an image with `pypdfium2` and embed it via the vision pathway, (b) extract the page's selectable text, if any, and embed as text. Minimum viable: vision pathway only. Make text extraction a toggle (`pdf.extract_text`, default on). Store `page_number`.
- **Image**: pass the path directly. Preview is a small thumbnail path or a base64 thumbnail generated at index time and stored on disk next to the index.
- **Audio**: pass the path directly (the processor handles 16kHz resample and feature extraction). Preview is the filename plus duration. Optionally chunk long audio into windows (`audio.window_seconds`, default off) so long files are not collapsed into one vector.
- **Video**: pass the path directly (model samples 32 frames). Preview is a thumbnail extracted at the midpoint frame plus duration. Optionally segment long video into clips (`video.segment_seconds`, default off) so a query can land on a moment, not the whole file. If segmenting, store `start_seconds` and `end_seconds`.

Decoding failures must not abort the run. Log the file, mark it failed in a `failures` table, continue.

### 8.4 Embedding service

Interface:

```
embed_documents(items: list[Modal]) -> ndarray   # document-side encoder
embed_query(item: Modal) -> ndarray               # query-side encoder
```

`Modal` is text (str), a file path, raw bytes, a PIL image / ndarray, or a tuple of those for a fused embedding.

- Load the model once at startup with `trust_remote_code=True`, `model_kwargs={"default_task": "retrieval", "modality": <config>}`, on `model.device`.
- Indexing uses the document-side encoder. Queries use the query-side encoder. If the installed `sentence-transformers` version does not accept a given modality through `encode_document`/`encode_query`, fall back to `encode(..., prompt_name="retrieval.query" | "retrieval.document")` or the documented task prompt for that version. Abstract this so the rest of the code does not care.
- Apply `truncate_dim` consistently. Output vectors are unit-norm.
- Batch text. Forward image/audio/video per sample (the library does this anyway). For large media libraries where indexing throughput matters, allow an optional vLLM-backed path (`model.serving = "vllm"`) that serves the retrieval task and embeds via the local vLLM endpoint. This is optional and CUDA-only.
- Record `model.id` and `truncate_dim` as index metadata. Refuse to query an index whose stored model id or dim differs from the running config, with a clear "reindex required" error.

### 8.5 Vector store and data model

One record per indexed unit (a text chunk, a PDF page, an image, an audio window, a video segment, or a whole short file).

Record fields:

- `id`: stable hash of `path + chunk_index + modality`
- `path`: absolute file path
- `parent_path`: same as path for single-unit files, the source file for chunks/pages/segments
- `modality`: `text | image | audio | video | pdf`
- `chunk_index`, `page_number`, `start_seconds`, `end_seconds`: nullable positional fields
- `content_hash`: hash used for change detection
- `mtime`: file modified time
- `preview`: short text or thumbnail reference
- `vector`: float array, dim = `truncate_dim`
- `dim`, `model_id`: provenance
- `indexed_at`: timestamp

Operations: `upsert(records)`, `delete_by_path(path)`, `search(vector, top_k, modality_filter, path_prefix_filter)`, `count()`, `list_paths()`, `stats()`. Cosine similarity. Build an ANN index appropriate to the backend (LanceDB IVF/HNSW as available). Keep a separate small table for `failures` and for index-level `metadata` (model id, dim, created_at, schema version).

### 8.6 Search service (any2any)

- Accept a query as: text string, a file path or bytes for image/audio/video, or a list/tuple for a fused multimodal query.
- Embed with the query-side encoder, truncate to the index dim.
- ANN search with optional filters:
  - `modalities`: restrict results to a subset (for example, text query but only return videos). This is the core any2any control.
  - `path_prefix` or `dir`: restrict to a subtree.
  - `top_k` (default 20), `min_score` (optional).
- Return ranked hits: `path`, `modality`, positional fields, `score`, `preview`, and for media a thumbnail reference and a way to open the file (file URI).
- Group hits by `parent_path` optionally (`group_by_file=true`) so 12 matching pages of one PDF collapse to one result with sub-hits.
- All five document modalities must be retrievable from all four query modalities. Write a matrix test (Section 14).

### 8.7 REST API (FastAPI, localhost)

JSON over HTTP, bound to `127.0.0.1` by default. If `server.token` is set, require `Authorization: Bearer <token>` on every route except `GET /health`. No HTML forms.

Endpoints:

- `GET /health` -> `{status, model_id, dim, doc_count, indexing}`
- `GET /stats` -> per-modality counts, index size on disk, last index time, failure count
- `POST /index` -> body `{paths?: string[], full?: bool}`. Starts or resumes indexing (async job). Returns `{job_id}`. If `paths` omitted, use config directories. `full=true` forces re-embed of everything.
- `GET /index/{job_id}` -> `{state: queued|running|done|error, processed, total, failed, eta_seconds}`
- `POST /index/sweep` -> delete records whose files no longer exist
- `DELETE /index` -> body `{confirm: true}` clears the whole index
- `POST /search` -> body:
  ```json
  {
    "query": "string OR null",
    "query_file": "path OR null",
    "query_files": ["path", "..."],        // fused multimodal query
    "modalities": ["text","image","audio","video","pdf"],
    "top_k": 20,
    "min_score": 0.0,
    "dir": "optional path prefix",
    "group_by_file": false
  }
  ```
  Exactly one of `query`, `query_file`, `query_files` is set. Returns `{hits: [...], took_ms}`.
- `POST /search/upload` -> multipart upload of a query image/audio/video (so the web UI and agents can query by a file that is not already on the indexed machine's path), then same search semantics.
- `GET /file?path=...` -> stream the original file (loopback only, path must be inside an indexed directory; reject path traversal) so the UI can preview results.
- `GET /thumb?id=...` -> stream a thumbnail.

Return clear typed errors: `409` if a query arrives during a blocking reindex stage that cannot serve, `412` if the index model/dim mismatches config (reindex required), `422` on bad query shape.

### 8.8 MCP server

Expose the search capability over MCP so OpenClaw, Hermes, and Claude Desktop can mount it. Support stdio transport (for local agents that spawn the server) and an optional HTTP/SSE transport. Tools:

- `search_files(query: string, modalities?: string[], top_k?: int, dir?: string) -> hits[]` — text-query path, the common case for an agent. Each hit returns path, modality, score, and a short preview. Keep payloads small (token-efficient): return at most `top_k` hits with trimmed previews, not full file contents.
- `search_by_file(path: string, modalities?: string[], top_k?: int) -> hits[]` — query by a file already on disk.
- `get_index_stats() -> stats` — counts and health.
- `reindex(paths?: string[]) -> job_id` — optional, gate behind a config flag `mcp.allow_index` (default false) so agents cannot trigger heavy work unless you allow it.

Design notes grounded in how these agents behave: MCP calls can be token-heavy compared to a CLI, and reliability drops on harder tasks, so keep tool outputs lean and also ship the CLI (8.9) so Hermes-style skills can wrap a thin command instead of a chatty tool. Bind any HTTP transport to loopback and require the token.

### 8.9 CLI

A thin command that wraps the REST API. Token-efficient, scriptable, and easy to wrap as a Hermes skill or an OpenClaw command.

- `<app> index [PATHS...] [--full]`
- `<app> search "QUERY" [--modalities text,image] [--top-k 20] [--dir PATH] [--json]`
- `<app> search-file PATH [--modalities ...]`
- `<app> status`
- `<app> watch` (foreground watcher)
- `<app> serve` (start the API + web UI)
- `<app> mcp` (start the MCP server on stdio)

Human-readable table output by default, `--json` for machine use.

### 8.10 Local web UI

Served by the API process at the bound host/port. For WSL this is the cleanest UI: open `http://127.0.0.1:8077` from the Windows browser. A small single-page app, no build-server requirement beyond what the agent sets up. Must support:

- A single search box that also accepts a dropped or pasted image/audio/video file (uses `/search/upload`).
- Modality filter chips (text, image, audio, video, pdf) to control what comes back.
- Results grid: thumbnails for images/video, a waveform or filename card for audio, page snapshot for PDF, text snippet for text. Each result shows the score and a click-to-open (`/file`) and reveal-in-folder affordance.
- An indexing panel: pick directories, start/stop indexing, live progress, failure list, total counts.

Keep it functional and fast. A native desktop shell (Tauri) is a possible later step but is out of scope for v1.

### 8.11 Watch / incremental indexing

- `watchdog`-based directory watcher behind `watch.enabled`. Debounce events, coalesce bursts, route create/modify to the ingestion path and delete to `delete_by_path`.
- On startup, always run a quick reconciliation: sweep for deleted files, and optionally a hash check pass for changed files (configurable, since a full hash pass over large media is slow).

---

## 9. Airgapped and offline requirements

- One-time setup downloads the full model repo, including the custom `*.py` modeling code that `trust_remote_code` loads, into a local cache. Provide a `setup` command or script that fetches `model.id` and any required processor assets while online, then verifies they load.
- At runtime, set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` (driven by `offline=true`). Assert no outbound network: there must be zero network calls during index or query. Add a test that runs the query path with networking disabled.
- Pin the model revision (a specific commit hash), not a moving tag, so the custom code cannot change under you. Document the pinned revision in the README.
- Optionally vendor the model's custom code into the repo and load from the local path, given `trust_remote_code` executes that code (see Security).

## 10. WSL-specific requirements

- **GPU**: WSL2 uses the Windows host NVIDIA driver. The user installs the Windows driver; inside WSL they install the CUDA toolkit and a CUDA-enabled PyTorch. Detect CUDA availability and fall back to CPU with a visible warning. Document the WSL CUDA setup in the README.
- **Filesystem performance**: indexing files under `/mnt/c` (Windows drives) goes over the 9p bridge and is slow for large corpora. Recommend indexing files that live in the Linux filesystem, and print a warning when an indexed directory is under `/mnt/`. Do not block it, just warn.
- **Networking**: WSL2 forwards `localhost` to Windows, so the web UI at `127.0.0.1:8077` is reachable from the Windows browser without extra config in current WSL builds. Keep the default bind on loopback.
- **ffmpeg and codecs**: install `ffmpeg` inside the WSL distro for audio/video decoding coverage.
- Provide both a plain-Linux and a WSL section in the README; the only real deltas are GPU driver provenance and the `/mnt/` warning.

## 11. Security

The local-agent ecosystem has had real incidents (credential leakage, loopback services brute-forced by malicious web pages, tens of thousands of exposed instances). Defaults must be safe:

- Bind to `127.0.0.1` only. Refuse to start on a non-loopback host unless `server.token` is set, and even then warn.
- Require a bearer token for all routes except `/health` whenever the host is not loopback; support an opt-in token on loopback too.
- The `/file` route must confine reads to indexed directories and reject path traversal (`..`, symlink escapes).
- `trust_remote_code` runs the model repo's Python. Pin the revision and prefer vendoring that code so a cache poisoning or a model update cannot silently change executed code. Document this.
- No telemetry. No outbound calls. State this in the README and enforce with the offline test.
- `mcp.allow_index` defaults false so a connected agent cannot trigger heavy indexing or deletion without explicit opt-in.

## 12. Performance targets (personal-machine scale)

These are targets, not hard SLAs. Tune per hardware.

- Query latency (text query, GPU, index up to ~1M vectors): under ~300ms end to end excluding cold model load.
- Query latency on CPU with the nano model and `truncate_dim<=512`: under ~2s.
- Indexing throughput, text: thousands of chunks per minute on GPU. Media is per-sample and slower; report a realistic rate in `stats` rather than promising a number.
- Cold start (model load) acceptable up to tens of seconds on first request; keep the server warm.
- Memory: `omni` load of the small model needs roughly a few GB for weights plus tower and activation overhead. Document measured VRAM/RAM for small and nano after the first build, and make `modality_load` and the nano fallback the documented levers for tight machines.

## 13. Milestones and per-milestone acceptance

**M0 Skeleton.** Repo, `uv` env, config loading and validation, model loads offline on CPU and GPU, `embed_query`/`embed_documents` return unit-norm vectors of the configured dim for a text input. Done when a script embeds two strings and prints their cosine similarity, fully offline.

**M1 Text index + search + REST.** File walker for text, chunking, LanceDB upsert, `/search` text-to-text, `/index`, `/stats`, `/health`. Done when indexing a folder of text/markdown and searching returns ranked, correct hits via curl.

**M2 Images and PDF.** Image indexing, PDF vision pathway plus optional text extraction, thumbnails, text-to-image and image-to-image search, `/search/upload`, `/file`, `/thumb`. Done when a dropped image finds visually similar images and a text query finds matching PDF pages.

**M3 Audio and video.** Audio and video indexing with previews, optional windowing/segmentation, full any2any matrix working. Done when the modality matrix test (14) passes.

**M4 Incremental + watch + CLI.** Change detection by hash, delete sweep, `watchdog` watcher, the full CLI. Done when editing/adding/deleting files updates results without a full reindex, and the CLI covers index/search/status/serve.

**M5 MCP + Web UI.** MCP server (stdio + optional HTTP) with the four tools, and the local web UI with search, modality filters, results grid, and the indexing panel. Done when an MCP-capable agent (Claude Desktop or Hermes) can call `search_files` and get hits, and the web UI does an end-to-end search of every modality.

**M6 Hardening + docs.** Offline-network test, security defaults, WSL doc, README with setup/airgap/WSL sections, measured memory numbers, pinned model revision. Done when a fresh machine can follow the README to a working offline install.

## 14. Overall acceptance criteria (definition of done)

- Indexing a mixed corpus of all five file groups completes, with failures logged not fatal.
- The any2any matrix passes: for each query modality in `{text, image, audio, video}` and each document modality in `{text, image, audio, video, pdf}`, a known-relevant query returns the expected item in the top results. That is a 4x5 grid of passing retrieval checks plus a fused-query check.
- A second run with no file changes re-embeds nothing (verified by counters).
- Editing one file re-embeds only that file; deleting one file removes only its records.
- Query and index run with networking disabled (offline test green).
- REST API, MCP server, CLI, and web UI all reach the same index and agree on results.
- Server binds loopback by default; `/file` rejects traversal; non-loopback start without a token is refused.
- README lets a fresh Linux box and a fresh WSL2 box reach a working install.

## 15. Test plan

- **Unit**: chunker boundaries and overlap, hash stability, modality detection (including extensionless content-sniff), path-traversal rejection on `/file`, config validation.
- **Embedding**: output dim equals `truncate_dim`, vectors unit-norm, document vs query encoder produce different vectors for the same text, fused tuple yields one vector.
- **Retrieval matrix**: the 4x5 grid plus fused query, run against a small fixed fixture corpus committed to the repo (a few text files, images, short audio, short video, a small PDF) with expected top hits asserted.
- **Incremental**: add/modify/delete reconciliation counters.
- **Offline**: run the query path with network access blocked at the process level; assert success and zero connection attempts.
- **API contract**: every endpoint with valid and invalid bodies, token enforcement, the 412 model/dim mismatch path.
- **MCP**: a harness that connects over stdio, lists tools, calls `search_files` and `get_index_stats`, asserts shapes and that `reindex` is blocked when `mcp.allow_index=false`.
- **WSL smoke** (manual, documented): GPU detection, `/mnt/` warning, web UI reachable from Windows browser.

## 16. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| `jina-v5-omni` license is non-commercial (CC BY-NC 4.0) | Fine for personal/research. Flag clearly in README; route any commercial use to a Jina license or a permissively-licensed alternative model behind the same `VectorStore`/`EmbeddingService` interfaces. |
| `trust_remote_code` executes model repo code | Pin a commit revision, prefer vendoring the custom code, document it. |
| No ONNX/GGUF/Rust port exists, so "no-Python" is not achievable now | Accept Python core (Option A), or isolate Python to the embedding worker (Option B). Stated up front, not discovered late. |
| Per-sample media embedding is slow on large libraries | Optional vLLM path on CUDA, nano fallback, segment long media so work is bounded, report real throughput. |
| Large-media full hashing is slow | Configurable partial-hash strategy (size + mtime + head/tail bytes). |
| WSL `/mnt/c` indexing is slow | Warn on `/mnt/` paths, recommend Linux-filesystem corpora. |
| CPU-only machines | nano model + low `truncate_dim`; document expected latency; everything still works, just slower. |
| Audio "search by sound" expectations | The model embeds audio directly. It is strong on audio retrieval but it is not a music-fingerprint or exact-match tool. Set expectations in docs. |
| Index/model drift after a model swap | Store model id + dim in index metadata, refuse mismatched queries with a clear reindex error. |
| Loopback service exposure | Loopback bind by default, token gate off-loopback, no telemetry, `mcp.allow_index` off by default. |

## 17. Open questions for Kau (decide before or during M0)

1. App name (`omnifind`, `localsense`, other).
2. Architecture Option A (all-Python, faster to ship) or B (native shell + Python embedding worker, closer to the original's lean-runtime feel). Default A.
3. Default `truncate_dim`: 1024 for quality or 512 to halve storage and speed up search. Default 1024.
4. Long media: segment audio/video by default so queries can hit moments, or embed whole files for v1 and add segmentation later. Default whole-file for v1, segmentation behind a flag.
5. Optional audio/video transcription enrichment (Whisper) to also index a text track alongside the native audio/video embedding, improving keyword-style recall. Out of scope for v1 unless you want it in.
6. Vector store default: LanceDB (recommended) vs sqlite-vec for a truly minimal footprint. Default LanceDB.

## 18. References

- jina-embeddings-v5-omni-small model card (specs, file types, deps, usage): https://huggingface.co/jinaai/jina-embeddings-v5-omni-small
- jina-embeddings-v5-omni announcement and modality coverage: https://jina.ai/news/jina-embeddings-v5-omni-multimodal-embeddings-for-text-image-audio-and-video/
- jina-embeddings-v5-omni technical writeup (frozen-tower composition): https://arxiv.org/html/2605.08384v1
- jina v5-omni small model page (mixed-modality batches, Matryoshka, formats): https://jina.ai/models/jina-embeddings-v5-omni-small/
- MCP as the shared agent-tool protocol (works with Hermes, OpenClaw, Claude Desktop): https://openclawlaunch.com/guides/hermes-agent-mcp
- LanceDB (embedded on-disk vector store): https://lancedb.github.io/lancedb/