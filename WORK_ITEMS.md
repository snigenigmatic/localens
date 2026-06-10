# Localens Work Items

This is the active project checklist for making Localens credible as a
resume-grade local search engine and agent/MCP tool.

## Goal

Bring Localens to full agent/MCP-ready standards: stress-tested core
indexing/search, bounded multithreaded indexing, reproducible performance
evidence, reliable MCP/agent tool surfaces, documentation, and CI coverage.

## Core Reliability

- [x] Add bounded scan support before indexing.
- [x] Add `min_files`, `max_files`, and `confirm_large` guardrails.
- [x] Add job cancellation.
- [x] Reject overlapping index jobs so agent-triggered indexing cannot start
  concurrent heavy work.
- [x] Serialize PDF preprocessing under threaded indexing after a 500-file
  stress run exposed a native `libpdfium.so` segfault.
- [x] Report indexing phase, scanned count, selected count, failures, and job
  messages.
- [x] Log vector-store search failures.
- [x] Add CI for install, compile, tests, package build, and CLI smoke test.

## Performance And Stress

- [x] Build deterministic 100-file and 200-file benchmark corpora.
- [x] Run exact 100-file and 200-file benchmark reports.
- [x] Add bounded multithreaded indexing:
  - [x] Add config knobs for `preprocess_workers`, `queue_size`,
    `embed_batch_size`, and `upsert_batch_size`.
  - [x] Split indexing into scan, parallel preprocess, single embedding
    batcher, and batched store writer stages.
  - [x] Keep queues bounded so preprocessing cannot outrun embedding and fill
    memory.
  - [x] Preserve cancellation, min/max guardrails, progress, and failure
    logging.
  - [x] Add tests for worker limits, cancellation, and batch flush behavior.
- [x] Add benchmark comparison for serial vs bounded multithreaded indexing.
- [x] Add staged corpus runs for 500, 1k, and larger bounded inputs.
- [x] Run 500-file and 1000-file bounded index/load benchmarks and publish
  generated report names in this tracker.
- [x] Track CPU, RSS, GPU memory, GPU utilization, indexing throughput, search
  p50/p95/p99, RPS, and queue gap in generated reports.
- [x] Add a manual GitHub Actions benchmark workflow that does not run on every
  PR.

## MCP And Agent Standards

- [x] Add MCP smoke tests that start the stdio server, list tools, and call the
  search/stat tools.
- [x] Ensure `mcp.allow_index=false` blocks agent-triggered indexing by default.
- [x] Expose bounded scan/reindex/cancel flows to MCP only when explicitly
  enabled.
- [x] Keep MCP outputs token-efficient: trimmed previews, capped result counts,
  compact stats, and no large file bodies.
- [x] Document agent setup for Claude Desktop, Hermes, OpenClaw, and generic MCP
  clients.
- [x] Add an agent-facing health/status contract with index size, model id,
  dimensions, failure count, and last index time.
- [x] Add benchmark/report discovery so agents can inspect recent performance
  evidence.

## Documentation And Release Polish

- [x] Add architecture notes for the bounded indexing pipeline.
- [x] Add a performance-results table to the main README.
- [x] Add a safe full-filesystem indexing playbook based on staged scans.
- [x] Add troubleshooting for CUDA fallback, old NVIDIA drivers, WSL paths, and
  memory pressure.
- [x] Add badges for CI and project status after workflows settle.
- [x] Add a repo-owned `bin/localens` launcher for direct path and symlinked
  PATH usage, with CI smoke coverage.

## External Validation Before Goal Closure

- [x] Validate the documented setup with at least one real MCP client
  installation: Claude Desktop, Claude Code, Hermes, OpenClaw, or MCP Inspector.
  - [x] Add repeatable MCP Inspector CLI validation script.
  - [x] Run the Inspector validation on a machine with Node.js/npm available in
    the same environment as Localens and save the report.
    Evidence: `benchmarks/mcp-inspector-localens-real.json` from
    2026-06-10T17:55:19Z, ignored as generated JSON.
- [x] Run 500-file and 1000-file index/load benchmarks on a stable machine and
  compare them against the existing 100/200-file reports.
  - [x] Run 500-file full threaded index benchmark.
    Evidence: `benchmarks/benchmark-20260610T180408Z-corpus-500-threaded-index.json`.
  - [x] Run 500-file load benchmark on the built index.
    Evidence: `benchmarks/benchmark-20260610T180534Z-corpus-500-threaded-load.json`.
  - [x] Run 1000-file full threaded index benchmark.
    Evidence: `benchmarks/benchmark-20260610T181453Z-corpus-1000-threaded-index.json`.
  - [x] Run 1000-file load benchmark.
    Evidence: `benchmarks/benchmark-20260610T181608Z-corpus-1000-threaded-load.json`.
- [x] Run a staged full-filesystem benchmark only after scan caps and resource
  limits are explicitly chosen for the machine.
  Evidence: scan-only `/` run capped at 1000 selected files,
  `benchmarks/benchmark-20260610T181831Z-full-filesystem-1000-scan.json`.
