# Operations Playbook

This playbook is for running Localens safely on real folders, including large
home directories and eventual full-filesystem experiments.

## Safe Scale-Up Path

Do not start with `/`. Move through bounded stages:

1. Prove startup and model loading.
2. Scan a small folder.
3. Index 100 files.
4. Index 200 files.
5. Index 500 and 1000 files only after the smaller runs are clean.
6. Expand by subfolder, not by whole filesystem.
7. Treat `/` as a final stress run, never as the first production run.

Start the API:

```bash
uv run localens serve --config localens.toml
```

In a second terminal, scan before indexing:

```bash
uv run localens scan /home/you/documents --min-files 100 --max-files 100
```

When `--max-files` is set, scan stops after `max_files + 1` eligible files and
reports `truncated=true` if the folder has more than the selected cap. This is
intentional: staged scans should prove a safe bounded run, not exhaustively walk
the whole machine.

If the scan looks right, index with the same bounds:

```bash
uv run localens index /home/you/documents --min-files 100 --max-files 100
```

Then move to 200:

```bash
uv run localens scan /home/you/documents --min-files 200 --max-files 200
uv run localens index /home/you/documents --min-files 200 --max-files 200
```

For benchmark-grade reports, use `scripts/benchmark.py` instead of ad hoc CLI
runs. The benchmark script records index throughput, search latency, queue gap,
CPU, RSS, and GPU samples.

## Suggested Large-Folder Config

Use a separate config and store path for large runs so fixture and development
indexes do not get mixed:

```toml
[index]
directories = ["/home/you"]
exclude_globs = [
  "**/node_modules/**",
  "**/.git/**",
  "**/.*/**",
  "**/__pycache__/**",
  "**/.venv/**",
  "**/.cache/**",
  "**/.local/share/Trash/**",
  "**/dist/**",
  "**/build/**",
]
preprocess_workers = 4
queue_size = 16
embed_batch_size = 8
upsert_batch_size = 128

[store]
path = "~/.local/share/localens/index-large"

[model]
device = "auto"
truncate_dim = 1024

[server]
host = "127.0.0.1"
port = 8078
```

The threaded settings above are conservative: preprocessing overlaps with model
work, but embedding batches stay small enough for visible progress and better
cancellation behavior.

## Full-Filesystem Playbook

Full-filesystem experiments should be scan-led and reversible:

1. Use a dedicated config and store path.
2. Exclude virtual filesystems, package caches, hidden directories, build
   outputs, virtual environments, Windows mounts under WSL, trash, and known
   secret directories.
3. Run scan-only first with a cap.
4. Index with the same cap.
5. Increase caps gradually and compare resource reports.
6. Only run unbounded indexing after bounded reports show acceptable memory and
   failure behavior.

Example staged run:

```bash
uv run python scripts/benchmark.py \
  --config benchmarks/full-filesystem.localens.toml \
  --index-path /home/you \
  --min-index-files 500 \
  --max-index-files 500 \
  --scan-only \
  --label home-500-scan
```

Then:

```bash
uv run python scripts/benchmark.py \
  --start-server \
  --config benchmarks/full-filesystem.localens.toml \
  --base-url http://127.0.0.1:8078 \
  --index-path /home/you \
  --index-full \
  --min-index-files 500 \
  --max-index-files 500 \
  --index-timeout 1800 \
  --requests 60 \
  --concurrency 1,2,4 \
  --label home-500
```

If that is clean, repeat for 1000, then larger caps. Keep the benchmark JSON
reports; they are evidence for both engineering decisions and resume claims.

## Agent-Triggered Indexing

Keep `mcp.allow_index = false` for normal agent use. Turn it on only for a
supervised session, and give the agent this workflow:

1. Call `scan_index` with `min_files` and `max_files`.
2. Report the selected count, selected size, and modality mix.
3. Wait for approval.
4. Call `reindex` with the same bounds.
5. Poll `get_index_job`.
6. Call `cancel_index` if the job looks unhealthy.

Do not let an agent call unbounded `reindex` on `/`.

## CUDA And Device Troubleshooting

If `torch` fails to import with a missing CUDA library, the installed PyTorch
wheel and local CUDA runtime do not match. Install a CPU wheel or a CUDA wheel
that matches the machine.

If PyTorch warns that the NVIDIA driver is too old, either update the host
driver or set:

```toml
[model]
device = "cpu"
```

CPU mode is slower, but it is predictable and avoids failed CUDA initialization
during agent startup.

For WSL2, the NVIDIA driver comes from Windows. Avoid installing a Linux display
driver inside WSL; use a PyTorch build compatible with the Windows host driver.

## Memory Pressure

Symptoms:

- The machine becomes sluggish or crashes during indexing.
- RSS keeps growing during a run.
- Cancellation takes a long time while a model call is active.

Actions:

- Lower `preprocess_workers`.
- Lower `queue_size`.
- Lower `embed_batch_size`.
- Use `max_files` caps.
- Split the corpus by subfolder.
- Disable large media modalities for a run if text/PDF coverage is enough.
- Run scan-only before index/load benchmarks.

The safest threaded starting point for this project has been:

```toml
[index]
preprocess_workers = 4
queue_size = 16
embed_batch_size = 8
upsert_batch_size = 128
```

## WSL Path Notes

Run Localens where the files live. If the corpus is in WSL, use Linux paths such
as `/home/you/documents`. If an MCP client on Windows must spawn Localens inside
WSL, launch through `wsl.exe` and keep Linux paths inside the WSL command
arguments.

Avoid indexing `/mnt/c` as a first large run. Windows-mounted paths can be much
slower from WSL than native Linux paths and can make scan/index timings hard to
interpret.

## Recovery

If a run is too heavy:

```bash
uv run localens cancel-index <job-id>
```

If a benchmark server is stuck, stop it with `Ctrl+C` in the terminal that
started it. If the process is detached, find it:

```bash
ps -ef | rg 'localens serve|scripts/benchmark.py|uvicorn'
```

After a crash or forced stop, restart the server, run `localens status`, inspect
`failure_count`, and resume with a lower cap.
