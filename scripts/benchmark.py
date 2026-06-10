#!/usr/bin/env python3
"""Benchmark Localens search latency, load behavior, and indexing throughput.

The script can target an already running server or start ``localens serve``
itself, then writes JSON and Markdown reports under ``benchmarks/``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import signal
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx


DEFAULT_QUERIES = [
    "blue circle",
    "machine learning",
    "python guide",
    "rust ownership",
    "green nature",
    "sample pdf",
]


@dataclass
class Sample:
    started_at: float
    latency_ms: float
    server_took_ms: float | None
    status_code: int
    ok: bool
    error: str | None = None


@dataclass
class ResourceSample:
    ts: float
    pid: int | None
    cpu_percent: float | None
    rss_mb: float | None
    gpu_used_mb: float | None
    gpu_util_percent: float | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Localens indexing and search load benchmarks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8077")
    parser.add_argument("--token", default=os.environ.get("LOCALENS_TOKEN", ""))
    parser.add_argument("--config", default=None, help="Config passed to `localens serve` when --start-server is used.")
    parser.add_argument("--start-server", action="store_true", help="Start and stop `uv run localens serve` for this run.")
    parser.add_argument("--server-timeout", type=float, default=900.0, help="Seconds to wait for server startup.")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup requests before measured load.")
    parser.add_argument("--requests", type=int, default=60, help="Measured requests per concurrency level.")
    parser.add_argument("--concurrency", default="1,2,4,8", help="Comma-separated concurrency levels.")
    parser.add_argument("--queries", nargs="*", default=DEFAULT_QUERIES)
    parser.add_argument("--modalities", default="text,image,audio,video,pdf")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--group-by-file", action="store_true")
    parser.add_argument("--index-path", action="append", default=[], help="Path to index before load testing. May be repeated.")
    parser.add_argument("--index-full", action="store_true", help="Force reindex of files found under --index-path.")
    parser.add_argument("--min-index-files", type=int, default=0, help="Require at least this many selected files after scanning. 0 disables the check.")
    parser.add_argument("--max-index-files", type=int, default=0, help="Cap indexed files after scanning --index-path. 0 means no cap.")
    parser.add_argument("--index-confirm-large", action="store_true", help="Allow unbounded large indexing jobs at the API guardrail.")
    parser.add_argument("--index-timeout", type=float, default=0.0, help="Cancel indexing if it exceeds this many seconds. 0 disables the timeout.")
    parser.add_argument("--scan-only", action="store_true", help="Scan --index-path and write a report without starting indexing/load.")
    parser.add_argument("--skip-load", action="store_true", help="Only run startup/indexing checks.")
    parser.add_argument("--poll-interval", type=float, default=2.0)
    parser.add_argument("--sample-interval", type=float, default=1.0)
    parser.add_argument("--output-dir", default="benchmarks")
    parser.add_argument("--label", default="", help="Optional label included in output filenames.")
    return parser.parse_args()


def headers(token: str) -> dict[str, str]:
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def parse_levels(raw: str) -> list[int]:
    levels = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value < 1:
            raise ValueError("concurrency levels must be positive")
        levels.append(value)
    if not levels:
        raise ValueError("at least one concurrency level is required")
    return levels


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[int(rank)]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def summarize_samples(samples: list[Sample], wall_ms: float) -> dict[str, Any]:
    ok_samples = [s for s in samples if s.ok]
    latencies = [s.latency_ms for s in ok_samples]
    server_times = [s.server_took_ms for s in ok_samples if s.server_took_ms is not None]
    total = len(samples)
    errors = total - len(ok_samples)
    return {
        "requests": total,
        "ok": len(ok_samples),
        "errors": errors,
        "error_rate": errors / total if total else 0.0,
        "wall_ms": wall_ms,
        "throughput_rps": len(ok_samples) / (wall_ms / 1000.0) if wall_ms > 0 else 0.0,
        "latency_ms": {
            "mean": statistics.fmean(latencies) if latencies else None,
            "median": percentile(latencies, 50),
            "p90": percentile(latencies, 90),
            "p95": percentile(latencies, 95),
            "p99": percentile(latencies, 99),
            "min": min(latencies) if latencies else None,
            "max": max(latencies) if latencies else None,
        },
        "server_took_ms": {
            "mean": statistics.fmean(server_times) if server_times else None,
            "median": percentile(server_times, 50),
            "p90": percentile(server_times, 90),
            "p95": percentile(server_times, 95),
            "p99": percentile(server_times, 99),
            "min": min(server_times) if server_times else None,
            "max": max(server_times) if server_times else None,
        },
    }


def fmt_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def fmt_float(value: float | None, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value:.2f}{suffix}"


def fmt_path_preview(paths: list[str], limit: int = 12) -> str:
    if len(paths) <= limit:
        return ", ".join(paths)
    preview = ", ".join(paths[:limit])
    return f"{preview}, ... ({len(paths) - limit} more)"


async def wait_for_server(base_url: str, token: str, timeout: float) -> dict[str, Any]:
    deadline = time.perf_counter() + timeout
    last_error: Exception | None = None
    async with httpx.AsyncClient(timeout=10.0, headers=headers(token)) as client:
        while time.perf_counter() < deadline:
            try:
                resp = await client.get(f"{base_url}/health")
                if resp.status_code == 200:
                    return resp.json()
                last_error = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            except Exception as exc:  # noqa: BLE001 - startup probing should keep retrying
                last_error = exc
            await asyncio.sleep(1.0)
    raise TimeoutError(f"server did not become healthy within {timeout:.0f}s: {last_error}")


def start_server(config: str | None) -> subprocess.Popen[str]:
    cmd = [sys.executable, "-m", "localens.cli", "serve"]
    if config:
        cmd.extend(["--config", config])
    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )


def stop_server(proc: subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


async def read_server_log(proc: subprocess.Popen[str], lines: list[str]) -> None:
    if proc.stdout is None:
        return
    while True:
        line = await asyncio.to_thread(proc.stdout.readline)
        if not line:
            break
        lines.append(line.rstrip())
        print(line, end="", flush=True)


async def run_index(
    base_url: str,
    token: str,
    paths: list[str],
    full: bool,
    min_files: int,
    max_files: int,
    confirm_large: bool,
    index_timeout: float,
    poll_interval: float,
) -> dict[str, Any] | None:
    if not paths:
        return None

    start = time.perf_counter()
    async with httpx.AsyncClient(timeout=60.0, headers=headers(token)) as client:
        resp = await client.post(
            f"{base_url}/index",
            json={
                "paths": paths,
                "full": full,
                "min_files": min_files,
                "max_files": max_files,
                "confirm_large": confirm_large,
            },
        )
        resp.raise_for_status()
        job_id = resp.json()["job_id"]

        last_job: dict[str, Any] = {"job_id": job_id}
        while True:
            await asyncio.sleep(poll_interval)
            job_resp = await client.get(f"{base_url}/index/{job_id}")
            job_resp.raise_for_status()
            last_job = job_resp.json()
            processed = last_job.get("processed", 0)
            total = last_job.get("total", 0)
            failed = last_job.get("failed", 0)
            state = last_job.get("state")
            print(f"index {state}: {processed}/{total} processed, {failed} failed", end="\r", flush=True)
            if state in ("done", "error", "cancelled"):
                print()
                break
            if index_timeout > 0 and time.perf_counter() - start > index_timeout:
                cancel_resp = await client.post(f"{base_url}/index/{job_id}/cancel")
                cancel_resp.raise_for_status()
                raise TimeoutError(f"index job {job_id} exceeded {index_timeout:.0f}s and cancellation was requested")

    wall_s = time.perf_counter() - start
    processed = int(last_job.get("processed", 0) or 0)
    return {
        "job": last_job,
        "paths": paths,
        "full": full,
        "min_index_files": min_files,
        "max_index_files": max_files,
        "confirm_large": confirm_large,
        "wall_seconds": wall_s,
        "processed_per_second": processed / wall_s if wall_s > 0 else None,
    }


def prepare_index_paths(
    config_path: str | None,
    paths: list[str],
    min_files: int,
    max_files: int,
    scan: bool = False,
) -> tuple[list[str], dict[str, Any] | None]:
    if min_files < 0 or max_files < 0:
        raise ValueError("--min-index-files and --max-index-files must be non-negative")
    if max_files > 0 and min_files > max_files:
        raise ValueError("--min-index-files cannot be greater than --max-index-files")
    if not paths or (min_files <= 0 and max_files <= 0 and not scan):
        return paths, None

    from collections import Counter
    import copy

    from localens.config import load_config
    from localens.walker import walk_directories

    cfg = load_config(config_path)
    cfg = copy.deepcopy(cfg)
    cfg.index.directories = paths
    scan_limit = max_files + 1 if max_files > 0 else None
    items = sorted(walk_directories(cfg, max_items=scan_limit), key=lambda item: (item.modality, item.path))
    truncated = max_files > 0 and len(items) > max_files
    selected = items[:max_files] if max_files > 0 else items
    if min_files > 0 and len(selected) < min_files:
        raise ValueError(
            f"selected {len(selected)} eligible files, but --min-index-files requires {min_files}. "
            "Use a larger input path or generate a benchmark corpus first."
        )
    counts = Counter(item.modality for item in items)
    selected_counts = Counter(item.modality for item in selected)

    return [item.path for item in selected], {
        "input_paths": paths,
        "eligible_files": len(items),
        "eligible_size_bytes": sum(item.size for item in items),
        "eligible_by_modality": dict(sorted(counts.items())),
        "min_index_files": min_files,
        "max_index_files": max_files,
        "truncated": truncated,
        "selected_files": len(selected),
        "selected_size_bytes": sum(item.size for item in selected),
        "selected_by_modality": dict(sorted(selected_counts.items())),
        "selected_paths_preview": [item.path for item in selected[:30]],
    }


async def one_search(
    client: httpx.AsyncClient,
    base_url: str,
    query: str,
    modalities: list[str],
    top_k: int,
    min_score: float,
    group_by_file: bool,
) -> Sample:
    payload = {
        "query": query,
        "modalities": modalities,
        "top_k": top_k,
        "min_score": min_score,
        "group_by_file": group_by_file,
    }
    started = time.perf_counter()
    try:
        resp = await client.post(f"{base_url}/search", json=payload)
        latency_ms = (time.perf_counter() - started) * 1000.0
        server_took = None
        if resp.headers.get("content-type", "").startswith("application/json"):
            data = resp.json()
            took = data.get("took_ms")
            if isinstance(took, int | float):
                server_took = float(took)
        return Sample(
            started_at=started,
            latency_ms=latency_ms,
            server_took_ms=server_took,
            status_code=resp.status_code,
            ok=200 <= resp.status_code < 300,
            error=None if 200 <= resp.status_code < 300 else resp.text[:300],
        )
    except Exception as exc:  # noqa: BLE001 - benchmark records failures as samples
        latency_ms = (time.perf_counter() - started) * 1000.0
        return Sample(
            started_at=started,
            latency_ms=latency_ms,
            server_took_ms=None,
            status_code=0,
            ok=False,
            error=repr(exc),
        )


async def run_load_level(
    base_url: str,
    token: str,
    queries: list[str],
    modalities: list[str],
    top_k: int,
    min_score: float,
    group_by_file: bool,
    total_requests: int,
    concurrency: int,
) -> tuple[list[Sample], float]:
    samples: list[Sample] = []
    queue: asyncio.Queue[int] = asyncio.Queue()
    for i in range(total_requests):
        queue.put_nowait(i)

    limits = httpx.Limits(max_keepalive_connections=max(1, concurrency), max_connections=max(1, concurrency))
    timeout = httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=30.0)
    async with httpx.AsyncClient(headers=headers(token), limits=limits, timeout=timeout) as client:
        async def worker() -> None:
            while True:
                try:
                    i = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                query = queries[i % len(queries)]
                sample = await one_search(client, base_url, query, modalities, top_k, min_score, group_by_file)
                samples.append(sample)
                queue.task_done()

        start = time.perf_counter()
        workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
        await asyncio.gather(*workers)
        wall_ms = (time.perf_counter() - start) * 1000.0

    samples.sort(key=lambda s: s.started_at)
    return samples, wall_ms


async def warmup(
    base_url: str,
    token: str,
    queries: list[str],
    modalities: list[str],
    top_k: int,
    min_score: float,
    group_by_file: bool,
    n: int,
) -> list[Sample]:
    if n <= 0:
        return []
    async with httpx.AsyncClient(headers=headers(token), timeout=300.0) as client:
        results = []
        for i in range(n):
            results.append(
                await one_search(
                    client,
                    base_url,
                    queries[i % len(queries)],
                    modalities,
                    top_k,
                    min_score,
                    group_by_file,
                )
            )
        return results


def descendant_pids(root_pid: int) -> set[int]:
    """Return all descendants of a process using Linux /proc metadata."""
    parent_by_pid: dict[int, int] = {}
    for stat_path in Path("/proc").glob("[0-9]*/stat"):
        try:
            stat = stat_path.read_text(encoding="utf-8").split()
            pid = int(stat[0])
            ppid = int(stat[3])
            parent_by_pid[pid] = ppid
        except Exception:
            continue

    descendants: set[int] = set()
    changed = True
    while changed:
        changed = False
        for pid, ppid in parent_by_pid.items():
            if pid in descendants:
                continue
            if ppid == root_pid or ppid in descendants:
                descendants.add(pid)
                changed = True
    return descendants


def process_stats(pid: int | None) -> tuple[float | None, float | None]:
    if pid is None:
        return None, None
    stat_path = Path(f"/proc/{pid}/stat")
    status_path = Path(f"/proc/{pid}/status")
    try:
        stat = stat_path.read_text(encoding="utf-8").split()
        utime = int(stat[13])
        stime = int(stat[14])
        ticks = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
        cpu_seconds = (utime + stime) / ticks
    except Exception:
        cpu_seconds = None

    rss_mb = None
    try:
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = float(line.split()[1])
                rss_mb = rss_kb / 1024.0
                break
    except Exception:
        pass
    return cpu_seconds, rss_mb


def resolve_sample_pid(root_pid: int | None) -> int | None:
    if root_pid is None:
        return None

    candidates = [root_pid, *sorted(descendant_pids(root_pid))]
    best_pid = root_pid
    best_rss = -1.0
    for pid in candidates:
        _cpu, rss_mb = process_stats(pid)
        if rss_mb is not None and rss_mb > best_rss:
            best_pid = pid
            best_rss = rss_mb
    return best_pid


def gpu_stats(pid: int | None) -> tuple[float | None, float | None]:
    used_mb: float | None = None
    util_percent: float | None = None
    try:
        util = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if util.returncode == 0 and util.stdout.strip():
            util_percent = float(util.stdout.strip().splitlines()[0].strip())
    except Exception:
        pass

    if pid is None:
        return used_mb, util_percent
    try:
        apps = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if apps.returncode == 0:
            for line in apps.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and parts[0] == str(pid):
                    try:
                        used_mb = float(parts[1])
                    except ValueError:
                        used_mb = None
                    break
    except Exception:
        pass
    return used_mb, util_percent


async def sample_resources(
    root_pid: int | None,
    interval: float,
    stop_event: asyncio.Event,
    output: list[ResourceSample],
) -> None:
    last_pid: int | None = None
    last_cpu_seconds: float | None = None
    last_ts: float | None = None
    while not stop_event.is_set():
        ts = time.perf_counter()
        pid = resolve_sample_pid(root_pid)
        if pid != last_pid:
            last_pid = pid
            last_cpu_seconds = None
            last_ts = None
        cpu_seconds, rss_mb = process_stats(pid)
        cpu_percent = None
        if cpu_seconds is not None and last_cpu_seconds is not None and last_ts is not None:
            elapsed = ts - last_ts
            if elapsed > 0:
                cpu_percent = ((cpu_seconds - last_cpu_seconds) / elapsed) * 100.0
        if cpu_seconds is not None:
            last_cpu_seconds = cpu_seconds
            last_ts = ts

        gpu_used_mb, gpu_util_percent = gpu_stats(pid)
        output.append(
            ResourceSample(
                ts=time.time(),
                pid=pid,
                cpu_percent=cpu_percent,
                rss_mb=rss_mb,
                gpu_used_mb=gpu_used_mb,
                gpu_util_percent=gpu_util_percent,
            )
        )
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass


def summarize_resources(samples: list[ResourceSample]) -> dict[str, Any]:
    def stats(values: list[float | None]) -> dict[str, float | None]:
        clean = [v for v in values if v is not None]
        return {
            "mean": statistics.fmean(clean) if clean else None,
            "max": max(clean) if clean else None,
        }

    pids = sorted({s.pid for s in samples if s.pid is not None})
    return {
        "sample_count": len(samples),
        "sampled_pids": pids,
        "cpu_percent": stats([s.cpu_percent for s in samples]),
        "rss_mb": stats([s.rss_mb for s in samples]),
        "gpu_used_mb": stats([s.gpu_used_mb for s in samples]),
        "gpu_util_percent": stats([s.gpu_util_percent for s in samples]),
    }


def write_reports(result: dict[str, Any], output_dir: Path, label: str) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = f"-{label}" if label else ""
    json_path = output_dir / f"benchmark-{stamp}{suffix}.json"
    md_path = output_dir / f"benchmark-{stamp}{suffix}.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(result), encoding="utf-8")
    return json_path, md_path


def markdown_report(result: dict[str, Any]) -> str:
    lines = [
        "# Localens Benchmark Report",
        "",
        f"- Timestamp: `{result['timestamp']}`",
        f"- Base URL: `{result['base_url']}`",
        f"- Host: `{result['environment']['host']}`",
        f"- Platform: `{result['environment']['platform']}`",
        f"- Python: `{result['environment']['python']}`",
        f"- Health: `{json.dumps(result.get('health', {}), sort_keys=True)}`",
        f"- Stats: `{json.dumps(result.get('stats', {}), sort_keys=True)}`",
        "",
    ]

    if result.get("error"):
        error = result["error"]
        lines.extend(
            [
                "## Error",
                "",
                f"- Type: `{error.get('type')}`",
                f"- Message: `{error.get('message')}`",
                "",
            ]
        )

    if result.get("index"):
        index = result["index"]
        job = index["job"]
        lines.extend(
            [
                "## Indexing",
                "",
                f"- Path count: `{len(index['paths'])}`",
                f"- Path preview: `{fmt_path_preview(index['paths'])}`",
                f"- Full reindex: `{index['full']}`",
                f"- Min index files: `{index.get('min_index_files', 0)}`",
                f"- Max index files: `{index.get('max_index_files', 0)}`",
                f"- Confirm large: `{index.get('confirm_large', False)}`",
                f"- State: `{job.get('state')}`",
                f"- Processed: `{job.get('processed')}/{job.get('total')}`",
                f"- Failed: `{job.get('failed')}`",
                f"- Wall time: `{index['wall_seconds']:.2f}s`",
                f"- Throughput: `{fmt_float(index.get('processed_per_second'), ' files/s')}`",
                "",
            ]
        )

    if result.get("scan"):
        scan = result["scan"]
        lines.extend(
            [
                "## Scan",
                "",
                f"- Input paths: `{', '.join(scan['input_paths'])}`",
                f"- Eligible files: `{scan['eligible_files']}`",
                f"- Eligible size: `{scan['eligible_size_bytes'] / (1024 * 1024):.2f} MiB`",
                f"- Eligible by modality: `{json.dumps(scan['eligible_by_modality'], sort_keys=True)}`",
                f"- Min index files: `{scan['min_index_files']}`",
                f"- Max index files: `{scan['max_index_files']}`",
                f"- Truncated: `{scan.get('truncated', False)}`",
                f"- Selected files: `{scan['selected_files']}`",
                f"- Selected size: `{scan['selected_size_bytes'] / (1024 * 1024):.2f} MiB`",
                f"- Selected by modality: `{json.dumps(scan['selected_by_modality'], sort_keys=True)}`",
                "",
            ]
        )

    if result.get("warmup"):
        warm = result["warmup"]
        lines.extend(
            [
                "## Warmup",
                "",
                f"- Requests: `{warm['requests']}`",
                f"- OK: `{warm['ok']}`",
                f"- p95 latency: `{fmt_ms(warm['latency_ms']['p95'])} ms`",
                "",
            ]
        )

    if result.get("load"):
        lines.extend(
            [
                "## Search Load",
                "",
                "| Concurrency | Requests | OK | Error % | RPS | Client p50 | Client p95 | Client p99 | Server p95 | Queue gap p95 |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in result["load"]:
            summary = row["summary"]
            latency = summary["latency_ms"]
            server = summary["server_took_ms"]
            gap = None
            if latency["p95"] is not None and server["p95"] is not None:
                gap = latency["p95"] - server["p95"]
            lines.append(
                "| "
                f"{row['concurrency']} | "
                f"{summary['requests']} | "
                f"{summary['ok']} | "
                f"{summary['error_rate'] * 100:.2f} | "
                f"{summary['throughput_rps']:.2f} | "
                f"{fmt_ms(latency['median'])} ms | "
                f"{fmt_ms(latency['p95'])} ms | "
                f"{fmt_ms(latency['p99'])} ms | "
                f"{fmt_ms(server['p95'])} ms | "
                f"{fmt_ms(gap)} ms |"
            )
        lines.append("")

    resources = result.get("resources")
    if resources:
        lines.extend(
            [
                "## Resources",
                "",
                f"- Samples: `{resources['sample_count']}`",
                f"- Sampled PID(s): `{', '.join(str(p) for p in resources.get('sampled_pids', [])) or 'n/a'}`",
                f"- CPU mean/max: `{fmt_float(resources['cpu_percent']['mean'], '%')}` / `{fmt_float(resources['cpu_percent']['max'], '%')}`",
                f"- RSS mean/max: `{fmt_float(resources['rss_mb']['mean'], ' MiB')}` / `{fmt_float(resources['rss_mb']['max'], ' MiB')}`",
                f"- GPU memory mean/max: `{fmt_float(resources['gpu_used_mb']['mean'], ' MiB')}` / `{fmt_float(resources['gpu_used_mb']['max'], ' MiB')}`",
                f"- GPU util mean/max: `{fmt_float(resources['gpu_util_percent']['mean'], '%')}` / `{fmt_float(resources['gpu_util_percent']['max'], '%')}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Notes",
            "",
            "- `Client` latency is measured by the benchmark process over HTTP.",
            "- `Server` latency is the API response `took_ms` field from Localens.",
            "- `Queue gap p95` is client p95 minus server p95; a rising gap under higher concurrency usually means requests are waiting behind model/vector-search work.",
            "",
        ]
    )
    return "\n".join(lines)


async def get_json(base_url: str, token: str, path: str) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=30.0, headers=headers(token)) as client:
        resp = await client.get(f"{base_url}{path}")
        resp.raise_for_status()
        return resp.json()


async def main_async() -> int:
    args = parse_args()
    levels = parse_levels(args.concurrency)
    modalities = [m.strip() for m in args.modalities.split(",") if m.strip()]
    output_dir = Path(args.output_dir)

    index_paths, scan_result = prepare_index_paths(
        args.config,
        args.index_path,
        args.min_index_files,
        args.max_index_files,
        scan=args.scan_only,
    )

    if args.scan_only:
        result = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "base_url": args.base_url,
            "config": args.config,
            "environment": {
                "host": platform.node(),
                "platform": platform.platform(),
                "python": sys.version.split()[0],
            },
            "health": None,
            "stats": None,
            "index": None,
            "scan": scan_result,
            "warmup": None,
            "load": [],
            "resources": None,
            "server_log_tail": [],
        }
        json_path, md_path = write_reports(result, output_dir, args.label or "scan")
        print(f"wrote {json_path}")
        print(f"wrote {md_path}")
        return 0

    server_proc: subprocess.Popen[str] | None = None
    server_lines: list[str] = []
    log_task: asyncio.Task[None] | None = None
    resource_stop = asyncio.Event()
    resource_samples: list[ResourceSample] = []
    resource_task: asyncio.Task[None] | None = None
    health: dict[str, Any] | None = None
    stats: dict[str, Any] | None = None
    index_result: dict[str, Any] | None = None
    warm_summary: dict[str, Any] | None = None
    load_results: list[dict[str, Any]] = []

    try:
        if args.start_server:
            server_proc = start_server(args.config)
            log_task = asyncio.create_task(read_server_log(server_proc, server_lines))

        health = await wait_for_server(args.base_url, args.token, args.server_timeout)
        pid = server_proc.pid if server_proc else None
        resource_task = asyncio.create_task(
            sample_resources(pid, args.sample_interval, resource_stop, resource_samples)
        )

        index_result = await run_index(
            args.base_url,
            args.token,
            index_paths,
            args.index_full,
            args.min_index_files,
            args.max_index_files,
            args.index_confirm_large,
            args.index_timeout,
            args.poll_interval,
        )
        health = await get_json(args.base_url, args.token, "/health")
        stats = await get_json(args.base_url, args.token, "/stats")

        if not args.skip_load:
            warm_samples = await warmup(
                args.base_url,
                args.token,
                args.queries,
                modalities,
                args.top_k,
                args.min_score,
                args.group_by_file,
                args.warmup,
            )
            warm_summary = summarize_samples(warm_samples, sum(s.latency_ms for s in warm_samples))

            for level in levels:
                print(f"load concurrency={level}, requests={args.requests}")
                samples, wall_ms = await run_load_level(
                    args.base_url,
                    args.token,
                    args.queries,
                    modalities,
                    args.top_k,
                    args.min_score,
                    args.group_by_file,
                    args.requests,
                    level,
                )
                load_results.append(
                    {
                        "concurrency": level,
                        "summary": summarize_samples(samples, wall_ms),
                        "errors": [
                            {
                                "status_code": s.status_code,
                                "latency_ms": s.latency_ms,
                                "error": s.error,
                            }
                            for s in samples
                            if not s.ok
                        ][:20],
                    }
                )

        resource_stop.set()
        if resource_task:
            await resource_task

        result = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "base_url": args.base_url,
            "config": args.config,
            "environment": {
                "host": platform.node(),
                "platform": platform.platform(),
                "python": sys.version.split()[0],
            },
            "health": health,
            "stats": stats,
            "index": index_result,
            "scan": scan_result,
            "warmup": warm_summary,
            "load": load_results,
            "resources": summarize_resources(resource_samples),
            "server_log_tail": server_lines[-80:],
        }
        json_path, md_path = write_reports(result, output_dir, args.label)
        print(f"wrote {json_path}")
        print(f"wrote {md_path}")
        return 0
    except Exception as exc:  # noqa: BLE001 - failed benchmarks should still produce evidence
        resource_stop.set()
        if resource_task:
            await resource_task

        result = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "base_url": args.base_url,
            "config": args.config,
            "environment": {
                "host": platform.node(),
                "platform": platform.platform(),
                "python": sys.version.split()[0],
            },
            "health": health,
            "stats": stats,
            "index": index_result,
            "scan": scan_result,
            "warmup": warm_summary,
            "load": load_results,
            "resources": summarize_resources(resource_samples),
            "server_log_tail": server_lines[-80:],
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback_tail": traceback.format_exc().splitlines()[-60:],
            },
        }
        json_path, md_path = write_reports(result, output_dir, args.label)
        print(f"wrote {json_path}")
        print(f"wrote {md_path}")
        print(f"benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        resource_stop.set()
        if resource_task:
            await resource_task
        stop_server(server_proc)
        if log_task:
            try:
                await asyncio.wait_for(log_task, timeout=5)
            except asyncio.TimeoutError:
                log_task.cancel()


def main() -> int:
    try:
        return asyncio.run(main_async())
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
