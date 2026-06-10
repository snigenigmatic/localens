#!/usr/bin/env python3
"""Compare two Localens benchmark JSON reports."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two Localens benchmark JSON reports.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("baseline", help="Baseline benchmark JSON report")
    parser.add_argument("candidate", help="Candidate benchmark JSON report")
    parser.add_argument("--baseline-label", default="baseline")
    parser.add_argument("--candidate-label", default="candidate")
    parser.add_argument("--output-dir", default="benchmarks")
    parser.add_argument("--label", default="", help="Suffix for generated comparison files")
    return parser.parse_args()


def load_report(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def nested(data: dict[str, Any], *keys: str) -> Any:
    current: Any = data
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def percent_change(candidate: float | None, baseline: float | None) -> float | None:
    if candidate is None or baseline in (None, 0):
        return None
    return ((candidate - baseline) / baseline) * 100.0


def delta(candidate: float | None, baseline: float | None) -> float | None:
    if candidate is None or baseline is None:
        return None
    return candidate - baseline


def fmt(value: float | None, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value:.2f}{suffix}"


def latest_load_by_concurrency(report: dict[str, Any]) -> dict[int, dict[str, Any]]:
    rows = {}
    for entry in report.get("load") or []:
        if not isinstance(entry, dict):
            continue
        concurrency = entry.get("concurrency")
        if isinstance(concurrency, int):
            rows[concurrency] = entry.get("summary") or {}
    return rows


def report_summary(report: dict[str, Any], label: str, path: str | Path) -> dict[str, Any]:
    index = report.get("index") or {}
    job = index.get("job") or {}
    resources = report.get("resources") or {}
    return {
        "label": label,
        "file": str(path),
        "timestamp": report.get("timestamp"),
        "config": report.get("config"),
        "index": {
            "state": job.get("state"),
            "processed": job.get("processed"),
            "total": job.get("total"),
            "failed": job.get("failed"),
            "wall_seconds": number(index.get("wall_seconds")),
            "throughput_files_s": number(index.get("processed_per_second")),
            "min_index_files": index.get("min_index_files"),
            "max_index_files": index.get("max_index_files"),
        },
        "resources": {
            "cpu_mean_percent": number(nested(resources, "cpu_percent", "mean")),
            "cpu_max_percent": number(nested(resources, "cpu_percent", "max")),
            "rss_mean_mb": number(nested(resources, "rss_mb", "mean")),
            "rss_max_mb": number(nested(resources, "rss_mb", "max")),
            "gpu_util_mean_percent": number(nested(resources, "gpu_util_percent", "mean")),
            "gpu_util_max_percent": number(nested(resources, "gpu_util_percent", "max")),
            "gpu_mem_mean_mb": number(nested(resources, "gpu_used_mb", "mean")),
            "gpu_mem_max_mb": number(nested(resources, "gpu_used_mb", "max")),
        },
    }


def compare_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    baseline_label: str,
    candidate_label: str,
    baseline_path: str | Path,
    candidate_path: str | Path,
) -> dict[str, Any]:
    base = report_summary(baseline, baseline_label, baseline_path)
    cand = report_summary(candidate, candidate_label, candidate_path)

    base_index = base["index"]
    cand_index = cand["index"]
    base_resources = base["resources"]
    cand_resources = cand["resources"]

    load = []
    base_load = latest_load_by_concurrency(baseline)
    cand_load = latest_load_by_concurrency(candidate)
    for concurrency in sorted(set(base_load) | set(cand_load)):
        base_row = base_load.get(concurrency) or {}
        cand_row = cand_load.get(concurrency) or {}
        base_p95 = number(nested(base_row, "latency_ms", "p95"))
        cand_p95 = number(nested(cand_row, "latency_ms", "p95"))
        base_rps = number(base_row.get("throughput_rps"))
        cand_rps = number(cand_row.get("throughput_rps"))
        load.append({
            "concurrency": concurrency,
            "baseline_client_p95_ms": base_p95,
            "candidate_client_p95_ms": cand_p95,
            "client_p95_delta_ms": delta(cand_p95, base_p95),
            "baseline_rps": base_rps,
            "candidate_rps": cand_rps,
            "rps_change_percent": percent_change(cand_rps, base_rps),
        })

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "baseline": base,
        "candidate": cand,
        "index_comparison": {
            "wall_seconds_delta": delta(cand_index["wall_seconds"], base_index["wall_seconds"]),
            "wall_seconds_change_percent": percent_change(cand_index["wall_seconds"], base_index["wall_seconds"]),
            "throughput_files_s_delta": delta(cand_index["throughput_files_s"], base_index["throughput_files_s"]),
            "throughput_change_percent": percent_change(cand_index["throughput_files_s"], base_index["throughput_files_s"]),
            "failed_delta": delta(number(cand_index["failed"]), number(base_index["failed"])),
        },
        "resource_comparison": {
            "rss_max_mb_delta": delta(cand_resources["rss_max_mb"], base_resources["rss_max_mb"]),
            "rss_max_change_percent": percent_change(cand_resources["rss_max_mb"], base_resources["rss_max_mb"]),
            "gpu_util_mean_delta": delta(
                cand_resources["gpu_util_mean_percent"],
                base_resources["gpu_util_mean_percent"],
            ),
            "cpu_mean_delta": delta(cand_resources["cpu_mean_percent"], base_resources["cpu_mean_percent"]),
        },
        "load_comparison": load,
    }


def markdown_report(comparison: dict[str, Any]) -> str:
    base = comparison["baseline"]
    cand = comparison["candidate"]
    idx = comparison["index_comparison"]
    res = comparison["resource_comparison"]
    lines = [
        "# Localens Benchmark Comparison",
        "",
        f"- Timestamp: `{comparison['timestamp']}`",
        f"- Baseline: `{base['label']}` (`{base['file']}`)",
        f"- Candidate: `{cand['label']}` (`{cand['file']}`)",
        "",
        "## Indexing",
        "",
        "| Metric | Baseline | Candidate | Delta | Change |",
        "|---|---:|---:|---:|---:|",
        (
            f"| Wall time | {fmt(base['index']['wall_seconds'], 's')} | "
            f"{fmt(cand['index']['wall_seconds'], 's')} | "
            f"{fmt(idx['wall_seconds_delta'], 's')} | "
            f"{fmt(idx['wall_seconds_change_percent'], '%')} |"
        ),
        (
            f"| Throughput | {fmt(base['index']['throughput_files_s'], ' files/s')} | "
            f"{fmt(cand['index']['throughput_files_s'], ' files/s')} | "
            f"{fmt(idx['throughput_files_s_delta'], ' files/s')} | "
            f"{fmt(idx['throughput_change_percent'], '%')} |"
        ),
        (
            f"| Failed files | {base['index']['failed']} | "
            f"{cand['index']['failed']} | {fmt(idx['failed_delta'])} | n/a |"
        ),
        "",
        "## Resources",
        "",
        "| Metric | Baseline | Candidate | Delta | Change |",
        "|---|---:|---:|---:|---:|",
        (
            f"| RSS max | {fmt(base['resources']['rss_max_mb'], ' MiB')} | "
            f"{fmt(cand['resources']['rss_max_mb'], ' MiB')} | "
            f"{fmt(res['rss_max_mb_delta'], ' MiB')} | "
            f"{fmt(res['rss_max_change_percent'], '%')} |"
        ),
        (
            f"| GPU util mean | {fmt(base['resources']['gpu_util_mean_percent'], '%')} | "
            f"{fmt(cand['resources']['gpu_util_mean_percent'], '%')} | "
            f"{fmt(res['gpu_util_mean_delta'], '%')} | n/a |"
        ),
        (
            f"| CPU mean | {fmt(base['resources']['cpu_mean_percent'], '%')} | "
            f"{fmt(cand['resources']['cpu_mean_percent'], '%')} | "
            f"{fmt(res['cpu_mean_delta'], '%')} | n/a |"
        ),
        "",
    ]

    if comparison["load_comparison"]:
        lines.extend([
            "## Search Load",
            "",
            "| Concurrency | Baseline p95 | Candidate p95 | p95 delta | Baseline RPS | Candidate RPS | RPS change |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in comparison["load_comparison"]:
            lines.append(
                f"| {row['concurrency']} | "
                f"{fmt(row['baseline_client_p95_ms'], ' ms')} | "
                f"{fmt(row['candidate_client_p95_ms'], ' ms')} | "
                f"{fmt(row['client_p95_delta_ms'], ' ms')} | "
                f"{fmt(row['baseline_rps'])} | "
                f"{fmt(row['candidate_rps'])} | "
                f"{fmt(row['rps_change_percent'], '%')} |"
            )
        lines.append("")
    return "\n".join(lines)


def write_comparison(comparison: dict[str, Any], output_dir: Path, label: str) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = f"-{label}" if label else ""
    json_path = output_dir / f"benchmark-comparison-{stamp}{suffix}.json"
    md_path = output_dir / f"benchmark-comparison-{stamp}{suffix}.md"
    json_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    md_path.write_text(markdown_report(comparison), encoding="utf-8")
    return json_path, md_path


def main() -> int:
    args = parse_args()
    comparison = compare_reports(
        load_report(args.baseline),
        load_report(args.candidate),
        args.baseline_label,
        args.candidate_label,
        args.baseline,
        args.candidate,
    )
    json_path, md_path = write_comparison(comparison, Path(args.output_dir), args.label)
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
