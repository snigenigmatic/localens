from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_compare_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "compare_benchmarks.py"
    spec = importlib.util.spec_from_file_location("localens_compare_benchmarks", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _report(wall_seconds, throughput, rss_max, gpu_mean, cpu_mean, p95=100.0, rps=5.0):
    return {
        "timestamp": "2026-06-10T00:00:00+00:00",
        "config": "config.toml",
        "index": {
            "job": {
                "state": "done",
                "processed": 100,
                "total": 100,
                "failed": 0,
            },
            "wall_seconds": wall_seconds,
            "processed_per_second": throughput,
            "min_index_files": 100,
            "max_index_files": 100,
        },
        "resources": {
            "rss_mb": {"max": rss_max},
            "gpu_util_percent": {"mean": gpu_mean},
            "cpu_percent": {"mean": cpu_mean},
        },
        "load": [
            {
                "concurrency": 2,
                "summary": {
                    "latency_ms": {"p95": p95},
                    "throughput_rps": rps,
                },
            }
        ],
    }


def test_compare_reports_computes_index_resource_and_load_changes():
    compare = _load_compare_module()

    result = compare.compare_reports(
        _report(40.0, 2.5, 4000.0, 50.0, 90.0, p95=200.0, rps=6.0),
        _report(30.0, 3.0, 4400.0, 70.0, 100.0, p95=180.0, rps=7.5),
        "serial",
        "threaded",
        "serial.json",
        "threaded.json",
    )

    assert result["index_comparison"]["wall_seconds_delta"] == -10.0
    assert result["index_comparison"]["wall_seconds_change_percent"] == -25.0
    assert result["index_comparison"]["throughput_files_s_delta"] == 0.5
    assert result["index_comparison"]["throughput_change_percent"] == 20.0
    assert result["resource_comparison"]["rss_max_mb_delta"] == 400.0
    assert result["resource_comparison"]["gpu_util_mean_delta"] == 20.0
    assert result["load_comparison"][0]["client_p95_delta_ms"] == -20.0
    assert result["load_comparison"][0]["rps_change_percent"] == 25.0


def test_markdown_report_includes_core_sections():
    compare = _load_compare_module()
    result = compare.compare_reports(
        _report(40.0, 2.5, 4000.0, 50.0, 90.0),
        _report(30.0, 3.0, 4400.0, 70.0, 100.0),
        "serial",
        "threaded",
        "serial.json",
        "threaded.json",
    )

    md = compare.markdown_report(result)

    assert "# Localens Benchmark Comparison" in md
    assert "## Indexing" in md
    assert "## Resources" in md
    assert "## Search Load" in md
    assert "serial.json" in md
    assert "threaded.json" in md
