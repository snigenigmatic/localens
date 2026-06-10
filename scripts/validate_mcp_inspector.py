"""Validate Localens through the official MCP Inspector CLI.

The default target is the lightweight stdio fixture used by tests. Pass
``--server-command`` and one or more ``--server-arg`` values to validate a real
``localens mcp --config ...`` command.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_EXPECTED_TOOLS = {
    "search_files",
    "search_by_file",
    "get_index_stats",
    "list_benchmark_reports",
}


def parse_key_value(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected KEY=VALUE")
    key, val = value.split("=", 1)
    if not key:
        raise argparse.ArgumentTypeError("environment variable name cannot be empty")
    return key, val


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MCP Inspector CLI against a Localens stdio server.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--npx",
        default=os.environ.get("NPX", "npx"),
        help="npx executable to use for @modelcontextprotocol/inspector",
    )
    parser.add_argument("--server-name", default="localens", help="Name inside generated mcpServers config")
    parser.add_argument(
        "--server-command",
        default=sys.executable,
        help="MCP server command. Defaults to the Python test fixture.",
    )
    parser.add_argument(
        "--server-arg",
        action="append",
        dest="server_arg",
        help="Argument passed to the MCP server command. Repeat for multiple args.",
    )
    parser.add_argument(
        "--server-args",
        dest="server_args",
        nargs=argparse.REMAINDER,
        default=None,
        help=(
            "All remaining values are passed to the MCP server command. "
            "Useful for server args that begin with '--'."
        ),
    )
    parser.add_argument(
        "--server-env",
        action="append",
        default=[],
        type=parse_key_value,
        help="Environment variable passed to the MCP server as KEY=VALUE. Repeatable.",
    )
    parser.add_argument("--query", default="agent note", help="Query used for search_files validation")
    parser.add_argument(
        "--expect-search-text",
        action="append",
        default=None,
        help=(
            "Text expected in the search_files Inspector output. Repeat for multiple "
            "expected fragments. Defaults to the lightweight fixture phrase."
        ),
    )
    parser.add_argument("--timeout", type=float, default=90.0, help="Per-Inspector-command timeout in seconds")
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write a JSON validation report",
    )
    parser.add_argument(
        "--keep-config",
        action="store_true",
        help="Keep the generated temporary Inspector config and include its path in output",
    )
    return parser.parse_args(argv)


def _default_server_args(args: argparse.Namespace) -> list[str]:
    if args.server_args is not None:
        return list(args.server_args)
    if args.server_arg is not None:
        return list(args.server_arg)
    return ["-m", "tests.mcp_stdio_fixture"]


def _inspector_config(args: argparse.Namespace) -> dict[str, Any]:
    server: dict[str, Any] = {
        "command": args.server_command,
        "args": _default_server_args(args),
    }
    if args.server_env:
        server["env"] = {key: value for key, value in args.server_env}
    return {"mcpServers": {args.server_name: server}}


def _inspector_base_command(args: argparse.Namespace, config_path: Path) -> list[str]:
    npx_path = shutil.which(args.npx) if os.path.basename(args.npx) == args.npx else args.npx
    if not npx_path or not Path(npx_path).exists():
        raise FileNotFoundError(
            f"npx executable not found: {args.npx!r}. Install Node.js/npm in this environment "
            "or pass --npx /absolute/path/to/npx."
        )
    return [
        npx_path,
        "-y",
        "@modelcontextprotocol/inspector",
        "--cli",
        "--config",
        str(config_path),
        "--server",
        args.server_name,
    ]


def _run_inspector(
    args: argparse.Namespace,
    config_path: Path,
    method: str,
    extra: list[str] | None = None,
) -> dict[str, Any]:
    cmd = _inspector_base_command(args, config_path) + ["--method", method]
    if extra:
        cmd.extend(extra)

    proc = subprocess.run(
        cmd,
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=args.timeout,
        check=False,
    )
    return {
        "command": cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def _assert_success(step: str, result: dict[str, Any]) -> None:
    if result["returncode"] != 0:
        raise RuntimeError(
            f"MCP Inspector step {step!r} failed with exit code {result['returncode']}.\n"
            f"stdout:\n{result['stdout']}\n"
            f"stderr:\n{result['stderr']}"
        )


def _assert_contains(step: str, result: dict[str, Any], expected: set[str]) -> None:
    combined = f"{result['stdout']}\n{result['stderr']}"
    missing = sorted(item for item in expected if item not in combined)
    if missing:
        raise RuntimeError(
            f"MCP Inspector step {step!r} did not mention expected values: {missing}.\n"
            f"stdout:\n{result['stdout']}\n"
            f"stderr:\n{result['stderr']}"
        )


def run_validation(args: argparse.Namespace) -> dict[str, Any]:
    config = _inspector_config(args)
    temp_dir_obj = None
    if args.keep_config:
        config_path = Path.cwd() / "benchmarks" / "mcp-inspector.localens.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        temp_dir_obj = tempfile.TemporaryDirectory(prefix="localens-mcp-inspector-")
        config_path = Path(temp_dir_obj.name) / "mcp.json"

    try:
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        steps: dict[str, Any] = {}

        tools = _run_inspector(args, config_path, "tools/list")
        _assert_success("tools/list", tools)
        _assert_contains("tools/list", tools, DEFAULT_EXPECTED_TOOLS)
        steps["tools/list"] = tools

        search = _run_inspector(
            args,
            config_path,
            "tools/call",
            ["--tool-name", "search_files", "--tool-arg", f"query={args.query}"],
        )
        _assert_success("search_files", search)
        expected_search_text = set(args.expect_search_text or ["agent-ready"])
        _assert_contains("search_files", search, expected_search_text)
        steps["search_files"] = search

        stats = _run_inspector(
            args,
            config_path,
            "tools/call",
            ["--tool-name", "get_index_stats"],
        )
        _assert_success("get_index_stats", stats)
        _assert_contains("get_index_stats", stats, {"total_docs", "failure_count"})
        steps["get_index_stats"] = stats

        report = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "server_name": args.server_name,
            "server": config["mcpServers"][args.server_name],
            "config_path": str(config_path) if args.keep_config else None,
            "inspector_package": "@modelcontextprotocol/inspector",
            "steps": steps,
            "status": "ok",
        }
        return report
    finally:
        if temp_dir_obj is not None:
            temp_dir_obj.cleanup()


def _write_report(path: str, report: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()
    try:
        report = run_validation(args)
    except Exception as exc:  # noqa: BLE001 - operator script should print actionable failures
        if args.output:
            _write_report(args.output, {
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "inspector_package": "@modelcontextprotocol/inspector",
                "status": "error",
                "error": str(exc),
            })
            print(f"wrote {args.output}", file=sys.stderr)
        print(f"mcp inspector validation failed: {exc}", file=sys.stderr)
        return 1

    if args.output:
        _write_report(args.output, report)
        print(f"wrote {args.output}")
    print("MCP Inspector validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
