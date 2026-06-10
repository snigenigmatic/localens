from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


def _load_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "validate_mcp_inspector.py"
    spec = importlib.util.spec_from_file_location("localens_validate_mcp_inspector", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_default_config_targets_stdio_fixture():
    module = _load_module()
    args = module.parse_args([])

    config = module._inspector_config(args)

    assert config["mcpServers"]["localens"]["command"] == sys.executable
    assert config["mcpServers"]["localens"]["args"] == ["-m", "tests.mcp_stdio_fixture"]


def test_custom_config_preserves_command_args_and_env():
    module = _load_module()
    args = module.parse_args([
        "--server-command",
        "/tmp/localens",
        "--server-env",
        "LOCALENS_BENCHMARK_DIR=/tmp/reports",
        "--server-args",
        "mcp",
        "--config",
        "/tmp/localens.toml",
    ])

    config = module._inspector_config(args)

    assert config == {
        "mcpServers": {
            "localens": {
                "command": "/tmp/localens",
                "args": ["mcp", "--config", "/tmp/localens.toml"],
                "env": {"LOCALENS_BENCHMARK_DIR": "/tmp/reports"},
            }
        }
    }


def test_repeated_server_arg_still_works_for_simple_values():
    module = _load_module()
    args = module.parse_args([
        "--server-command",
        "/tmp/localens",
        "--server-arg",
        "mcp",
        "--server-arg",
        "/tmp/localens.toml",
    ])

    config = module._inspector_config(args)

    assert config == {
        "mcpServers": {
            "localens": {
                "command": "/tmp/localens",
                "args": ["mcp", "/tmp/localens.toml"],
            }
        }
    }


def test_validation_runs_expected_inspector_steps(monkeypatch, tmp_path):
    module = _load_module()
    commands = []

    class FakeCompleted:
        returncode = 0
        stdout = json.dumps({
            "tools": [
                {"name": "search_files"},
                {"name": "search_by_file"},
                {"name": "get_index_stats"},
                {"name": "list_benchmark_reports"},
            ],
            "content": "agent-ready total_docs failure_count",
        })
        stderr = ""

    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        return FakeCompleted()

    monkeypatch.setattr(module.shutil, "which", lambda name: sys.executable)
    monkeypatch.setattr(module.subprocess, "run", fake_run)
    args = module.parse_args(["--output", str(tmp_path / "report.json")])

    report = module.run_validation(args)

    assert report["status"] == "ok"
    assert [cmd[-1] for cmd in commands if "--method" in cmd] == [
        "tools/list",
        "query=agent note",
        "get_index_stats",
    ]
    assert any("--tool-name" in cmd and "search_files" in cmd for cmd in commands)
    assert any("--tool-name" in cmd and "get_index_stats" in cmd for cmd in commands)


def test_custom_expected_search_text(monkeypatch):
    module = _load_module()

    class FakeCompleted:
        returncode = 0
        stdout = json.dumps({
            "tools": [
                {"name": "search_files"},
                {"name": "search_by_file"},
                {"name": "get_index_stats"},
                {"name": "list_benchmark_reports"},
            ],
            "content": "custom-real-index total_docs failure_count",
        })
        stderr = ""

    monkeypatch.setattr(module.shutil, "which", lambda name: sys.executable)
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: FakeCompleted())
    args = module.parse_args(["--expect-search-text", "custom-real-index"])

    assert module.run_validation(args)["status"] == "ok"


def test_missing_npx_is_actionable(monkeypatch, tmp_path):
    module = _load_module()
    monkeypatch.setattr(module.shutil, "which", lambda name: None)
    args = module.parse_args([])

    with pytest.raises(FileNotFoundError, match="Install Node.js/npm"):
        module._inspector_base_command(args, tmp_path / "mcp.json")
