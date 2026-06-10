from click.testing import CliRunner

from localens.cli import cli


def test_serve_uses_config_port_when_cli_port_omitted(monkeypatch, tmp_path):
    config_path = tmp_path / "localens.toml"
    config_path.write_text("[server]\nport = 8123\n", encoding="utf-8")
    seen = {}

    def fake_run_server(config):
        seen["port"] = config.server.port

    monkeypatch.setattr("localens.server.run_server", fake_run_server)

    result = CliRunner().invoke(cli, ["serve", "--config", str(config_path)])

    assert result.exit_code == 0
    assert seen["port"] == 8123


def test_serve_cli_port_overrides_config(monkeypatch, tmp_path):
    config_path = tmp_path / "localens.toml"
    config_path.write_text("[server]\nport = 8123\n", encoding="utf-8")
    seen = {}

    def fake_run_server(config):
        seen["port"] = config.server.port

    monkeypatch.setattr("localens.server.run_server", fake_run_server)

    result = CliRunner().invoke(cli, ["--port", "9001", "serve", "--config", str(config_path)])

    assert result.exit_code == 0
    assert seen["port"] == 9001


def test_scan_posts_bounds(monkeypatch):
    seen = {}

    def fake_post(ctx, path, body=None):
        seen["path"] = path
        seen["body"] = body
        return {
            "eligible_files": 2,
            "selected_files": 1,
            "total_size_bytes": 20,
            "selected_size_bytes": 10,
            "by_modality": {"text": 2},
            "selected_by_modality": {"text": 1},
            "path_preview": ["/tmp/a.txt"],
        }

    monkeypatch.setattr("localens.cli._post", fake_post)

    result = CliRunner().invoke(cli, ["scan", "/tmp", "--min-files", "1", "--max-files", "1"])

    assert result.exit_code == 0
    assert seen["path"] == "/index/scan"
    assert seen["body"] == {"min_files": 1, "max_files": 1, "paths": ["/tmp"]}
    assert "Eligible: 2" in result.output
    assert "Selected: 1" in result.output


def test_scan_displays_truncated_warning(monkeypatch):
    def fake_post(ctx, path, body=None):
        return {
            "eligible_files": 6,
            "selected_files": 5,
            "selected_size_bytes": 123,
            "selected_by_modality": {"text": 5},
            "path_preview": [],
            "truncated": True,
        }

    monkeypatch.setattr("localens.cli._post", fake_post)

    result = CliRunner().invoke(cli, ["scan", "/tmp", "--min-files", "5", "--max-files", "5"])

    assert result.exit_code == 0
    assert "Truncated" in result.output


def test_index_posts_guardrails_and_stops_when_done(monkeypatch):
    posts = []

    def fake_post(ctx, path, body=None):
        posts.append((path, body))
        return {"job_id": "job-1"}

    def fake_get(ctx, path):
        return {
            "job_id": "job-1",
            "state": "done",
            "phase": "done",
            "processed": 2,
            "total": 2,
            "scanned": 2,
            "failed": 0,
        }

    monkeypatch.setattr("localens.cli._post", fake_post)
    monkeypatch.setattr("localens.cli._get", fake_get)
    monkeypatch.setattr("localens.cli.time.sleep", lambda seconds: None)

    result = CliRunner().invoke(
        cli,
        ["index", "/tmp", "--full", "--min-files", "2", "--max-files", "2", "--confirm-large"],
    )

    assert result.exit_code == 0
    assert posts == [
        (
            "/index",
            {
                "full": True,
                "min_files": 2,
                "max_files": 2,
                "confirm_large": True,
                "paths": ["/tmp"],
            },
        )
    ]
    assert "Indexing complete" in result.output


def test_cancel_index_posts_cancel(monkeypatch):
    seen = {}

    def fake_post(ctx, path, body=None):
        seen["path"] = path
        seen["body"] = body
        return {"job_id": "job-1", "state": "running", "cancel_requested": True}

    monkeypatch.setattr("localens.cli._post", fake_post)

    result = CliRunner().invoke(cli, ["cancel-index", "job-1"])

    assert result.exit_code == 0
    assert seen["path"] == "/index/job-1/cancel"
    assert seen["body"] is None
    assert "Cancel requested" in result.output
