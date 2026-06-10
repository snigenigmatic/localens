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


Localens benchmark copy
copy_index: 107
source_path: /home/kaustubh/localens/tests/test_cli.py
