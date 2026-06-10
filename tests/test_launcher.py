import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "bin" / "localens"


def test_launcher_is_executable():
    assert LAUNCHER.exists()
    assert os.access(LAUNCHER, os.X_OK)


def test_launcher_help_runs():
    result = subprocess.run(
        [str(LAUNCHER), "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0
    assert "Usage: localens" in result.stdout
