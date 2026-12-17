"""Every command-line script imports and prints its help."""

import os
import subprocess
import sys

import pytest

SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
SCRIPTS = sorted(name for name in os.listdir(SCRIPTS_DIR) if name.endswith(".py"))


@pytest.mark.parametrize("script", SCRIPTS)
def test_help(script):
    result = subprocess.run(
        [sys.executable, os.path.join(SCRIPTS_DIR, script), "--help"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
