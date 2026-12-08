"""The swarm repo's app conformance check (13 rules: retries, back-off, clock step, FC reboot, node
restart, stream resume, SIGTERM) run on the real entry point as a separate process. About 70 s."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("swarm.apps.appcheck", reason="swarm repo (integ/api-v2-next) not importable")

HERE = Path(__file__).resolve().parent


def test_the_app_passes_every_appcheck_rule(tmp_path: Path) -> None:
    report = tmp_path / "appcheck.json"
    command = [sys.executable, "-m", "swarm.apps.appcheck", "--app", "payload", "--subject", "landing_pad.v1:red",
               "--camera-id", "front", "--camera-pitch", "0", "--log", str(tmp_path / "app.log"),
               "--report", str(report), "--", sys.executable, str(HERE / "appcheck_launch.py"), "{url}", "{token_file}"]
    done = subprocess.run(command, check=False, cwd=tmp_path, env=os.environ.copy(), capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "FAIL" not in done.stdout and json.loads(report.read_text()), done.stdout
