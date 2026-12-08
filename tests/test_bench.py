"""The benchmark measures the real pipeline and never passes on nothing: a run without frames (no
camera) or without inference (no accelerator) is a FAIL with the reason (docs/bench-pi.md)."""

from __future__ import annotations

from conftest import make_config

from swarm_payload import bench
from swarm_payload.config import parse


def test_a_synthetic_run_measures_every_stage_and_passes() -> None:
    result = bench.run(parse(bench.default_config_data(30.0, 320, 240)), 3.0)
    assert result["verdict"] == "PASS", result["failures"]
    assert result["frames"]["read"] >= 80 and result["latency_ms"]["capture_to_accepted"]["n"] >= 1
    assert result["clean_shutdown"] and "detector_overhead_ms" in result["status_metrics"]
    assert "rss" in bench.table(result)


def test_a_run_without_a_camera_fails_and_says_why() -> None:
    cfg = make_config(camera={"backend": "picamera2", "sensor_model": "imx477"})  # no picamera2 here
    result = bench.run(cfg, 2.0)
    assert result["verdict"] == "FAIL"
    assert any("no frames" in f for f in result["failures"]), result["failures"]
