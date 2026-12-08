from __future__ import annotations

from pathlib import Path

import pytest
from conftest import make_config

from swarm_payload.config import ConfigError, load, parse

EXAMPLE = Path(__file__).resolve().parent.parent / "deploy" / "config.example.yaml"


def test_example_config_loads() -> None:
    cfg = load(EXAMPLE)
    assert cfg.camera.backend == "picamera2"
    assert cfg.camera.sensor_model == "imx477" and "ov9281" in cfg.camera.forbidden_models
    assert cfg.detector.backend == "hailo"
    assert cfg.reports.kind == "bearing_sighting.v1"


def test_defaults_are_local_and_front_camera() -> None:
    cfg = make_config()
    assert cfg.node.url.startswith("http://127.0.0.1")
    assert cfg.camera.mount.pitch_deg == 0.0 and cfg.camera.intrinsics.source == "node"


@pytest.mark.parametrize(
    ("section", "values", "message"),
    [
        ("camera", {"fsp": 10}, "unknown key"),
        ("camera", {"fps": 0}, "within"),
        ("camera", {"fps": True}, "number"),
        ("node", {"url": "http://192.168.10.5:5000"}, "loopback"),
        ("node", {"url": "https://127.0.0.1:5000"}, "loopback"),
        ("reports", {"kind": "target_sighting.v1"}, "one of"),
        ("reports", {"subjects": {"target": "Not A Subject"}}, "subjects match"),
        ("reports", {"ttl_s": 256}, "within"),
        ("camera", {"sensor_model": "ov9281"}, "never open"),
        ("camera", {"sensor_id": "/base/i2c@88000/imx477@1a", "sensor_model": "imx477"}, "not both"),
        ("camera", {"intrinsics": {"source": "config", "fx_px": 900}}, "needs"),
        ("camera", {"mount": {"pitch_deg": -120}}, "within"),
    ],
)
def test_invalid_values_are_refused(section: str, values: dict[str, object], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        make_config(**{section: values})


def test_subjects_are_required() -> None:
    with pytest.raises(ConfigError, match="subjects"):
        parse({"reports": {}})


def test_unknown_top_level_key_is_refused() -> None:
    with pytest.raises(ConfigError, match="unknown key"):
        parse({"reports": {"subjects": {"a": "b"}}, "extra": 1})


def test_too_large_or_invalid_yaml_is_refused(tmp_path: Path) -> None:
    big = tmp_path / "big.yaml"
    big.write_text("#" * 70_000)
    with pytest.raises(ConfigError, match="larger"):
        load(big)
    bad = tmp_path / "bad.yaml"
    bad.write_text("reports: [unclosed")
    with pytest.raises(ConfigError, match="YAML"):
        load(bad)


def test_a_repeated_key_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "dup.yaml"
    path.write_text("reports: {subjects: {target: red}}\ncamera: {fps: 10}\ncamera: {fps: 20}\n")
    with pytest.raises(ConfigError, match="duplicate key 'camera'"):
        load(path)
