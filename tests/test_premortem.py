"""Pre-mortem fixes: a camera missing at boot, the Pi's temperature and supply in readiness."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from conftest import ScriptedNode, make_config
from fake_picamera2 import FakePicamera2

import swarm_payload.__main__ as entry
from swarm_payload import thermal
from swarm_payload.app import App
from swarm_payload.cameras import Picamera2Source
from swarm_payload.coco import COCO, STOCK_HEF
from swarm_payload.config import ConfigError, load
from swarm_payload.detectors import MockDetector

IMX477 = {"Model": "imx477", "Id": "/base/imx477@1a", "Num": 0}


def wait_for(predicate: Any, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def write_config(tmp_path: Path, **camera: Any) -> Path:
    token = tmp_path / "token"
    token.write_text("t\n")
    token.chmod(0o640)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "node": {"url": "http://127.0.0.1:9", "token_file": str(token)},
        "camera": {"backend": "picamera2", "camera_id": "front", "sensor_model": "imx477", **camera},
        "detector": {"backend": "mock"}, "reports": {"subjects": {"target": "red"}}, "status": {"path": None}}))
    return path


def test_a_camera_missing_at_boot_does_not_stop_the_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exit 2 is never restarted by systemd (RestartPreventExitStatus=2): the old start-up check made a
    camera late at boot a flight without detection."""
    ran: list[bool] = []

    class StubApp:
        def __init__(self, cfg: Any, token: str) -> None:
            self.threads: dict[str, Any] = {}
            self.stop = type("E", (), {"set": lambda self: None})()

        def run(self) -> bool:
            ran.append(True)
            return True  # a clean stop

    monkeypatch.setattr(entry, "camera_infos", lambda: [])
    monkeypatch.setattr(entry, "App", StubApp)
    assert entry.main(["--config", str(write_config(tmp_path))]) == 0
    assert ran == [True]
    assert entry.main(["--config", str(write_config(tmp_path)), "--check"]) == 0


def test_without_picamera2_installed_the_service_still_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing() -> list[dict[str, Any]]:
        raise ImportError("No module named 'picamera2'")

    monkeypatch.setattr(entry, "camera_infos", missing)
    assert entry.main(["--config", str(write_config(tmp_path))]) == 2


def test_a_camera_attached_after_start_is_found_and_detection_recovers_without_a_restart(node: ScriptedNode) -> None:
    present: list[dict[str, Any]] = []
    cfg = make_config(node={"url": node.url},
                      camera={"backend": "picamera2", "sensor_model": "imx477", "width": 96, "height": 64, "fps": 20})
    cams: list[FakePicamera2] = []

    def factory(num: int) -> FakePicamera2:
        # A picture, not a blank frame: a blank one is a blind camera (streamhealth.py) and gives no sighting.
        cams.append(FakePicamera2(num, fps=20, image=lambda seq, w, h: np.random.default_rng(seq).integers(
            0, 256, (h, w, 3), np.uint8)))
        return cams[-1]

    source = Picamera2Source(cfg.camera, factory=factory, infos=lambda: [dict(i) for i in present])
    app = App(cfg, token="t", source=source, detector=MockDetector(cfg.detector))
    app.start()
    try:
        assert wait_for(lambda: app.health.counters["camera-open-failed"] >= 2)
        snap = app.supervise_once()
        assert not snap["ready"] and "camera" in snap["reasons"]
        assert app.health.counters["frames"] == 0
        present.append(IMX477)  # the camera appears (late enumeration, reseated cable)
        assert wait_for(lambda: app.health.counters["accepted"] >= 1, timeout_s=20)
        assert "camera" not in app.supervise_once()["reasons"]
    finally:
        assert app.shutdown()
    assert all(c.live_requests() == 0 for c in cams)


def sysfs(root: Path, temp_milli: str | None, alarm: str | None) -> Path:
    zone = root / "class" / "thermal" / "thermal_zone0"
    zone.mkdir(parents=True, exist_ok=True)
    (zone / "type").write_text("cpu-thermal\n")
    if temp_milli is not None:
        (zone / "temp").write_text(temp_milli + "\n")
    other = root / "class" / "thermal" / "thermal_zone1"  # a second zone that must not be taken
    other.mkdir(exist_ok=True)
    (other / "type").write_text("rp1_adc\n")
    (other / "temp").write_text("99000\n")
    hw = root / "class" / "hwmon" / "hwmon2"
    hw.mkdir(parents=True, exist_ok=True)
    (hw / "name").write_text("rpi_volt\n")
    if alarm is not None:
        (hw / "in0_lcrit_alarm").write_text(alarm + "\n")
    return root


def test_the_soc_temperature_and_undervoltage_come_from_the_kernels_files(tmp_path: Path) -> None:
    assert thermal.read(sysfs(tmp_path, "61234", "0")) == thermal.Thermal(61.234, False)
    assert thermal.read(sysfs(tmp_path, "81000", "1")) == thermal.Thermal(81.0, True)
    assert thermal.read(tmp_path / "nothing") == thermal.Thermal(None, None)  # not a Pi: unknown, not ok
    assert thermal.read(sysfs(tmp_path / "g", "garbage", "2")) == thermal.Thermal(None, None)


def test_heat_and_undervoltage_degrade_readiness_and_recover(node: ScriptedNode, tmp_path: Path) -> None:
    root = sysfs(tmp_path, "55000", "0")
    cfg = make_config(node={"url": node.url})
    app = App(cfg, token="t", detector=MockDetector(cfg.detector), sys_root=root)
    app.start()
    try:
        assert wait_for(lambda: app.supervise_once()["ready"])
        assert app.status()["thermal"] == {"soc_temp_c": 55.0, "undervoltage": False}
        sysfs(root, "80500", "1")
        snap = app.supervise_once()
        assert not snap["ready"] and {"thermal:hot", "power:undervoltage"} <= set(snap["reasons"])
        sysfs(root, "70000", "0")
        assert wait_for(lambda: app.supervise_once()["ready"])
    finally:
        assert app.shutdown()


DEPLOY = Path(__file__).resolve().parent.parent / "deploy"


def test_the_example_maps_no_coco_class_to_a_pad_and_names_no_stock_model() -> None:
    cfg = load(DEPLOY / "config.example.yaml")
    assert not set(cfg.reports.subjects) & set(COCO), cfg.reports.subjects
    assert cfg.detector.hailo.hef != STOCK_HEF


@pytest.mark.parametrize("change, match", [
    ({"detector": {"backend": "hailo", "hailo": {"hef": "/usr/share/hailo-models/yolov8s_h8.hef"}}}, "stock COCO"),
    ({"detector": {"backend": "hailo"}}, "stock COCO"),  # the default hef is the stock model
    ({"detector": {"backend": "hailo", "hailo": {"hef": "/opt/models/x/yolov8s_h8.hef"}}}, "stock COCO"),
    ({"detector": {"backend": "hailo", "hailo": {"hef": "/opt/m/best.hef", "labels": list(COCO)}},
      "reports": {"subjects": {"person": "red"}}}, "80 COCO classes"),
])
def test_the_stock_model_or_a_coco_mapping_is_refused_on_a_drone(change: dict[str, Any], match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        make_config(**change)


def test_a_partner_model_with_classes_named_like_cocos_is_accepted() -> None:
    """A partner's own model may call its classes person or car: only the stock model is refused."""
    cfg = make_config(detector={"backend": "hailo", "hailo": {"hef": "/opt/m/best.hef", "labels": ["person", "car"]}},
                      reports={"subjects": {"person": "red", "car": "blue"}})
    assert cfg.detector.hailo.labels == ("person", "car") and not cfg.detector.hailo.allow_stock_model


def test_a_bench_may_run_the_stock_model_when_it_says_so() -> None:
    cfg = make_config(detector={"backend": "hailo", "hailo": {"allow_stock_model": True}},
                      reports={"subjects": {"person": "red"}})
    assert cfg.detector.hailo.allow_stock_model


def test_the_targets_demo_refuses_until_its_placeholders_are_filled(tmp_path: Path) -> None:
    template = (DEPLOY / "config.targets_rgb_640.yaml").read_text()
    with pytest.raises(ConfigError, match="hef_sha256"):
        load(DEPLOY / "config.targets_rgb_640.yaml")
    filled = tmp_path / "c.yaml"
    filled.write_text(template.replace("<sha256sum of the .hef: 64 hex digits>", "a" * 64))
    cfg = load(filled)
    assert cfg.detector.hailo.hef_sha256 == "a" * 64 and set(cfg.reports.subjects) == {"red", "blue", "yellow"}


def test_check_refuses_the_stock_model_with_exit_2(tmp_path: Path) -> None:
    path = write_config(tmp_path)
    data = yaml.safe_load(path.read_text())
    data["camera"]["backend"] = "synthetic"
    data["detector"] = {"backend": "hailo"}
    data["reports"]["subjects"] = {"person": "red"}
    path.write_text(yaml.safe_dump(data))
    assert entry.main(["--config", str(path), "--check"]) == 2
