"""provision.py: the addresses the unit's sandbox must allow, read from the configuration, and the one edit
the installer makes to the configuration (video out on for a ground station, or off)."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any

import pytest
from conftest import make_config

from swarm_payload.config import load
from swarm_payload.provision import ProvisionError, allowed_addresses, main, set_video, video_target

DEPLOY = Path(__file__).resolve().parent.parent / "deploy"
SIYI = DEPLOY / "config.siyi_a8.yaml"
RTSP = {"backend": "rtsp", "rtsp": {"url": "rtsp://192.168.144.25:8554/main.264", "latency_ms": 240,
                                    "latency_sigma_ms": 25}}


def test_the_shipped_a8_configuration_needs_the_camera_and_nothing_else() -> None:
    assert allowed_addresses(load(SIYI)) == [("192.168.144.25", "camera"), ("192.168.144.25", "gimbal")]


def test_video_adds_the_ground_station_only_while_it_is_enabled_and_udp() -> None:
    video = {"sink": "udp", "udp_target": "192.168.144.30:5600"}
    assert allowed_addresses(make_config(camera=RTSP, video_out={**video, "enabled": True})) == [
        ("192.168.144.25", "camera"), ("192.168.144.30", "video")]
    assert allowed_addresses(make_config(camera=RTSP, video_out={**video, "enabled": False})) == [
        ("192.168.144.25", "camera")]
    # The rtsp sink publishes to loopback, which the unit allows already.
    assert allowed_addresses(make_config(video_out={"enabled": True, "sink": "rtsp"})) == []


def test_the_defaults_and_loopback_need_nothing_beyond_the_unit() -> None:
    assert allowed_addresses(make_config()) == []
    local = {"backend": "rtsp", "rtsp": {"url": "rtsp://127.0.0.1:8554/x", "latency_ms": 1, "latency_sigma_ms": 1}}
    assert allowed_addresses(make_config(camera=local)) == []


def test_a_camera_named_by_host_name_is_refused_for_the_sandbox() -> None:
    named = {"backend": "rtsp", "rtsp": {"url": "rtsp://camera.local:8554/x", "latency_ms": 1, "latency_sigma_ms": 1}}
    with pytest.raises(ProvisionError, match="IPv4 address, not a name"):
        allowed_addresses(make_config(camera=named))


@pytest.mark.parametrize("given, expected", [
    ("192.168.144.30", "192.168.144.30:5600"), ("192.168.144.30:5700", "192.168.144.30:5700")])
def test_a_video_target_gets_the_default_port(given: str, expected: str) -> None:
    assert video_target(given) == expected


@pytest.mark.parametrize("given", [
    "ground.local", "192.168.144.30:80", "192.168.144.30:x", "192.168.144.255", "239.1.1.1:5600", "0.0.0.0:5600",
    "192.168.144.30:5600; reboot", "", "192.168.144.30:"])
def test_a_bad_video_target_is_refused(given: str) -> None:
    with pytest.raises(ProvisionError):
        video_target(given)


def test_turning_video_on_changes_three_keys_and_keeps_every_other_line_and_comment() -> None:
    before = SIYI.read_text()
    after = set_video(before, "192.168.144.31:5700")
    changed = [(a, b) for a, b in zip(before.splitlines(), after.splitlines(), strict=True) if a != b]
    assert [b.split("#")[0].strip() for _, b in changed] == ["enabled: true", "udp_target: 192.168.144.31:5700"]
    assert all("#" in b for _, b in changed if "#" in _)  # the comments stayed on their lines
    # Off again is the shipped file, byte for byte: the edit is reversible and repeatable.
    assert set_video(set_video(before, "192.168.144.30:5600"), None) == before
    assert set_video(after, "192.168.144.31:5700") == after


def test_a_configuration_without_the_keys_or_the_block_gets_them(tmp_path: Path) -> None:
    text = "reports:\n  subjects: {red: red}\nvideo_out:\n  fps: 20\nlog_level: INFO\n"
    on = set_video(text, "192.168.144.30:5600")
    assert "video_out:\n  enabled: true\n  sink: udp\n  udp_target: 192.168.144.30:5600\n  fps: 20\n" in on
    bare = set_video("reports:\n  subjects: {red: red}\n", "192.168.144.30:5600")
    assert bare.endswith("video_out:\n  enabled: true\n  sink: udp\n  udp_target: 192.168.144.30:5600\n")
    assert set_video("reports:\n  subjects: {red: red}\n", None).endswith("video_out:\n  enabled: false\n")


def test_an_edit_that_would_not_load_or_would_change_more_is_refused() -> None:
    with pytest.raises(ProvisionError, match="does not load"):
        set_video("reports: {}\n", "192.168.144.30:5600")
    # A flow-style block cannot be edited line by line: the keys added under it make it invalid YAML.
    flow = "reports:\n  subjects: {red: red}\nvideo_out: {enabled: false}\n"
    with pytest.raises(ProvisionError):
        set_video(flow, "192.168.144.30:5600")


def run(*argv: str) -> int:
    return main(list(argv))


def test_the_command_edits_the_file_atomically_keeping_its_mode(tmp_path: Path,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(SIYI.read_text())
    os.chmod(path, 0o640)
    assert run("video", "--config", str(path), "--target", "192.168.144.30") == 0
    assert capsys.readouterr().out.strip() == "changed"
    cfg = load(path)
    assert cfg.video_out.enabled and cfg.video_out.udp_target == "192.168.144.30:5600"
    assert stat.S_IMODE(path.stat().st_mode) == 0o640 and sorted(p.name for p in tmp_path.iterdir()) == ["config.yaml"]
    assert run("video", "--config", str(path), "--target", "192.168.144.30:5600") == 0
    assert capsys.readouterr().out.strip() == "unchanged"
    assert run("allow", "--config", str(path)) == 0
    assert capsys.readouterr().out.splitlines() == [
        "192.168.144.25\tcamera", "192.168.144.25\tgimbal", "192.168.144.30\tvideo"]
    assert run("video", "--config", str(path), "--off") == 0
    assert path.read_text() == SIYI.read_text()


def test_the_command_refuses_without_writing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("reports: {}\n")
    assert run("video", "--config", str(path), "--target", "192.168.144.30") == 2
    assert run("allow", "--config", str(path)) == 2
    assert run("allow", "--config", str(tmp_path / "missing.yaml")) == 2
    good: Any = SIYI.read_text()
    path.write_text(good)
    assert run("video", "--config", str(path), "--target", "ground.local") == 2
    assert path.read_text() == good and "swarm-payload provision:" in capsys.readouterr().err
