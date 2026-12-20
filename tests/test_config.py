from __future__ import annotations

import re
from pathlib import Path

import pytest
from conftest import make_config

from swarm_payload.config import ConfigError, gimbal_stabilisation, load, parse

EXAMPLE = Path(__file__).resolve().parent.parent / "deploy" / "config.example.yaml"


def test_example_config_loads() -> None:
    cfg = load(EXAMPLE)
    assert cfg.camera.backend == "picamera2"
    assert cfg.camera.sensor_model == "imx477" and "ov9281" in cfg.camera.forbidden_models
    assert cfg.detector.backend == "hailo"
    assert cfg.reports.kind == "bearing_sighting.v1"


def _uncomment(text: str, name: str) -> str:
    """The example with the commented block `name:` switched on (its own lines only, comments inside stay)."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if re.fullmatch(rf"\s*# {name}:\s*", line))
    indent = lines[start][: len(lines[start]) - len(lines[start].lstrip())]
    lines[start] = lines[start].replace("# ", "", 1)
    for i in range(start + 1, len(lines)):
        if not lines[i].startswith(f"{indent}#   "):
            break
        lines[i] = lines[i].replace("# ", "", 1)
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("block", ["blind", "confirm", "airframe_mask", "gimbal"])
def test_the_example_loads_with_each_commented_block_switched_on(block: str, tmp_path: Path) -> None:
    """Regression (review 2): the example's blind keys were ones the code rejects, so a documented setting failed
    the service's start."""
    path = tmp_path / "config.yaml"
    path.write_text(_uncomment(EXAMPLE.read_text(), block))
    cfg = load(path)
    if block == "blind":
        assert cfg.camera.blind.enabled and cfg.camera.blind.mid_value == 130 and cfg.camera.blind.gap_ms == 250.0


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


def test_the_pose_wait_covers_the_nodes_default_5_hz_attitude() -> None:
    """The node interpolates only between pose samples and waits at most 60 ms for the one after the
    capture (swarm/observations/pose.py MAX_WAIT_S, DEFAULT_HZ 5): the wait must cover one 200 ms period
    plus the link's delivery latency, less those 60 ms. 150 ms did not."""
    node_period_ms, node_wait_ms, link_latency_ms = 200, 60, 90
    assert make_config().reports.pose_wait_ms >= node_period_ms + link_latency_ms - node_wait_ms
    assert load(EXAMPLE).reports.pose_wait_ms == make_config().reports.pose_wait_ms


@pytest.mark.parametrize(("section", "values", "message"), [
    ("camera", {"width": 1281}, "even"),
    ("camera", {"readout_us": 0}, "within"),
    ("detector", {"hailo": {"labels": ["a", "a"]}}, "repeated"),
    ("detector", {"hailo": {"hef_sha256": "ABC"}}, "hex"),
    ("detector", {"hailo": {"pad_value": 256}}, "within"),
])
def test_review_fix_keys_are_validated(section: str, values: dict[str, object], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        make_config(**{section: values})


def test_model_derived_hailo_settings_default_to_none() -> None:
    h = make_config().detector.hailo
    assert h.score_threshold is None and h.pad_value is None and h.hef_sha256 is None and h.max_detections == 100
    h = make_config(detector={"hailo": {"score_threshold": 0.3, "pad_value": 0, "hef_sha256": "a" * 64}}).detector.hailo
    assert (h.score_threshold, h.pad_value, h.hef_sha256) == (0.3, 0, "a" * 64)


def test_the_example_declares_the_front_camera_the_node_profile_must_match() -> None:
    text = EXAMPLE.read_text()
    assert "camera_id: front" in text and "cameras:" in text and "pitch_deg" in text


# -- the gimbal section ----------------------------------------------------------------------------------


def test_without_a_gimbal_section_the_gimbal_is_left_alone() -> None:
    assert make_config().gimbal is None
    assert load(EXAMPLE).gimbal is None


def test_the_a8_configuration_keeps_the_gimbal_in_follow_35_degrees_down_and_flies_visits() -> None:
    cfg = load(EXAMPLE.parent / "config.siyi_a8.yaml")
    assert cfg.gimbal is not None
    assert (cfg.gimbal.mode, cfg.gimbal.pitch_deg) == ("follow", -35)  # owner, 2026-12-18; as drone 1 flew
    assert cfg.guidance.enabled and cfg.guidance.ground_gate.enabled  # a standoff needs the stream; round 7 on
    # Owner, 2026-12-20: the template STATES the spacing for the field lay-out (a 12.5 m ceiling); the code assumes
    # none, and the example file shows it only commented out.
    gate = cfg.guidance.ground_gate
    assert (gate.spacing_m, gate.ceiling_frac, gate.ceiling_m) == (25.0, 0.5, 12.5)
    assert load(EXAMPLE).guidance.ground_gate.ceiling_m is None
    assert (cfg.gimbal.host, cfg.gimbal.port) == ("192.168.144.25", 37260)
    assert cfg.camera.mount.pitch_deg == cfg.gimbal.pitch_deg  # the angle the node must declare too
    assert cfg.gimbal.recheck_s == 30 and cfg.gimbal.settle_s == 5


def test_the_gimbal_modes_are_the_cameras_own() -> None:
    from swarm_payload import config, siyi  # noqa: PLC0415

    assert set(config.GIMBAL_MODES) == set(siyi.GIMBAL_MODE_FUNCTION)
    assert (siyi.PITCH_MIN_DEG, siyi.PITCH_MAX_DEG) == (-90.0, 25.0)  # the range config.py checks pitch_deg against


def test_the_gimbal_angle_check_is_warn_unless_set_and_bounded() -> None:
    section = {"mode": "fpv", "pitch_deg": 0}
    gimbal = make_config(gimbal=section).gimbal
    assert gimbal is not None and (gimbal.angle_check, gimbal.angle_tolerance_deg) == ("warn", 5.0)
    for bad in ({"angle_check": "maybe"}, {"angle_tolerance_deg": 1}, {"angle_tolerance_deg": 45}):
        with pytest.raises(ConfigError):
            make_config(gimbal={**section, **bad})


GIMBAL = {"mode": "fpv", "pitch_deg": 0}


@pytest.mark.parametrize("values, message", [
    ({"pitch_deg": 0}, "gimbal.mode: required"),
    ({"mode": "fpv"}, "gimbal.pitch_deg: required"),
    ({**GIMBAL, "mode": "spin"}, "one of lock, follow, fpv"),
    ({**GIMBAL, "pitch_deg": -91}, "-90..25"),
    ({**GIMBAL, "pitch_deg": 26}, "-90..25"),
    ({**GIMBAL, "pitch_deg": "down"}, "must be a number"),
    ({**GIMBAL, "host": "camera.local"}, "IPv4 address"),
    ({**GIMBAL, "host": "239.1.1.1"}, "unicast"),
    ({**GIMBAL, "bind": "eth0"}, "IPv4 address"),
    ({**GIMBAL, "port": 0}, "1..65535"),
    ({**GIMBAL, "timeout_s": 0}, "0.1..5"),
    ({**GIMBAL, "retries": 6}, "0..5"),
    ({**GIMBAL, "settle_s": 60}, "1..15"),
    ({**GIMBAL, "recheck_s": 2}, "0 (off) or 5..600"),
    ({**GIMBAL, "yaw_deg": 10}, "unknown key"),
])
def test_the_gimbal_section_is_checked_whole(values: dict[str, object], message: str) -> None:
    with pytest.raises(ConfigError, match=re.escape(message)):
        make_config(gimbal=values)


def test_in_fpv_the_gimbals_pitch_must_be_the_mounts() -> None:
    """In fpv the camera is fixed to the airframe at the gimbal's pitch; the node turns bearings with the mount."""
    with pytest.raises(ConfigError, match="in fpv the gimbal's pitch is the camera's mount pitch"):
        make_config(gimbal={"mode": "fpv", "pitch_deg": -40})  # the mount still says 0
    assert make_config(gimbal={"mode": "fpv", "pitch_deg": -40}, camera={"mount": {"pitch_deg": -42.5}}).gimbal
    # follow holds that pitch against the horizon, and the node declares the mount as stabilised: the same rule.
    with pytest.raises(ConfigError, match="in follow the gimbal's pitch is the camera's mount pitch"):
        make_config(gimbal={"mode": "follow", "pitch_deg": -40})
    assert make_config(gimbal={"mode": "follow", "pitch_deg": -30}, camera={"mount": {"pitch_deg": -30}}).gimbal
    # lock also holds the heading against the earth: no mount describes it, none is compared (and no bearing is sent).
    assert make_config(gimbal={"mode": "lock", "pitch_deg": -40}).gimbal
    assert make_config(gimbal={"mode": "fpv", "pitch_deg": 0, "recheck_s": 0}).gimbal


def test_what_the_node_must_declare_for_each_gimbal_mode() -> None:
    assert gimbal_stabilisation(None) == "none"  # nobody keeps the gimbal: a camera fixed to the airframe, as before
    assert gimbal_stabilisation(make_config(gimbal={"mode": "fpv", "pitch_deg": 0}).gimbal) == "none"
    assert gimbal_stabilisation(make_config(gimbal={"mode": "follow", "pitch_deg": 0}).gimbal) == "pitch_roll"
    assert gimbal_stabilisation(make_config(gimbal={"mode": "lock", "pitch_deg": 0}).gimbal) == "lock"


def test_a_sighting_lives_as_long_as_the_nodes_fusion_uses_it_by_default() -> None:
    # swarm-orchestrator swarm/scenarios/landing_pads/fusion.py max_age_s and swarm/apps/reports.py DEFAULT_TTL_S.
    assert make_config().reports.ttl_s == 60
    assert make_config(reports={"ttl_s": 20}).reports.ttl_s == 20


def test_the_minimum_height_is_off_by_default_and_checked_when_given() -> None:
    assert make_config().reports.min_height_m is None
    assert make_config(reports={"min_height_m": 10}).reports.min_height_m == 10.0
    assert make_config(reports={"min_height_m": 0}).reports.min_height_m == 0.0  # on: a negative height is refused
    for bad in (-1, 501, "10", True):
        with pytest.raises(ConfigError, match="min_height_m"):
            make_config(reports={"min_height_m": bad})


def test_the_report_interval_may_be_as_low_as_half_a_second_and_no_lower() -> None:
    # The node never refuses a state kind for its rate (API v2 section 5.4: a newer version replaces the unsent one).
    assert make_config().reports.min_interval_s == 2.0
    assert make_config(reports={"min_interval_s": 0.5}).reports.min_interval_s == 0.5
    with pytest.raises(ConfigError, match="min_interval_s"):
        make_config(reports={"min_interval_s": 0.4})


def test_the_old_integer_seen_chroma_is_refused_naming_the_key_and_the_new_one_is_read() -> None:
    """Round 5 migration: `seen_chroma` 50 (a channel difference) became a saturation fraction (0.35)."""
    with pytest.raises(ConfigError, match="seen_chroma"):
        make_config(camera={"blind": {"seen_chroma": 50}})
    cfg = make_config(camera={"blind": {"seen_chroma": 0.4, "seen_chroma_share": 0.5}})
    assert (cfg.camera.blind.seen_chroma, cfg.camera.blind.seen_chroma_share) == (0.4, 0.5)


def test_camera_identity_is_validated_and_the_a8_numbers_are_shipped() -> None:
    from swarm_payload.config import IdentityConfig  # noqa: PLC0415

    a8 = load(EXAMPLE.parent / "config.siyi_a8.yaml").camera.identity
    assert a8.size_boundary_px == 1e7 and a8.veto == 0.15 and "tools/identity_calibrate.py" in a8.source
    assert a8.try_penalties == ((1200.0, 0.45), (2500.0, 0.41), (None, 0.31))
    assert IdentityConfig().size_boundary_px == 5000.0  # the code's default is not the A8's: it is conservative
    good = {"size_boundary_px": 3000, "veto": 0.1, "try_penalties": [[100, 0.2], [None, 0.1]]}
    assert make_config(camera={"identity": good}).camera.identity.try_penalties == ((100.0, 0.2), (None, 0.1))
    for bad in ({"try_penalties": [[100, 0.2]]}, {"try_penalties": [[None, 0.2], [None, 0.1]]},
                {"try_penalties": [[200, 0.2], [100, 0.1], [None, 0.1]]}, {"try_penalties": [[100, 1.5], [None, 0.1]]},
                {"hue_tolerance": 99}, {"size_boundary_px": -1}, {"unknown": 1}):
        with pytest.raises(ConfigError, match=r"camera\.identity"):
            make_config(camera={"identity": bad})
