"""The watcher's camera checks: the declared camera, its mount against the fitted one, the intrinsics source."""

from __future__ import annotations

import threading
from pathlib import Path

from conftest import CAMERA, ScriptedNode, make_config

from swarm_payload.health import Health
from swarm_payload.node import NodeApi, TokenSource
from swarm_payload.publisher import NodeContext
from swarm_payload.watcher import Watcher


def watcher(node: ScriptedNode, **camera: object) -> tuple[Watcher, NodeContext, Health]:
    cfg = make_config(camera=dict(camera) if camera else {})
    context, health = NodeContext(), Health(lambda: 0.0)
    api = NodeApi.connect(node.url, "t", 2.0, 8.0)
    return Watcher(api, cfg.camera, context, health, threading.Event()), context, health


def test_refresh_reads_the_camera_and_the_mission_subjects(node: ScriptedNode) -> None:
    w, context, health = watcher(node)
    assert w.refresh()
    camera, subjects = context.get()
    assert camera is not None and camera.camera_id == "front" and subjects == frozenset({"red"})
    assert not health.has("starting:node")


def test_a_mount_that_disagrees_with_the_node_blocks_bearings(node: ScriptedNode) -> None:
    down = {**CAMERA, "mount": {**CAMERA["mount"], "pitch_deg": -90.0}}  # type: ignore[dict-item]
    node.defaults[("GET", "/api/v2/self/cameras")] = (200, {"cameras": [down], "convention": {}}, {})
    w, context, health = watcher(node)
    w.refresh()
    assert context.get()[0] is None and health.has("camera-mount-mismatch")


def test_a_camera_the_node_does_not_declare_blocks_bearings(node: ScriptedNode) -> None:
    w, context, health = watcher(node, camera_id="side")
    w.refresh()
    assert context.get()[0] is None and health.has("camera-not-declared")


def test_config_intrinsics_are_used_when_chosen(node: ScriptedNode) -> None:
    intr = {"source": "config", "width_px": 1280, "height_px": 720, "fx_px": 1000.0, "fy_px": 1001.0,
            "cx_px": 640.0, "cy_px": 360.0}
    w, context, _ = watcher(node, intrinsics=intr)
    w.refresh()
    camera = context.get()[0]
    assert camera is not None and camera.fx == 1000.0 and camera.fy == 1001.0


def test_a_major_api_version_mismatch_is_refused(node: ScriptedNode) -> None:
    node.defaults[("GET", "/api/v2/picture")] = (200, {}, {"X-Swarm-API-Version": "3.0.0"})
    w, _, health = watcher(node)
    assert not w.refresh() and health.has("node:api-version")


def test_a_401_on_the_picture_rereads_the_token_file(node: ScriptedNode, tmp_path: Path) -> None:
    path = tmp_path / "token"
    path.write_text("new")
    path.chmod(0o640)
    tokens = TokenSource("old", path, lambda: 0.0)
    node.script("GET", "/api/v2/picture", (401, {"code": "unauthenticated", "status": 401}, {}))
    context, health = NodeContext(), Health(lambda: 0.0)
    w = Watcher(NodeApi.connect(node.url, tokens, 2.0, 8.0), make_config().camera, context, health, threading.Event())
    assert not w.refresh() and health.has("node:unauthenticated") and health.counters["token-reloaded"] == 1
    assert w.refresh() and not health.has("node:unauthenticated")
    assert node.calls("GET", "/api/v2/picture")[-1]["headers"]["Authorization"] == "Bearer new"


def test_report_states_and_codes_from_the_node_are_clamped(node: ScriptedNode) -> None:
    w, _, health = watcher(node)
    for i in range(50):
        w._handle({"type": "report.done", "data": {"state": f"weird-{i}"}})
    w._handle({"type": "report.done", "data": {"state": "delivered"}})
    assert health.counters["done:other"] == 50 and health.counters["done:delivered"] == 1
    node.defaults[("GET", "/api/v2/picture")] = (500, {"code": "x" * 300, "status": 500}, {})
    w.refresh()
    assert health.has("node:other") and not [r for r in health.snapshot()["reasons"] if "xxx" in r]


# --- the gimbal's mode against the node's declaration (cameras[].mount.stabilised) ---------------------------------


def stabilised_watcher(node: ScriptedNode, kept: str, declared: str | None) -> tuple[Watcher, NodeContext, Health]:
    mount = dict(CAMERA["mount"])  # type: ignore[call-overload]
    if declared is not None:
        mount["stabilised"] = declared
    cameras = {"cameras": [{**CAMERA, "mount": mount}], "convention": {}}
    node.defaults[("GET", "/api/v2/self/cameras")] = (200, cameras, {})
    cfg = make_config()
    context, health = NodeContext(), Health(lambda: 0.0)
    api = NodeApi.connect(node.url, "t", 2.0, 8.0)
    return Watcher(api, cfg.camera, context, health, threading.Event(), kept), context, health


def test_follow_needs_the_node_to_declare_the_camera_stabilised(node: ScriptedNode) -> None:
    """Flight of 2026-12-17: follow declared as fixed put the ground point metres off per degree of pitch."""
    for declared in (None, "none"):
        w, context, health = stabilised_watcher(node, "pitch_roll", declared)
        w.refresh()
        assert context.get()[0] is None and health.has("camera-stabilisation-mismatch")
    w, context, health = stabilised_watcher(node, "pitch_roll", "pitch_roll")
    w.refresh()
    assert context.get()[0] is not None and not health.has("camera-stabilisation-mismatch")


def test_fpv_refuses_a_camera_the_node_declares_stabilised(node: ScriptedNode) -> None:
    w, context, health = stabilised_watcher(node, "none", "pitch_roll")
    w.refresh()
    assert context.get()[0] is None and health.has("camera-stabilisation-mismatch")


def test_lock_matches_no_declaration(node: ScriptedNode) -> None:
    for declared in (None, "none", "pitch_roll"):
        w, context, health = stabilised_watcher(node, "lock", declared)
        w.refresh()
        assert context.get()[0] is None and health.has("camera-stabilisation-mismatch")


def test_the_mismatch_clears_when_the_node_declares_it_right(node: ScriptedNode) -> None:
    w, context, health = stabilised_watcher(node, "pitch_roll", None)
    w.refresh()
    assert health.has("camera-stabilisation-mismatch")
    mount = dict(CAMERA["mount"])  # type: ignore[call-overload]
    mount["stabilised"] = "pitch_roll"
    cameras = {"cameras": [{**CAMERA, "mount": mount}], "convention": {}}
    node.defaults[("GET", "/api/v2/self/cameras")] = (200, cameras, {})
    w.context.refresh.set()
    w.refresh()
    assert context.get()[0] is not None and not health.has("camera-stabilisation-mismatch")
