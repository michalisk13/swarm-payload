"""The watcher's camera checks: the declared camera, its mount against the fitted one, the intrinsics source."""

from __future__ import annotations

import threading

from conftest import CAMERA, ScriptedNode, make_config

from swarm_payload.health import Health
from swarm_payload.node import NodeApi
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
