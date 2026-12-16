"""The service with a `gimbal:` section, in process: a scripted API v2 node, the scripted A8 mini of
test_siyi.py, real threads. Not ready and nothing published until the gimbal is confirmed; ready and
publishing once it is; no gimbal section, no datagram to the camera at all."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from conftest import ScriptedNode, make_config, problem
from test_app import wait_for
from test_siyi import FakeCamera, Gimbal, Handler, camera_factory  # noqa: F401  (camera_factory is a fixture)

from swarm_payload import siyi
from swarm_payload.app import App, airframe_reader
from swarm_payload.node import NodeApi
from swarm_payload.siyi import Frame


def config(node: ScriptedNode, camera: FakeCamera, status: Path | None = None, **gimbal: Any) -> Any:
    # The scripted node declares the front camera at pitch 0; fpv at 0 keeps mount and gimbal in step.
    return make_config(
        node={"url": node.url}, status={"path": str(status) if status else None, "interval_s": 0.5},
        gimbal={"mode": "fpv", "pitch_deg": 0, "host": "127.0.0.1", "port": camera.port, "bind": "127.0.0.1",
                "timeout_s": 0.1, "retries": 1, "settle_s": 2, **gimbal})


def test_the_service_points_the_gimbal_at_start_and_reports_it_ready(
        node: ScriptedNode, tmp_path: Path, camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    gimbal.pitch = -20.0  # left somewhere else by a bench test, in follow mode
    camera = camera_factory(gimbal)
    status = tmp_path / "status.json"
    app = App(config(node, camera, status), token="t")
    assert "starting:gimbal" in app.status()["reasons"]
    app.start()
    try:
        assert wait_for(lambda: app.health.counters["accepted"] >= 1)
        snap = app.supervise_once()
        assert snap["ready"], snap["reasons"]
        assert (gimbal.mode, gimbal.pitch) == (2, 0.0)
        written = json.loads(status.read_text())["gimbal"]
        assert written["state"] == "confirmed" and written["mode"] == "fpv" and written["pitch_wanted_deg"] == 0
        assert written["pitch_judged"] is False
        assert written["angle"] == "unjudged"  # this node's pose carries no angles
    finally:
        assert app.shutdown()
    assert "gimbal" in app.threads and not app.threads["gimbal"].is_alive()


def test_an_unconfirmed_gimbal_means_not_ready_and_no_sighting_reaches_the_node(
        node: ScriptedNode, camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    reachable = False

    def handler(frame: Frame, index: int) -> list[bytes]:
        return gimbal(frame, index) if reachable else []

    camera = camera_factory(handler)
    app = App(config(node, camera), token="t")
    app.start()
    try:
        # The camera, the detector and the node all work: only the gimbal holds readiness and publishing.
        assert wait_for(lambda: app.health.counters["dropped:gimbal-unconfirmed"] >= 20)
        snap = app.supervise_once()
        assert not snap["ready"] and {"starting:gimbal", "gimbal"} <= set(snap["reasons"])
        assert snap["gimbal"]["state"] == "starting" and "SiyiNoReply" in snap["gimbal"]["error"]
        assert app.health.counters["sightings"] >= 20  # detected, and counted as dropped, not lost silently
        assert node.calls("POST", "/api/v2/reports") == [] and node.calls("GET", "/api/v2/pose") == []
        assert all(snap["workers_alive"].values())
        # The camera's SDK starts answering: the keeper's next retry confirms and publishing starts.
        reachable = True
        assert wait_for(lambda: app.health.counters["accepted"] >= 1)
        assert app.supervise_once()["ready"]
    finally:
        assert app.shutdown()


def test_without_a_gimbal_section_the_service_never_talks_to_the_gimbal(node: ScriptedNode) -> None:
    app = App(make_config(node={"url": node.url}), token="t")
    assert app.gimbal is None and "starting:gimbal" not in app.status()["reasons"]
    app.start()
    try:
        assert wait_for(lambda: app.health.counters["accepted"] >= 1)
        snap = app.supervise_once()
        assert snap["ready"] and snap["gimbal"] is None and "gimbal" not in app.threads
    finally:
        assert app.shutdown()


def test_a_reopened_camera_stream_is_what_the_keeper_watches(
        node: ScriptedNode, camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    camera = camera_factory(gimbal)
    app = App(config(node, camera, recheck_s=0), token="t")
    app.start()
    try:
        assert wait_for(lambda: app.health.counters["gimbal-pointed"] == 1)
        app.health.count("camera-stall-reopen")  # what the camera stage counts when it reopens a stalled stream
        assert wait_for(lambda: app.health.counters["gimbal-pointed"] == 2)
        assert len(camera.sent(siyi.CMD_SET_ANGLES)) == 2
    finally:
        assert app.shutdown()


def test_the_airframe_reader_takes_the_nodes_attitude_and_nothing_invalid(node: ScriptedNode) -> None:
    read = airframe_reader(NodeApi.connect(node.url, "t", 1.0, 10.0))
    good = {"valid": True, "roll_deg": 1.5, "pitch_deg": -4.5}
    for attitude, expected in ((good, (1.5, -4.5)), ({**good, "valid": False}, None), (None, None),
                               ({**good, "pitch_deg": None}, None), ({"valid": True}, None)):
        node.defaults[("GET", "/api/v2/pose")] = (200, {"attitude": attitude}, {})
        assert read(1_000_000_000) == expected
    node.defaults[("GET", "/api/v2/pose")] = problem(503, "no-pose")
    assert read(1_000_000_000) is None
