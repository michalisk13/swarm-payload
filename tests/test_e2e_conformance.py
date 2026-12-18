"""End to end against the swarm repo's conformance node: the node's own API v2 code (routes, problems,
pose history, fact service with a scripted leader) on a real loopback socket, driven by this app with
the synthetic camera and the mock detector, through the faults the node can script.

Needs the swarm-orchestrator source of branch integ/api-v2-next importable (an export of it on
PYTHONPATH, see README "Tests"); skipped otherwise, and says so.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from conftest import make_config

from swarm_payload._vendor import swarm_apps_v2 as v2
from swarm_payload.app import App

conformance = pytest.importorskip("swarm.apps.conformance", reason="swarm repo (integ/api-v2-next) not importable")
from swarm.config import CameraConfig as NodeCamera  # noqa: E402
from swarm.mission.app_policy import AppGrant, AppsPolicy  # noqa: E402

APP_ID = "payload"


class RequestLog:
    """WSGI middleware on the node: every request the app made, with its monotonic time."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.entries: list[tuple[float, str, str]] = []

    def __call__(self, app: Any) -> Any:
        def wrapped(environ: dict[str, Any], start_response: Any) -> Any:
            with self.lock:
                self.entries.append((time.monotonic(), environ["REQUEST_METHOD"], environ["PATH_INFO"]))
            return app(environ, start_response)

        return wrapped

    def count(self, method: str, path: str, since: float = 0.0) -> int:
        with self.lock:
            return sum(1 for t, m, p in self.entries if m == method and p == path and t >= since)


def wait_for(predicate: Callable[[], bool], timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("condition not met in time")


@pytest.fixture
def system() -> Iterator[tuple[Any, App, RequestLog]]:
    policy = AppsPolicy({APP_ID: AppGrant(publish_kinds=("bearing_sighting.v1",))},
                        subjects=(conformance.parse_subject("landing_pad.v1:red:size_m=2,capacity=2"),), explicit=True)
    node = conformance.ConformanceNode(policy, pose_hz=20.0,
                                       cameras=(NodeCamera(id="front", pitch_deg=0.0, hfov_deg=90.0, vfov_deg=60.0,
                                                           width_px=1280, height_px=720),))
    log = RequestLog()
    node.middleware = log
    node.start()
    try:
        cfg = make_config(node={"url": node.base_url}, camera={"fps": 10},
                          reports={"min_interval_s": 1.0, "ttl_s": 30})
        app = App(cfg, token=node.tokens[APP_ID])
        app.start()
        try:
            yield node, app, log
        finally:
            assert app.shutdown(), "a worker did not stop"
    finally:
        node.stop()


def test_reports_reach_the_leader_and_faults_are_ridden_out(system: tuple[Any, App, RequestLog]) -> None:
    node, app, log = system
    c = app.health.counters
    reader = v2.Client(node.base_url, node.tokens[APP_ID])

    # Normal operation: accepted, paired with a pose at the capture time, delivered to the leader.
    wait_for(lambda: c["accepted"] >= 2)
    wait_for(lambda: app.supervise_once()["ready"])
    report = reader.list_reports()["reports"][0]
    assert report["kind"] == "bearing_sighting.v1" and report["subject"] == "red"
    assert "mono_ns" in report["captured_at"]
    wait_for(lambda: c["delivered"] >= 1)

    # No lease: 503 no-lease is waited out by retry_after_ms, not flooded, and recovered from.
    node.set_leader(None)
    wait_for(lambda: c["retry:no-lease"] >= 1)
    assert app.health.has("node:no-lease")
    t0 = time.monotonic()
    time.sleep(3.0)
    assert log.count("POST", "/api/v2/reports", since=t0) <= 4  # retry_after_ms 1000, doubling
    accepted = c["accepted"]
    node.set_leader(2)
    wait_for(lambda: c["accepted"] > accepted, timeout_s=20)
    assert not app.health.has("node:no-lease")

    # The node's clock not trusted: 503 clock-unsynced, then recovery.
    node.set_clock_synced(False)
    wait_for(lambda: c["retry:clock-unsynced"] >= 1)
    accepted = c["accepted"]
    node.set_clock_synced(True)
    wait_for(lambda: c["accepted"] > accepted, timeout_s=20)

    # No pose at the capture time: skipped and counted, never published.
    node.pause_pose(True)
    wait_for(lambda: any(k.startswith("skipped:pose-unavailable") for k in c))
    node.pause_pose(False)
    accepted = c["accepted"]
    wait_for(lambda: c["accepted"] > accepted)

    # The node restarts (a new event stream and report book): the app carries on.
    node.restart_api()
    accepted = c["accepted"]
    wait_for(lambda: c["accepted"] > accepted)
    wait_for(lambda: reader.list_reports()["reports"] != [])

    # Over the whole run: no malformed, ungranted or otherwise refused report.
    assert not [k for k in c if k.startswith("refused:")], dict(c)
    assert all(app.status()["workers_alive"].values())


def test_nothing_is_published_on_the_ground_and_publishing_starts_in_the_air() -> None:
    """reports.min_height_m against the node's real pose (GET /api/v2/pose position.alt_rel_home_m)."""
    policy = AppsPolicy({APP_ID: AppGrant(publish_kinds=("bearing_sighting.v1",))},
                        subjects=(conformance.parse_subject("landing_pad.v1:red:size_m=2,capacity=2"),), explicit=True)
    node = conformance.ConformanceNode(policy, pose_hz=20.0,
                                       cameras=(NodeCamera(id="front", pitch_deg=0.0, hfov_deg=90.0, vfov_deg=60.0,
                                                           width_px=1280, height_px=720),))
    node.set_pose(conformance.ScriptedPose(alt_rel_home_m=0.3, alt_amsl_m=580.3))
    log = RequestLog()
    node.middleware = log
    node.start()
    try:
        cfg = make_config(node={"url": node.base_url}, camera={"fps": 10},
                          reports={"min_interval_s": 0.5, "min_height_m": 5.0})
        app = App(cfg, token=node.tokens[APP_ID])
        app.start()
        try:
            c = app.health.counters
            wait_for(lambda: c["skipped:below-min-height"] >= 3)
            assert log.count("POST", "/api/v2/reports") == 0 and c["accepted"] == 0
            assert app.supervise_once()["ready"]  # standing on the ground is not a fault
            node.set_pose(conformance.ScriptedPose(alt_rel_home_m=30.0, alt_amsl_m=610.0))
            wait_for(lambda: c["accepted"] >= 2)
        finally:
            assert app.shutdown(), "a worker did not stop"
    finally:
        node.stop()


def test_at_the_nodes_default_5_hz_pose_few_sightings_are_skipped_and_reports_are_geolocated() -> None:
    """The node's built-in attitude rate is 5 Hz (pose.py DEFAULT_HZ) and it waits at most 60 ms for the
    sample after a capture: the app's default pose wait must cover that (review M1; bench test T9 < 5 %)."""
    policy = AppsPolicy({APP_ID: AppGrant(publish_kinds=("bearing_sighting.v1",))},
                        subjects=(conformance.parse_subject("landing_pad.v1:red:size_m=2,capacity=2"),), explicit=True)
    node = conformance.ConformanceNode(policy, pose_hz=5.0,
                                       cameras=(NodeCamera(id="front", pitch_deg=0.0, hfov_deg=90.0, vfov_deg=60.0,
                                                           width_px=1280, height_px=720),))
    node.start()
    try:
        cfg = make_config(node={"url": node.base_url}, camera={"fps": 10}, reports={"min_interval_s": 0.5, "ttl_s": 30})
        assert cfg.reports.pose_wait_ms >= 300
        app = App(cfg, token=node.tokens[APP_ID])
        app.start()
        try:
            c = app.health.counters

            def published() -> int:
                return c["accepted"] + c["coalesced"] + c["replayed"]

            def skipped() -> int:
                return sum(v for k, v in c.items() if k.startswith("skipped:pose-unavailable"))

            # Warm-up: until the node's history holds a pose, captures are before it (before-history).
            wait_for(lambda: published() >= 2, timeout_s=20)
            published0, skipped0 = published(), skipped()
            wait_for(lambda: published() - published0 >= 20, timeout_s=60)
            n_skipped, n_published = skipped() - skipped0, published() - published0
            assert n_skipped / (n_skipped + n_published) < 0.05, dict(c)
            reader = v2.Client(node.base_url, node.tokens[APP_ID])
            report = reader.get_report(reader.list_reports()["reports"][0]["report_id"])
            # The node paired it with its pose at the capture time (interpolated across the 5 Hz bracket),
            # made the ray FACT and the leader acknowledged it.
            pose = report["pose_used"]
            assert pose["interpolated"] and pose["mono_ns"] == report["captured_at"]["mono_ns"]
            assert report["ref"].startswith("fact.") and report["delivery"]["acknowledged"], report
            assert report["captured_at"]["basis"] == "frame_start"  # the synthetic camera's stamp
        finally:
            assert app.shutdown()
    finally:
        node.stop()


def test_every_capture_basis_the_app_sends_is_one_the_node_knows() -> None:
    """With no readout_us the stamp is mid-exposure of the first row; the node has no "row unknown" basis,
    so it goes as mid_exposure_row with the frame-start sigma made explicit (cameras.capture_time)."""
    from swarm.apps.reports import CAPTURE_BASES  # noqa: PLC0415

    from swarm_payload.cameras import FRAME_START_SIGMA_US, capture_time  # noqa: PLC0415

    now = 10**12
    meta = {"SensorTimestamp": now - 30_000_000, "ExposureTime": 10_000}
    for metadata, readout in ((meta, None), (meta, 16_000), ({"SensorTimestamp": now - 30_000_000}, None), ({}, None)):
        basis = capture_time(metadata, now, readout)[1]
        assert basis in CAPTURE_BASES
    assert capture_time(meta, now, None)[3] == FRAME_START_SIGMA_US == CAPTURE_BASES["frame_start"]
