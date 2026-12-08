"""Stress, limits, randomised faults, a 100k-frame soak and performance budgets (`python -m pytest -m stress`,
with PYTHONDEVMODE=1 for the concurrency run). Minutes, not seconds: excluded from the default run.

Every test states the limit or invariant it proves. Numbers measured on a laptop are a proxy for the Pi;
docs/bench-pi.md runs the same tests there. With $SWARM_PAYLOAD_RESULTS set, each writes its JSON there.
The fault schedules are seeded: a failure reproduces with the same seed.
"""

from __future__ import annotations

import gc
import math
import os
import signal
import subprocess
import sys
import threading
import time
import tracemalloc
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from chaos import (
    CameraFaults,
    ChaosDetector,
    ChaosNode,
    ChaosSource,
    DetectorFaults,
    NodeFaults,
    fds,
    sample,
    write_result,
)
from conftest import make_config
from hypothesis import HealthCheck, given, seed, settings
from hypothesis import strategies as st

from swarm_payload import bench
from swarm_payload.app import App
from swarm_payload.cameras import SyntheticSource, VideoFileSource
from swarm_payload.config import Config, HailoConfig
from swarm_payload.hailo import HailoDetector
from swarm_payload.model import Frame

pytestmark = [
    pytest.mark.stress,
    pytest.mark.filterwarnings("error::ResourceWarning"),
    pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning"),
]

SUBJECTS = {"target": "red", "other": "blue"}


@pytest.fixture(autouse=True)
def thread_errors() -> Iterator[list[str]]:
    """Any exception that ends a thread fails the test (the workers must catch everything)."""
    errors: list[str] = []
    previous = threading.excepthook

    def hook(args: threading.ExceptHookArgs) -> None:
        errors.append(f"{args.thread.name if args.thread else '?'}: {args.exc_type.__name__}: {args.exc_value}")
        previous(args)

    threading.excepthook = hook
    yield errors
    threading.excepthook = previous
    assert not errors, errors


def wait_for(predicate: Callable[[], bool], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def settle(baseline_threads: int, baseline_fds: int, timeout_s: float = 10.0) -> tuple[int, int]:
    """Threads and fds back to where they were (the HTTP servers' handler threads end on their own)."""
    gc.collect()
    wait_for(lambda: threading.active_count() <= baseline_threads and fds() <= baseline_fds, timeout_s)
    return threading.active_count(), fds()


def stress_config(chaos_node: ChaosNode, **sections: dict[str, Any]) -> Config:
    base: dict[str, dict[str, Any]] = {
        "node": {"url": chaos_node.url, "timeout_s": 0.5, "requests_per_s": 8.0},
        "camera": {"width": 320, "height": 240, "fps": 60},
        "reports": {"subjects": SUBJECTS, "min_interval_s": 0.5, "pose_wait_ms": 50, "max_retry_s": 3},
        "pipeline": {"queue_size": 4, "max_frame_age_s": 0.5},
    }
    for k, v in sections.items():
        base[k] = {**base.get(k, {}), **v}
    return make_config(**base)


def check_reports(node: ChaosNode, max_age_s: float) -> None:
    """Every report the node received passes the node's own shape checks, and its capture time is
    neither after its receipt nor older than the app's max age (plus the request's own time)."""
    assert not node.invalid, node.invalid[:5]
    for r in node.reports:
        captured = r.report["captured_at"]["mono_ns"]
        assert captured <= r.mono_ns, r.report
        assert r.mono_ns - captured <= (max_age_s + 1.0) * 1e9, (r.mono_ns - captured) / 1e9


# --- limits ----------------------------------------------------------------------------------------------

def test_limit_source_rates() -> None:
    """The synthetic source holds 60 fps (the config's maximum) without drift; the video-file source
    decodes 1280x720 MJPEG faster than that (its pacing, not decoding, limits it)."""
    cv2 = pytest.importorskip("cv2")
    cfg = make_config(camera={"fps": 60, "width": 1280, "height": 720}).camera
    syn = SyntheticSource(cfg)
    syn.open()
    t0, n = time.monotonic(), 0
    while time.monotonic() - t0 < 3.0:
        n += syn.read(0.5) is not None
    syn_fps = n / (time.monotonic() - t0)
    syn.close()
    path = Path(os.environ.get("TMPDIR", "/tmp")) / f"stress-{os.getpid()}.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720))
    rng = np.random.default_rng(1)
    for _ in range(60):
        writer.write(rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8))
    writer.release()
    vcfg = make_config(camera={"backend": "video", "video_path": str(path), "fps": 60, "loop": True}).camera
    video = VideoFileSource(vcfg, sleep=lambda s: None)  # unpaced: the decode rate itself
    video.open()
    t0, n = time.monotonic(), 0
    while n < 300:
        n += video.read(0.5) is not None
    video_fps = n / (time.monotonic() - t0)
    video.close()
    path.unlink()
    write_result("limit-source-rates", {"synthetic_fps_at_60": round(syn_fps, 1),
                                        "video_decode_fps_1280x720": round(video_fps, 1)})
    assert syn_fps >= 58.0 and video_fps >= 60.0


def test_limit_largest_frame_preprocess() -> None:
    """The largest frame the config accepts (4056x3040, the HQ camera's full sensor) letterboxes into
    the 640x640 input; the time is the preprocess cost per frame at that size."""
    det = HailoDetector(HailoConfig())
    det.net_w = det.net_h = 640
    det._canvas = np.full((640, 640, 3), 114, np.uint8)
    times: dict[str, float] = {}
    for w, h in ((1280, 720), (1920, 1080), (4056, 3040)):
        image = np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)
        det._prepare(image)
        t0 = time.perf_counter()
        for _ in range(20):
            det._prepare(image)
        times[f"{w}x{h}_ms"] = round((time.perf_counter() - t0) / 20 * 1000, 2)
    write_result("limit-largest-frame", times)
    assert times["4056x3040_ms"] < 100.0 and times["1280x720_ms"] < 10.0


def test_limit_detections_per_frame(tmp_path: Path) -> None:
    """1000 detections in one frame (the max_detections ceiling) are mapped, filtered and offered in a
    bounded time and leave the publisher's per-subject memory bounded (newest few only)."""
    node = ChaosNode(seed=3)
    try:
        cfg = stress_config(node)
        app = App(cfg, token="t", source=ChaosSource(cfg.camera, 1, CameraFaults()),
                  detector=ChaosDetector(cfg.detector, 1, DetectorFaults(many=1.0), ("target", "other")))
        det, queue = app.detector, app.queue
        det.detector.open()
        det.is_open = True
        per_frame = []
        for seq in range(1, 51):
            t = time.monotonic_ns()
            queue.put(Frame(seq, t, t, "frame_start", 320, 240, None))
            t0 = time.perf_counter()
            det.step()
            per_frame.append((time.perf_counter() - t0) * 1000)
        pending = sum(len(v) for v in app.publisher.pending.values())
        write_result("limit-detections-per-frame", {"detections": 1000, "p50_ms": round(sorted(per_frame)[25], 2),
                                                    "max_ms": round(max(per_frame), 2), "pending": pending})
        assert sorted(per_frame)[25] < 50.0 and pending <= 2 * app.publisher.recent_max
    finally:
        node.close()


def test_limit_report_rate_stays_under_the_nodes_limit() -> None:
    """Twenty subjects due every 0.5 s want 40 reports/s; the app's token bucket (requests_per_s 8, below
    the node's 10/s app limit) holds every request, pose lookups included, to 8/s plus its burst, and a
    429 from the node backs it off further."""
    labels = {f"l{i}": f"s{i}" for i in range(20)}
    node = ChaosNode(seed=5, subjects=tuple(labels.values()))
    try:
        cfg = stress_config(node, reports={"subjects": labels, "min_interval_s": 0.5, "pose_wait_ms": 0})
        app = App(cfg, token="t", source=ChaosSource(cfg.camera, 2, CameraFaults(), fps=30),
                  detector=ChaosDetector(cfg.detector, 2, DetectorFaults(), tuple(labels)))
        app.start()
        try:
            wait_for(lambda: app.health.counters["accepted"] >= 5, 15)
            before = sum(node.outcomes.values())
            t0 = time.monotonic()
            time.sleep(10)
            rate = (sum(node.outcomes.values()) - before) / (time.monotonic() - t0)
        finally:
            assert app.shutdown()
        burst = app.publisher.api.bucket.burst
        write_result("limit-report-rate", {"requests_per_s": round(rate, 2), "limit": 8.0, "burst": burst,
                                           "accepted": app.health.counters["accepted"]})
        # The watcher's own client has its own bucket (picture, cameras: a few per minute).
        assert app.health.counters["accepted"] >= 20 and 4.0 <= rate <= 8.0 + burst / 10 + 1.0
    finally:
        node.close()


def test_limit_a_full_queue_drops_the_oldest_and_the_detector_sees_fresh_frames() -> None:
    """A detector slower than the camera (5 fps against 60): the bounded queue drops the oldest frames,
    never blocks the camera, and every frame the detector takes is younger than max_frame_age_s."""
    node = ChaosNode(seed=7)
    try:
        cfg = stress_config(node)
        app = App(cfg, token="t", source=ChaosSource(cfg.camera, 3, CameraFaults(), fps=60),
                  detector=ChaosDetector(cfg.detector, 3, DetectorFaults(slow=1.0), slow_s=0.2))
        app.start()
        try:
            time.sleep(6)
        finally:
            assert app.shutdown()
        c = app.health.counters
        waits = app.metrics.snapshot()["queue_wait_ms"]
        write_result("limit-queue-full", {"frames": c["frames"], "detected": c["frames-detected"],
                                          "dropped_oldest": app.queue.dropped_oldest,
                                          "stale": c["dropped:stale-frame"], "queue_wait_max_ms": waits["max"]})
        assert c["frames"] >= 300 and app.queue.dropped_oldest >= c["frames"] - c["frames-detected"] - 10
        assert waits["max"] <= 500.0 + 50.0
    finally:
        node.close()


# --- randomised faults -----------------------------------------------------------------------------------

def token_chaos(path: Path, node: ChaosNode, stop: threading.Event, rng_seed: int) -> None:
    """The token file deleted, rotated (the node then accepts only the new token) or garbage."""
    import random  # noqa: PLC0415

    rng = random.Random(rng_seed)
    n = 0
    while not stop.wait(rng.uniform(0.3, 1.5)):
        action = rng.choice(["delete", "rotate", "garbage", "rotate"])
        if action == "delete":
            path.unlink(missing_ok=True)
        elif action == "garbage":
            path.write_text("two tokens\n")
            path.chmod(0o640)
        else:
            n += 1
            path.write_text(f"tok{n}\n")
            path.chmod(0o640)
            with node.lock:
                node.tokens = {f"tok{n}"}


fault_mix = st.fixed_dictionaries({
    "camera": st.builds(CameraFaults, none=st.floats(0, 0.2), error=st.floats(0, 0.1), stall=st.floats(0, 0.01),
                        open_error=st.floats(0, 0.5), future=st.floats(0, 0.05), old=st.floats(0, 0.05)),
    "detector": st.builds(DetectorFaults, error=st.floats(0, 0.3), slow=st.floats(0, 0.05), junk=st.floats(0, 0.3),
                          many=st.floats(0, 0.02), open_error=st.floats(0, 0.5)),
    "node": st.builds(NodeFaults, problem=st.floats(0, 0.3), drop=st.floats(0, 0.1), slow=st.floats(0, 0.1),
                      garbage=st.floats(0, 0.1), pose_unavailable=st.floats(0, 0.3)),
    "tokens": st.booleans(),
    "seed": st.integers(0, 2**16),
})


@seed(20261208)
@settings(max_examples=8, deadline=None, database=None, suppress_health_check=list(HealthCheck))
@given(fault_mix)
def test_random_fault_interleavings_never_crash_leak_or_stick(tmp_path_factory: pytest.TempPathFactory,
                                                              mix: dict[str, Any]) -> None:
    """Any mix of camera, detector, node and token faults: no worker dies, every report is valid and
    timely, readiness shows the fault, and once the faults stop the app recovers by itself (no stuck
    state), releasing every thread and fd."""
    tmp = tmp_path_factory.mktemp("tok")
    token = tmp / "token"
    token.write_text("t\n")
    token.chmod(0o640)
    threads0, fds0 = threading.active_count(), fds()
    node = ChaosNode(seed=mix["seed"], faults=mix["node"])
    stop = threading.Event()
    try:
        cfg = stress_config(node, node={"token_file": str(token)})
        source = ChaosSource(cfg.camera, mix["seed"], mix["camera"], fps=60, stall_s=2.5)
        detector = ChaosDetector(cfg.detector, mix["seed"], mix["detector"], ("target", "other"))
        app = App(cfg, source=source, detector=detector)
        chaos = threading.Thread(target=token_chaos, args=(token, node, stop, mix["seed"]), daemon=True)
        app.start()
        try:
            if mix["tokens"]:
                chaos.start()
            degraded_seen = False
            t0 = time.monotonic()
            while time.monotonic() - t0 < 5.0:
                degraded_seen |= not app.supervise_once()["ready"]
                time.sleep(0.25)
            stop.set()
            if chaos.is_alive():
                chaos.join()
            # The faults stop: a valid token, a healthy camera, detector and node.
            token.write_text("final\n")
            token.chmod(0o640)
            with node.lock:
                node.tokens, node.chaos = {"final"}, False
            source.chaos = detector.chaos = False
            accepted = app.health.counters["accepted"]
            # The longest pause a 5 s fault run can leave: a 403 pauses publishing 60 s (by design: the
            # mission does not grant it; NOT_PERMITTED_PAUSE_S), the backoff caps are 30 s.
            recovered = wait_for(lambda: app.supervise_once()["ready"]
                                 and app.health.counters["accepted"] > accepted, 75)
            assert recovered, app.status()["reasons"]
            assert degraded_seen or not any(vars(mix["camera"]).values())
        finally:
            assert app.shutdown(), "a worker did not stop"
        assert source.opened - source.closed in (0,) and detector.opened - detector.closed in (0,)
        check_reports(node, cfg.reports.max_age_s)
        assert len(app.health.counters) < 80, sorted(app.health.counters)  # clamped keys: bounded
    finally:
        stop.set()
        node.close()
    threads, nfds = settle(threads0, fds0)
    assert threads <= threads0 and nfds <= fds0 + 2, (threads0, threads, fds0, nfds)


def test_sigterm_mid_frame_stops_cleanly_and_a_restart_publishes_again(tmp_path: Path) -> None:
    """The service process under SIGTERM while frames flow: exit 0 within the unit's stop timeout, the
    status file says stopped; started again, it publishes again (new run id: no idempotency clash)."""
    node = ChaosNode(seed=11)
    try:
        token = tmp_path / "token"
        token.write_text("t\n")
        token.chmod(0o640)
        status = tmp_path / "status.json"
        config = tmp_path / "config.yaml"
        config.write_text(yaml.safe_dump({
            "node": {"url": node.url, "token_file": str(token)},
            "camera": {"backend": "synthetic", "camera_id": "front", "width": 320, "height": 240, "fps": 30},
            "detector": {"backend": "mock"},
            "reports": {"subjects": {"target": "red"}, "min_interval_s": 0.5, "pose_wait_ms": 50},
            "status": {"path": str(status), "interval_s": 0.5}}))
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
        stops = []
        for _ in range(2):
            before = len(node.reports)
            proc = subprocess.Popen([sys.executable, "-X", "dev", "-m", "swarm_payload", "--config", str(config)],
                                    env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                assert wait_for(lambda b=before: len(node.reports) >= b + 3, 20), "no report published"
                time.sleep(0.137)  # mid-frame at 30 fps
                t0 = time.monotonic()
                proc.send_signal(signal.SIGTERM)
                code = proc.wait(timeout=20)
                stops.append(round(time.monotonic() - t0, 2))
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                assert proc.stderr is not None
                err = proc.stderr.read().decode()
                proc.stderr.close()
            assert code == 0, err[-2000:]
            assert "Traceback" not in err, err[-2000:]
            final = yaml.safe_load(status.read_text())
            assert final["stopped"] is True and final["ready"] is False
        write_result("sigterm-restart", {"stop_s": stops})
        assert max(stops) < 10.0
        check_reports(node, 5.0)
    finally:
        node.close()


# --- the long run ----------------------------------------------------------------------------------------

SOAK_FRAMES = int(os.environ.get("SWARM_PAYLOAD_SOAK_FRAMES", "100000"))


def test_soak_100k_frames_with_faults_bounded_memory_threads_and_fds() -> None:
    """100k synthetic frames as fast as the pipeline takes them, with a low-rate mix of every fault: the
    traced Python memory between the middle and the end does not grow (no per-frame leak), RSS, threads
    and fds stay flat, and once the faults stop the app is ready and publishing."""
    threads0, fds0 = threading.active_count(), fds()
    node = ChaosNode(seed=13, faults=NodeFaults(problem=0.05, drop=0.01, slow=0.01, garbage=0.01,
                                                 pose_unavailable=0.05))
    tracemalloc.start(1)
    samples = [sample("start")]
    try:
        cfg = stress_config(node, pipeline={"max_frame_age_s": 0.5})
        source = ChaosSource(cfg.camera, 13, CameraFaults(none=0.01, error=0.0005, stall=0.00001, open_error=0.2,
                                                          future=0.001, old=0.001), fps=0, stall_s=2.5)
        detector = ChaosDetector(cfg.detector, 13, DetectorFaults(error=0.002, junk=0.01, many=0.0005,
                                                                  open_error=0.2), ("target", "other"), many_n=200)
        app = App(cfg, token="t", source=source, detector=detector)
        app.start()
        t0 = time.monotonic()
        try:
            mid_done = False
            while app.health.counters["frames"] < SOAK_FRAMES:
                app.supervise_once()
                if not mid_done and app.health.counters["frames"] >= SOAK_FRAMES // 2:
                    gc.collect()
                    samples.append(sample("middle"))
                    mid_done = True
                assert time.monotonic() - t0 < 900, "soak too slow"
                time.sleep(0.2)
            gc.collect()
            samples.append(sample("end"))
            node.chaos = source.chaos = detector.chaos = False
            accepted = app.health.counters["accepted"]
            assert wait_for(lambda: app.supervise_once()["ready"] and app.health.counters["accepted"] > accepted, 45)
        finally:
            assert app.shutdown()
        wall = time.monotonic() - t0
        c = app.health.counters
        result = {"frames": c["frames"], "detected": c["frames-detected"], "accepted": c["accepted"],
                  "wall_s": round(wall, 1), "fps": round(c["frames"] / wall), "samples": samples,
                  "counters": dict(sorted(c.items()))}
        write_result("soak-100k", result)
        mid, end = samples[1], samples[2]
        assert end["traced_kb"] - mid["traced_kb"] < 1024, samples  # no per-frame growth (50k frames)
        assert end["rss_kb"] - mid["rss_kb"] < 16 * 1024, samples
        check_reports(node, cfg.reports.max_age_s)
    finally:
        tracemalloc.stop()
        node.close()
    threads, nfds = settle(threads0, fds0)
    assert threads <= threads0 and nfds <= fds0 + 2


# --- budgets ---------------------------------------------------------------------------------------------

def test_budget_app_overhead_per_frame_at_30_fps() -> None:
    """The benchmark's own measurement at 30 fps 1280x720 (synthetic + mock): this code's cost per frame,
    with the backends' blocking time taken out, stays under 2 ms at p99 on each device thread."""
    cfg = make_config(**bench.default_config_data(30.0, 1280, 720))  # type: ignore[arg-type]
    result = bench.run(cfg, 10.0)
    write_result("budget-overhead", {"overhead_ms": result["overhead_ms"], "fps": result["fps"],
                                     "cpu_pct_of_one_core": result["cpu_pct_of_one_core"]})
    assert result["clean_shutdown"] and result["fps"]["camera"] >= 28.5
    assert result["overhead_ms"]["camera_step"]["p99"] < 2.0
    assert result["overhead_ms"]["detector_step"]["p99"] < 2.0


def test_budget_no_per_frame_allocation_growth() -> None:
    """Traced Python allocations after 5 000 frames and after 25 000 differ by less than 256 kB: nothing
    is kept per frame (histograms are fixed buckets, queues and per-subject lists bounded)."""
    node = ChaosNode(seed=17)
    tracemalloc.start(1)
    try:
        cfg = stress_config(node)
        app = App(cfg, token="t", source=ChaosSource(cfg.camera, 17, CameraFaults(), fps=0),
                  detector=ChaosDetector(cfg.detector, 17, DetectorFaults(), ("target", "other")))
        app.start()
        try:
            wait_for(lambda: app.health.counters["frames"] >= 5000, 120)
            gc.collect()
            a = tracemalloc.get_traced_memory()[0]
            wait_for(lambda: app.health.counters["frames"] >= 25000, 300)
            gc.collect()
            b = tracemalloc.get_traced_memory()[0]
        finally:
            assert app.shutdown()
        write_result("budget-allocation", {"traced_growth_kb_20k_frames": round((b - a) / 1024, 1)})
        assert b - a < 256 * 1024
    finally:
        tracemalloc.stop()
        node.close()


def test_budget_a_slow_node_never_blocks_the_detector() -> None:
    """Every node request slower than the client's timeout: the detector keeps pace with the camera and
    its own per-frame overhead stays small (offer() takes a lock for a few dict operations, nothing else)."""
    node = ChaosNode(seed=19, faults=NodeFaults(slow=1.0), slow_s=0.8)
    try:
        cfg = stress_config(node, camera={"fps": 30})
        app = App(cfg, token="t", source=ChaosSource(cfg.camera, 19, CameraFaults(), fps=30),
                  detector=ChaosDetector(cfg.detector, 19, DetectorFaults(), ("target", "other")))
        app.start()
        try:
            time.sleep(8)
        finally:
            assert app.shutdown()
        c = app.health.counters
        over = app.metrics.snapshot()["detector_overhead_ms"]
        write_result("budget-slow-node", {"frames": c["frames"], "detected": c["frames-detected"],
                                          "detector_overhead_p99_ms": over["p99"]})
        assert c["frames-detected"] >= 0.95 * c["frames"] and over["p99"] <= 2.0
    finally:
        node.close()


# --- the real node ---------------------------------------------------------------------------------------

def test_e2e_with_faults_and_a_node_restart_reports_are_accepted_and_geolocated() -> None:
    """The node's own code (the conformance node) with junk detections and camera faults on the app's
    side, and a restart of the node's API mid-run: no report is refused as malformed, reports are
    accepted before and after the restart, and the node paired each with its pose (the ray)."""
    try:
        from swarm.apps import conformance  # noqa: PLC0415
        from swarm.config import CameraConfig as NodeCamera  # noqa: PLC0415
        from swarm.mission.app_policy import AppGrant, AppsPolicy  # noqa: PLC0415
    except ImportError as error:  # required: a missing export is a failure, never a skip
        pytest.fail(f"the orchestrator export (integ/apiv2-on-db14b24f) is not importable: {error}")
    from swarm_payload._vendor import swarm_apps_v2 as v2  # noqa: PLC0415

    policy = AppsPolicy({"payload": AppGrant(publish_kinds=("bearing_sighting.v1",))},
                        subjects=(conformance.parse_subject("landing_pad.v1:red:size_m=2,capacity=2"),), explicit=True)
    node = conformance.ConformanceNode(policy, pose_hz=20.0, cameras=(NodeCamera(
        id="front", pitch_deg=0.0, hfov_deg=90.0, vfov_deg=60.0, width_px=1280, height_px=720),))
    node.start()
    try:
        cfg = make_config(node={"url": node.base_url}, camera={"fps": 20, "width": 1280, "height": 720},
                          reports={"subjects": {"target": "red"}, "min_interval_s": 0.5, "ttl_s": 30})
        source = ChaosSource(cfg.camera, 23, CameraFaults(none=0.05, error=0.01, future=0.02, old=0.02), fps=20)
        detector = ChaosDetector(cfg.detector, 23, DetectorFaults(error=0.05, junk=0.2), ("target",))
        app = App(cfg, token=node.tokens["payload"], source=source, detector=detector)
        app.start()
        try:
            c = app.health.counters
            assert wait_for(lambda: c["accepted"] >= 5, 40), dict(c)
            node.restart_api()
            after = c["accepted"]
            assert wait_for(lambda: c["accepted"] >= after + 5, 60), dict(c)
            reader = v2.Client(node.base_url, node.tokens["payload"])
            listed = reader.list_reports()["reports"]
            assert listed
            for item in listed[:5]:
                report = reader.get_report(item["report_id"])
                assert report["pose_used"]["mono_ns"] == report["captured_at"]["mono_ns"], report
        finally:
            assert app.shutdown()
        bad = {k: v for k, v in c.items() if k.startswith("refused:") and k.split(":")[1] in
               ("invalid-field", "invalid-json", "unknown-field", "unknown-kind", "invalid-measurement")}
        write_result("e2e-faults-restart", {"counters": dict(sorted(c.items()))})
        assert not bad, bad
    finally:
        node.stop()


def test_clamped_nan_free_numbers_in_reports() -> None:
    """Sanity on the report numbers the soak produced: angles finite (NaN never reaches the wire)."""
    node = ChaosNode(seed=29)
    try:
        cfg = stress_config(node)
        app = App(cfg, token="t", source=ChaosSource(cfg.camera, 29, CameraFaults(), fps=60),
                  detector=ChaosDetector(cfg.detector, 29, DetectorFaults(junk=0.5), ("target", "other")))
        app.start()
        try:
            wait_for(lambda: len(node.reports) >= 10, 20)
        finally:
            assert app.shutdown()
        for r in node.reports:
            for k, v in r.report["body"].items():
                assert not (isinstance(v, float) and not math.isfinite(v)), (k, v)
        check_reports(node, cfg.reports.max_age_s)
    finally:
        node.close()

