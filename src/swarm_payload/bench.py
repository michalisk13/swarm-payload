"""`python -m swarm_payload.bench`: the real pipeline for a fixed time, measured stage by stage.

It runs the App exactly as the service does (the same workers, queue, publisher and watcher) and wraps
the stage boundaries from outside, so the numbers are of the code that flies and the same script runs on
the laptop (synthetic camera, mock detector) and, unchanged, on the Pi (`--config` with picamera2 and
hailo). By default the node is a stub on an ephemeral loopback port that accepts every report, so a
benchmark never puts a report into the swarm; `--real-node` uses the node and token of the config.

What it reports (JSON on stdout or `--out`, plus a short table on stderr):

- per-stage latency p50/p95/p99/max in ms: camera read, queue wait (receipt -> detector), detect
  (for the Hailo backend, inference alone too), offer -> accepted, capture -> accepted, and capture ->
  accepted less the configured pose wait (the part that is ours, not the node's pose rule);
- the app's own per-frame overhead: camera and detector step time with the source read and the detect
  call taken out (what this code costs per frame, whatever the backends cost);
- sustained fps, frames detected, drops by reason, reports accepted;
- CPU seconds per thread, RSS, thread and fd counts sampled every second, and GC pauses.

Exit status 0 when the run completed, 2 when it could not start (bad config, missing device). It
judges nothing: the acceptance thresholds are applied by the stress suite and docs/bench-pi.md.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import urlsplit

MS = 1e6  # ns per ms


def percentiles(values: list[float]) -> dict[str, float | int]:
    """p50/p95/p99/max (nearest rank) of a sample, rounded to 3 decimals; {"n": 0} when empty."""
    if not values:
        return {"n": 0}
    s = sorted(values)

    def rank(p: float) -> float:
        return s[min(len(s) - 1, max(0, round(p / 100 * len(s) + 0.5) - 1))]

    return {"n": len(s), "p50": round(rank(50), 3), "p95": round(rank(95), 3), "p99": round(rank(99), 3),
            "max": round(s[-1], 3)}


class StubNode:
    """A loopback API v2 stand-in that accepts everything: the pose is always valid, every report is
    201. It measures this app, not the node; the conformance tests exercise the real node."""

    CAMERA: ClassVar[dict[str, Any]] = {
        "id": "front", "mount": {"roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 0.0, "offset_m": [0, 0, 0]},
        "intrinsics": {"hfov_deg": 90.0, "vfov_deg": 60.0, "width_px": 1280, "height_px": 720},
        "attitude_sigma_deg": 1.0}

    def __init__(self, subjects: list[str], camera_id: str, mount: dict[str, float]) -> None:
        camera = {**self.CAMERA, "id": camera_id, "mount": {**self.CAMERA["mount"], **mount}}
        answers: dict[str, tuple[int, Any, dict[str, str]]] = {
            "/api/v2/pose": (200, {"position": {"valid": True}, "attitude": {"valid": True}}, {}),
            "/api/v2/reports": (201, {"report_id": "x", "state": "pending"}, {}),
            "/api/v2/self/cameras": (200, {"cameras": [camera], "convention": {}}, {}),
            "/api/v2/picture": (200, {"mission": {"subjects": {"landing_pad.v1": [{"id": s} for s in subjects]}}},
                                {"X-Swarm-API-Version": "2.0.0-beta.2"}),
        }
        self.posts = 0

        node = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                return None

            def _answer(self) -> None:
                path = urlsplit(self.path).path
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                if path == "/api/v2/stream":  # an event stream that ends at once: the watcher resumes later
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status, payload, extra = answers.get(path, (404, {"code": "not-found", "status": 404}, {}))
                if path == "/api/v2/reports":
                    node.posts += 1
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json" if status < 400 else "application/problem+json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in extra.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            do_GET = _answer
            do_POST = _answer

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._thread = threading.Thread(target=self.server.serve_forever, name="stub-node", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _proc_status() -> dict[str, int]:
    """RSS (kB), threads and open fds of this process, from /proc (Linux: the laptop and the Pi)."""
    out = {"rss_kb": 0, "threads": threading.active_count(), "fds": 0}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                out["rss_kb"] = int(line.split()[1])
            elif line.startswith("Threads:"):
                out["os_threads"] = int(line.split()[1])
        out["fds"] = len(os.listdir("/proc/self/fd"))
    except OSError:
        pass
    return out


def _thread_cpu_s() -> dict[str, float]:
    """CPU seconds (user + system) per named Python thread, from /proc/self/task/<tid>/stat."""
    tick = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
    out: dict[str, float] = {}
    for t in threading.enumerate():
        tid = t.native_id
        if tid is None:
            continue
        try:
            fields = Path(f"/proc/self/task/{tid}/stat").read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        out[t.name] = out.get(t.name, 0.0) + (int(fields[11]) + int(fields[12])) / tick
    return out


class GcPauses:
    def __init__(self) -> None:
        self.pauses_ms: list[float] = []
        self._t0 = 0

    def __call__(self, phase: str, info: dict[str, Any]) -> None:
        if phase == "start":
            self._t0 = time.perf_counter_ns()
        elif self._t0:
            self.pauses_ms.append((time.perf_counter_ns() - self._t0) / MS)
            self._t0 = 0


class Probe:
    """The stage boundaries, recorded from wrappers around the App's own objects (thread-safe appends)."""

    def __init__(self, pose_wait_ms: int) -> None:
        self.pose_wait_ms = pose_wait_ms
        self.read_ms: list[float] = []
        self.queue_ms: list[float] = []
        self.detect_ms: list[float] = []
        self.infer_ms: list[float] = []
        self.offer_to_accepted_ms: list[float] = []
        self.capture_to_accepted_ms: list[float] = []
        self.overhead_camera_ms: list[float] = []
        self.overhead_detector_ms: list[float] = []
        self._offered: dict[int, int] = {}  # capture_mono_ns -> offer time
        self._local = threading.local()
        self._lock = threading.Lock()

    def wrap(self, app: Any) -> None:  # noqa: PLR0915  (one closure per wrapped boundary)
        source, detector, publisher, api = app.camera.source, app.detector.detector, app.publisher, app.publisher.api
        read, detect, offer, publish, get = source.read, detector.detect, publisher.offer, api.publish, app.queue.get
        camera_step, detector_step = app.camera.step, app.detector.step
        local, probe = self._local, self

        def timed_read(timeout_s: float) -> Any:
            t0 = time.perf_counter_ns()
            frame = read(timeout_s)
            local.inner += time.perf_counter_ns() - t0
            if frame is not None:
                local.had_frame = True
                probe.read_ms.append((time.perf_counter_ns() - t0) / MS)
            return frame

        def timed_get(timeout_s: float) -> Any:
            t0 = time.perf_counter_ns()
            try:
                return get(timeout_s)
            finally:
                local.inner += time.perf_counter_ns() - t0

        def timed_detect(frame: Any) -> Any:
            t0 = time.perf_counter_ns()
            probe.queue_ms.append((time.monotonic_ns() - frame.received_mono_ns) / MS)
            try:
                return detect(frame)
            finally:
                spent = time.perf_counter_ns() - t0
                local.inner += spent
                local.had_frame = True
                probe.detect_ms.append(spent / MS)
                infer = getattr(detector, "last_infer_s", None)
                if isinstance(infer, float):
                    probe.infer_ms.append(infer * 1e3)

        def timed_offer(s: Any) -> None:
            with probe._lock:
                probe._offered.setdefault(s.capture_mono_ns, time.monotonic_ns())
                if len(probe._offered) > 4096:  # bounded: the oldest offers have long been decided
                    for k in sorted(probe._offered)[:2048]:
                        del probe._offered[k]
            offer(s)

        def timed_publish(report: dict[str, Any], key: str) -> Any:
            answer = publish(report, key)
            now = time.monotonic_ns()
            captured = report["captured_at"]["mono_ns"]
            with probe._lock:
                offered = probe._offered.get(captured)
            probe.capture_to_accepted_ms.append((now - captured) / MS)
            if offered is not None:
                probe.offer_to_accepted_ms.append((now - offered) / MS)
            return answer

        def stepper(step: Callable[[], Any], into: list[float]) -> Callable[[], Any]:
            def timed_step() -> Any:
                local.inner, local.had_frame = 0, False
                t0 = time.perf_counter_ns()
                result = step()
                if local.had_frame:
                    into.append((time.perf_counter_ns() - t0 - local.inner) / MS)
                return result
            return timed_step

        source.read, detector.detect = timed_read, timed_detect
        publisher.offer, api.publish = timed_offer, timed_publish
        app.queue.get = timed_get
        app.camera.step = stepper(camera_step, self.overhead_camera_ms)
        app.detector.step = stepper(detector_step, self.overhead_detector_ms)


@contextmanager
def _gc_watch() -> Iterator[GcPauses]:
    watch = GcPauses()
    gc.callbacks.append(watch)
    try:
        yield watch
    finally:
        gc.callbacks.remove(watch)


def default_config_data(fps: float, width: int, height: int) -> dict[str, Any]:
    return {
        "node": {"url": "http://127.0.0.1:5000", "token_file": "/nonexistent/token"},
        "camera": {"backend": "synthetic", "camera_id": "front", "width": width, "height": height, "fps": fps},
        "detector": {"backend": "mock", "mock": {"label": "target", "every_n": 1}},
        "reports": {"subjects": {"target": "red"}, "min_interval_s": 0.5},
        "status": {"path": None},
    }


def run(cfg: Any, duration_s: float, *, real_node: bool = False, token: str | None = None,
        sample_s: float = 1.0) -> dict[str, Any]:
    """Run the app for `duration_s` and return the measurements (see the module docstring)."""
    from dataclasses import replace  # noqa: PLC0415

    from .app import App  # noqa: PLC0415

    stub = None
    if not real_node:
        stub = StubNode(sorted(set(cfg.reports.subjects.values())), cfg.camera.camera_id,
                        {"roll_deg": cfg.camera.mount.roll_deg, "pitch_deg": cfg.camera.mount.pitch_deg,
                         "yaw_deg": cfg.camera.mount.yaw_deg})
        cfg = replace(cfg, node=replace(cfg.node, url=stub.url), status=replace(cfg.status, path=None))
        token = token or "bench"
    app = App(cfg, token=token)
    probe = Probe(cfg.reports.pose_wait_ms)
    probe.wrap(app)
    samples: list[dict[str, Any]] = []
    start_status = _proc_status()
    cpu0 = _thread_cpu_s()
    with _gc_watch() as gcw:
        t0 = time.monotonic()
        app.start()
        try:
            while (elapsed := time.monotonic() - t0) < duration_s:
                time.sleep(min(sample_s, duration_s - elapsed))
                samples.append({"t_s": round(time.monotonic() - t0, 2), **_proc_status(),
                                "frames": app.health.counters["frames"]})
            cpu1 = _thread_cpu_s()
            wall = time.monotonic() - t0
        finally:
            clean = app.shutdown()
            if stub is not None:
                stub.close()
    counters = dict(app.health.counters)
    drops = {k: v for k, v in counters.items() if k.startswith(("dropped", "superseded", "skipped", "ignored"))}
    drops["dropped:queue-full(oldest)"] = app.queue.dropped_oldest
    pose_wait = cfg.reports.pose_wait_ms
    wall_fps = counters.get("frames", 0) / wall
    # A run that measured nothing is a failure, never a pass: no camera, no accelerator, a dead worker.
    failures = []
    if counters.get("frames", 0) == 0:
        failures.append(f"no frames from the {cfg.camera.backend} camera (missing, or not delivering)")
    elif wall_fps < 0.9 * cfg.camera.fps:
        failures.append(f"camera {wall_fps:.1f} fps is below 90 % of the configured {cfg.camera.fps:g}")
    if counters.get("frames-detected", 0) == 0:
        failures.append(f"the {cfg.detector.backend} detector processed no frame")
    if cfg.detector.backend == "hailo" and not probe.infer_ms:
        failures.append("no Hailo inference was timed (no device, or the model did not open)")
    if counters.get("frames-detected", 0) and not counters.get("accepted", 0) + counters.get("coalesced", 0):
        failures.append("no report was accepted (nothing reached the node: pose wait, subjects, token)")
    if not clean:
        failures.append("a worker did not stop")
    return {
        "verdict": "FAIL" if failures else "PASS",
        "failures": failures,
        "detector_info": getattr(app.detector.detector, "info", None),
        "schema": "swarm-payload-bench/1",
        "host": {"machine": platform.machine(), "node": platform.node(), "python": platform.python_version(),
                 "cpus": os.cpu_count()},
        "config": {"camera": cfg.camera.backend, "detector": cfg.detector.backend, "fps": cfg.camera.fps,
                   "size": [cfg.camera.width, cfg.camera.height], "pose_wait_ms": pose_wait,
                   "node": "real" if real_node else "stub"},
        "duration_s": round(wall, 3),
        "fps": {"configured": cfg.camera.fps, "camera": round(counters.get("frames", 0) / wall, 2),
                "detected": round(counters.get("frames-detected", 0) / wall, 2)},
        "frames": {"read": counters.get("frames", 0), "detected": counters.get("frames-detected", 0)},
        "drops": drops,
        "reports": {"accepted": counters.get("accepted", 0), "posted": None if stub is None else stub.posts},
        "latency_ms": {
            "camera_read": percentiles(probe.read_ms),
            "queue_wait": percentiles(probe.queue_ms),
            "detect": percentiles(probe.detect_ms),
            "inference": percentiles(probe.infer_ms),
            "offer_to_accepted": percentiles(probe.offer_to_accepted_ms),
            "capture_to_accepted": percentiles(probe.capture_to_accepted_ms),
            "capture_to_accepted_less_pose_wait": percentiles(
                [v - pose_wait for v in probe.capture_to_accepted_ms]),
        },
        "overhead_ms": {"camera_step": percentiles(probe.overhead_camera_ms),
                        "detector_step": percentiles(probe.overhead_detector_ms)},
        "cpu_s_per_thread": {k: round(v - cpu0.get(k, 0.0), 3) for k, v in sorted(cpu1.items())},
        "cpu_pct_of_one_core": round(100 * sum(cpu1.get(k, 0.0) - cpu0.get(k, 0.0) for k in cpu1) / wall, 1),
        "gc": {"collections": len(gcw.pauses_ms), "pause_ms": percentiles(gcw.pauses_ms)},
        "process": {"start": start_status, "end": _proc_status(), "samples": samples},
        "status_metrics": app.status().get("metrics"),
        "clean_shutdown": clean,
        "counters": counters,
    }


def table(result: dict[str, Any]) -> str:
    rows = [f"{result['config']['camera']}+{result['config']['detector']} {result['config']['size']} "
            f"@{result['config']['fps']} fps, {result['duration_s']} s, node {result['config']['node']}",
            f"fps camera {result['fps']['camera']}  detected {result['fps']['detected']}  "
            f"accepted {result['reports']['accepted']}  cpu {result['cpu_pct_of_one_core']}% of one core",
            f"{'stage (ms)':38} {'n':>7} {'p50':>9} {'p95':>9} {'p99':>9} {'max':>9}"]
    for group in ("latency_ms", "overhead_ms"):
        for name, p in result[group].items():
            if p.get("n"):
                rows.append(f"{name:38} {p['n']:>7} {p['p50']:>9} {p['p95']:>9} {p['p99']:>9} {p['max']:>9}")
    end = result["process"]["end"]
    rows.append(f"rss {end['rss_kb']} kB  threads {end['threads']}  fds {end['fds']}  "
                f"gc {result['gc']['collections']} (max {result['gc']['pause_ms'].get('max', 0)} ms)")
    rows.append("drops " + ", ".join(f"{k}={v}" for k, v in sorted(result["drops"].items()) if v) or "drops none")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m swarm_payload.bench", description=__doc__.splitlines()[0]
                                     if __doc__ else None)
    parser.add_argument("--config", type=Path, help="the app's YAML (default: synthetic camera, mock detector)")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--fps", type=float, help="override camera.fps")
    parser.add_argument("--size", help="override camera WxH, e.g. 1280x720")
    parser.add_argument("--real-node", action="store_true",
                        help="publish to the config's node with its token (puts reports into the swarm)")
    parser.add_argument("--out", type=Path, help="write the JSON here (default: stdout)")
    args = parser.parse_args(argv)

    from dataclasses import replace  # noqa: PLC0415

    from . import logs  # noqa: PLC0415
    from .config import ConfigError, load, parse  # noqa: PLC0415
    from .node import load_token  # noqa: PLC0415

    try:
        cfg = load(args.config) if args.config else parse(default_config_data(args.fps or 30.0, 1280, 720))
        if args.fps or args.size:
            w, h = (int(v) for v in args.size.lower().split("x")) if args.size else (cfg.camera.width,
                                                                                     cfg.camera.height)
            cfg = replace(cfg, camera=replace(cfg.camera, fps=args.fps or cfg.camera.fps, width=w, height=h))
        token = load_token(cfg.node.token_file) if args.real_node else None
    except (ConfigError, ValueError) as error:
        print(f"bench: {error}", file=sys.stderr)
        return 2
    logs.setup("WARNING")
    try:
        result = run(cfg, args.duration, real_node=args.real_node, token=token)
    except Exception as error:  # the hardware or the node is missing: say so, never a silent pass
        print(f"bench: FAILED to run: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    data = json.dumps(result, indent=1, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(data + "\n")
    else:
        print(data)
    print(table(result), file=sys.stderr)
    print(f"bench: {result['verdict']}" + "".join(f"\n  - {f}" for f in result["failures"]), file=sys.stderr)
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
