"""Wiring and supervision: the worker threads, readiness, the status file, systemd, clean shutdown.

    camera ──> FrameQueue (bounded, drop-oldest) ──> detector ──> [confirm] ──> [gate] ──> Publisher ──> node API v2
                                                        │         watcher (picture, cameras, events) ──┘
                                                        └──> video out (one slot; only when enabled)
    gimbal keeper (only with a `gimbal:` section) ── opens and closes the gate

Optional parts, all off unless configured:

- `gimbal:` the keeper (gimbal.py) sets and confirms the SIYI gimbal's mode and pitch; until it has, and
  whenever it no longer can, readiness is degraded (`starting:gimbal`, `gimbal`) and the gate drops every
  sighting (counted `dropped:gimbal-unconfirmed`): a camera at another angle gives wrong bearings.
- `video_out:` the picture with the detections drawn goes to video out (videofeed.py, videoout.py). It
  never slows detection and never changes readiness; its counters are in the status under `video_out`.
- the detection log (detectionlog.py; on only as a systemd service, which gives it a directory): every picture's
  boxes and times on the SD card, for the analysis after a flight. Its own thread; it never changes readiness.
- `guidance:` every detected frame also goes to the node's local target stream, which a standoff is steered
  on (guidance_link.py): one slot, its own worker, readiness reasons `guidance:*`.

Each worker runs `step()` in a loop that catches every exception (logged, counted, backed off), so a
fault degrades readiness instead of ending the thread. The supervisor (the main thread) writes the
status file, pings the systemd watchdog only while the device workers keep beating (a call wedged in
a driver cannot be interrupted from Python, so systemd restarts the service instead), and on stop
joins the workers, whose own threads release the camera and the accelerator.
"""

from __future__ import annotations

import logging
import math
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import thermal
from .accelerator import RecoveryClient
from .cameras import make_source
from .config import Config, gimbal_stabilisation
from .detectionlog import DetectionLog, default_directory
from .detectors import make_detector
from .filters import Confirmation
from .framequeue import FrameQueue
from .gimbal import Airframe, GimbalKeeper, SightingGate
from .gimbal_stream import AttitudeStream
from .groundgate import HeightSource
from .guidance_link import GuidanceLink
from .health import Health, sd_notify, write_status
from .logs import log
from .metrics import Metrics
from .model import CameraAttitude, Detection, Detector, Frame, FrameSource
from .node import NodeApi, NodeError, TokenSource, load_token
from .pipeline import CameraStage, DetectorStage, SightingSink
from .publisher import NodeContext, Publisher
from .siyi import SiyiClient, Transport
from .streamhealth import StreamHealth
from .tilt import TiltFollower
from .videofeed import DetectorTap, FrameSink, VideoFeed
from .videoout import VideoOut
from .watcher import Watcher

LOG = logging.getLogger("swarm_payload")
JOIN_TIMEOUT_S = 5.0
IDLE_S = 0.05
HANG_WATCHED = ("camera", "detector", "publisher")
# Workers that may sit in a bounded network wait longer than the join: daemons, so that a silent socket
# never holds shutdown. They hold no device (the camera and the accelerator are the joined workers').
FPS_WINDOW = 26  # pictures the header's frame rate is averaged over: one second at 25 fps
# The gimbal's status fields an audit line carries (gimbal.GimbalKeeper.status): its last read-back.
GIMBAL_AUDIT_KEYS = frozenset({"state", "mode", "pitch_read_deg", "roll_read_deg", "yaw_read_deg", "pitch_measured_deg",
                               "pitch_wanted_deg", "pitch_stated", "read_mono_ns"})
DAEMON_WORKERS = ("watcher", "gimbal", "gimbal-stream", "guidance", "tilt", "height")
# The camera stage's counters that tick whenever the stream had to be opened again.
CAMERA_REOPEN_COUNTERS = ("camera-open-failed", "camera-read-failed", "camera-stall-reopen")


def gimbal_audit(status: dict[str, Any], configured_pitch_deg: float, now_ns: int) -> dict[str, Any]:
    """The gimbal's part of an audit line: its last read-back, WHEN it was read (`read_mono_ns`, the keeper's
    monotonic clock, the Pi's clock of the node's run record) and how old that is now (`read_age_ms`). The
    read-back is from the last pointing or re-check, not from the report: its age says how far the angle the ray
    was drawn with may have moved since (null: no read-back yet)."""
    fields = {k: v for k, v in status.items() if k in GIMBAL_AUDIT_KEYS}
    read = fields.get("read_mono_ns")
    fields["read_age_ms"] = None if read is None else round((now_ns - read) / 1e6, 1)
    return {"configured_pitch_deg": configured_pitch_deg, **fields}


def airframe_reader(api: NodeApi) -> Airframe:
    """The gimbal keeper's view of the node: the airframe's roll and pitch at an instant, None without a valid
    one. Its own client (one per thread); a 401 takes a rotated token for the next time."""

    def read(mono_ns: int) -> tuple[float, float] | None:
        try:
            attitude = api.pose_at(mono_ns).get("attitude")
        except NodeError as error:
            if error.problem.status == 401:
                api.refresh_token()
            return None
        if not isinstance(attitude, dict) or not attitude.get("valid"):
            return None
        roll, pitch = attitude.get("roll_deg"), attitude.get("pitch_deg")
        if not (isinstance(roll, int | float) and isinstance(pitch, int | float)
                and math.isfinite(roll) and math.isfinite(pitch)):
            return None
        return float(roll), float(pitch)

    return read


def recovery_client(cfg: Config, health: Health) -> RecoveryClient | None:
    """The Hailo's recovery by the root helper (accelerator.py): only for the real accelerator. Its clock is the
    system's monotonic one, shared with the helper process, never the app's injected clock."""
    if cfg.detector.backend != "hailo" or not cfg.detector.recovery.enabled:
        return None
    return RecoveryClient(cfg.detector.recovery, health.count)


class App:
    def __init__(self, cfg: Config, *, token: str | None = None, source: FrameSource | None = None,
                 detector: Detector | None = None, now_ns: Callable[[], int] = time.monotonic_ns,
                 sys_root: Path = thermal.SYS, video: FrameSink | None = None,
                 gimbal_connect: Callable[[], SiyiClient] | None = None,
                 gimbal_stream_connect: Callable[[], Transport] | None = None) -> None:
        self.cfg, self.sys_root, self.now_ns = cfg, sys_root, now_ns
        self.thermal = thermal.Thermal(None, None)
        self.stop = threading.Event()
        self.health = Health(lambda: now_ns() / 1e9)
        for reason in ("starting:camera", "starting:detector", "starting:node"):
            self.health.degrade(reason)
        token = token if token is not None else load_token(cfg.node.token_file)
        # Both clients share the token and re-read its file after a 401 (a rotated token needs no restart).
        self.tokens = TokenSource(token, cfg.node.token_file)
        self.metrics = Metrics()
        node = cfg.node
        # The run id keeps Idempotency-Keys unique across restarts of the app (the node keeps keys as
        # long as their records): a restarted app never collides with its previous life's keys.
        run_id = secrets.token_hex(4)
        self.context = NodeContext()
        self.queue = FrameQueue(cfg.pipeline.queue_size)
        self.publisher = Publisher(
            cfg.reports, cfg.camera.capture_sigma_us,
            NodeApi.connect(node.url, self.tokens, node.timeout_s, node.requests_per_s, lambda: now_ns() / 1e9),
            self.context, self.health, now_ns, run_id, self.metrics, cfg.camera.fps)
        self.watcher = Watcher(NodeApi.connect(node.url, self.tokens, node.timeout_s, node.requests_per_s),
                               cfg.camera, self.context, self.health, self.stop, gimbal_stabilisation(cfg.gimbal),
                               cfg.gimbal.tilt if cfg.gimbal is not None else None)
        self.stream = StreamHealth(cfg.camera.blind, self.health, now_ns)  # inside the camera stage
        self.camera = CameraStage(source or make_source(cfg.camera), self.queue, self.health, self.stop, now_ns,
                                  cfg.camera.fps, self.metrics, self.stream)
        sink: SightingSink = self.publisher
        self.gimbal: GimbalKeeper | None = None
        self.tilt: TiltFollower | None = None
        self.height: HeightSource | None = None  # guidance.ground_gate.enabled
        self.gimbal_stream = self._make_gimbal_stream(gimbal_stream_connect)  # gimbal.attitude_stream.enabled
        if cfg.gimbal is not None:
            self.gimbal = GimbalKeeper(cfg.gimbal, self.health, self.stop, now_ns, connect=gimbal_connect,
                                       disturbed=self._camera_reopens,
                                       airframe=airframe_reader(NodeApi.connect(
                                           node.url, self.tokens, node.timeout_s, node.requests_per_s)))
            # gimbal.tilt.dynamic: the pitch follows what the node asks for (tilt.py), and every sighting states
            # the pitch the gimbal read back for its frame. Off: one pitch, nothing stated, as before.
            dynamic = cfg.gimbal.tilt.dynamic
            sink = SightingGate(self.publisher, self.gimbal, self.health, self.gimbal.stamp if dynamic else None,
                                self._report_attitude if self._attitude_in_use() else None)
            if dynamic:
                self.tilt = TiltFollower(
                    cfg.gimbal.tilt, cfg.camera.camera_id,
                    NodeApi.connect(node.url, self.tokens, node.timeout_s, node.requests_per_s), self.gimbal,
                    self.health, self.stop, now_ns, cfg.gimbal.pitch_deg)
        if cfg.reports.confirm.count > 1:
            sink = Confirmation(sink, cfg.reports.confirm, self.health)  # before the gate: it sees every picture
        if video is None and cfg.video_out.enabled:
            video = VideoOut(cfg.video_out, cfg.camera.width, cfg.camera.height, now_ns=now_ns)
        self.video = video
        self.feed = VideoFeed(cfg, video, self.health, now_ns) if video is not None else None
        backend = detector or make_detector(cfg.detector)
        self.guidance: GuidanceLink | None = None
        if cfg.guidance.enabled:
            self.guidance = GuidanceLink(cfg, self.tokens, self.context, self.health, self.metrics, now_ns, self.gimbal)
            self._wire_guidance(self.guidance, now_ns)
            backend = DetectorTap(backend, self.guidance.show, now_ns)  # inside the video's tap: it goes first
        if self.feed is not None:
            backend = DetectorTap(backend, self._show, now_ns)
        directory = default_directory()
        self.detection_log: DetectionLog | None = None
        if directory is not None:
            self.detection_log = DetectionLog(directory, {
                "subjects": dict(cfg.reports.subjects), "min_confidence": cfg.reports.min_confidence,
                "airframe_mask": [[*r.rect, r.pitch_min_deg, r.pitch_max_deg, r.touching_edge]
                                  for r in cfg.reports.airframe_mask],
                "min_height_m": cfg.reports.min_height_m,
                "confirm": [cfg.reports.confirm.count, cfg.reports.confirm.window_s, cfg.reports.confirm.gate],
                "camera": cfg.camera.backend, "size": [cfg.camera.width, cfg.camera.height],
                "gimbal": None if cfg.gimbal is None else [cfg.gimbal.mode, cfg.gimbal.pitch_deg]}, now_ns)
            backend = DetectorTap(backend, self.detection_log.show, now_ns)
            self._audit_reports(self.detection_log)
        self.detector = DetectorStage(backend, cfg, self.queue, sink, self.health, self.stop, now_ns, self.metrics,
                                      recovery_client(cfg, self.health))
        self._shown_ns: deque[int] = deque(maxlen=FPS_WINDOW)  # the detector's thread only
        self.threads: dict[str, threading.Thread] = {}

    def _make_gimbal_stream(self, connect: Callable[[], Transport] | None) -> AttitudeStream | None:
        """The gimbal's attitude pushed by the camera and looked up per picture (gimbal_stream.py): its own socket
        and thread. `record_only` (the default): recorded and shown, used by nothing. None: off, 0x25 is never sent."""
        gimbal = self.cfg.gimbal
        if gimbal is None or not gimbal.attitude_stream.enabled:
            return None
        return AttitudeStream(gimbal, self.health, self.now_ns, connect=connect, disturbed=self._camera_reopens,
                              record=self._record_raw)

    def _attitude_in_use(self) -> bool:
        return self.gimbal_stream is not None and not self.gimbal_stream.cfg.record_only

    def _report_attitude(self, capture_mono_ns: int) -> CameraAttitude | None:
        """The gimbal's attitude a report states: only to a node that declares it knows the field."""
        if self.gimbal_stream is None or not self.context.camera_attitude_ok:
            return None
        return self.gimbal_stream.camera_attitude(capture_mono_ns)

    def _record_raw(self, line: dict[str, Any]) -> None:
        if self.detection_log is not None:
            self.detection_log.raw(line)

    def _audit_reports(self, detection_log: DetectionLog) -> None:
        """Every report's ray goes to the detection log, with the gimbal's last read-back, for the audit; with the
        gimbal's attitude stream running also its attitude at the report's capture time (`gimbal_at`, as `g` of a
        picture's line: the SDK's own values), whether or not anything uses it."""
        if self.guidance is not None:
            self.guidance.trace = detection_log.raw  # `gh`: each picture's hand-off under a lock or an acquire
        stream = self.gimbal_stream
        if stream is None:
            self.publisher.audit = detection_log.record
        else:
            detection_log.gimbal_at = stream.log_fields
            self.publisher.audit = lambda fields: detection_log.record(
                {**fields, "gimbal_at": stream.log_fields(fields["capture_mono_ns"])})
        gimbal, cfg = self.gimbal, self.cfg.gimbal
        if gimbal is not None and cfg is not None:
            self.publisher.gimbal_attitude = lambda: gimbal_audit(gimbal.status(), cfg.pitch_deg, self.now_ns())

    def _camera_reopens(self) -> int:
        return sum(self.health.counters[name] for name in CAMERA_REOPEN_COUNTERS)

    def _show(self, frame: Frame, detections: list[Detection], looked: bool, start_ns: int, done_ns: int) -> None:
        """On the detector's thread, per detected frame, only with video out on."""
        assert self.feed is not None
        self._shown_ns.append(done_ns)
        span = self._shown_ns[-1] - self._shown_ns[0]
        # The rate the detector works at (the video itself is sent at video_out.fps).
        note = f"{(len(self._shown_ns) - 1) * 1e9 / span:.0f} fps" if span > 0 else ""
        shown = self.feed.show(frame, detections, looked, note)
        self.metrics.observe("video_overlay_ms", shown.overlay_ms)
        self.metrics.observe("video_handoff_ms", shown.handoff_ms)

    def _detector_step(self) -> None:
        self.detector.step()
        if self.feed is not None and not self.detector.is_open:
            # No detector (it will not open, or is waiting to be reopened): the picture still goes out,
            # marked NO DETECTOR, so the viewer sees the camera and the fault instead of a frozen frame.
            frame = self.queue.get(0.0)
            if frame is not None:
                self.feed.show(frame, [], False, self.detector.note)  # e.g. "AI ACCEL RECOVERING 1/3"

    def _loop(self, name: str, step: Callable[[], Any], close: Callable[[], None] | None) -> None:
        wait = 0.0
        try:
            while not self.stop.is_set():
                self.health.beat(name)
                try:
                    busy = step()
                    wait = 0.0
                    self.health.recover(f"worker:{name}")
                    if busy is False:
                        self.stop.wait(IDLE_S)
                except Exception:
                    LOG.exception("worker-error", extra={"fields": {"worker": name}})
                    self.health.count(f"worker-errors:{name}")
                    self.health.degrade(f"worker:{name}", "unexpected exception (see log)")
                    wait = min(30.0, max(1.0, wait * 2))
                    self.stop.wait(wait)
        finally:
            if close is not None:
                close()  # on this thread: the device was opened here

    def _wire_guidance(self, guidance: GuidanceLink, now_ns: Callable[[], int]) -> None:
        """What the guidance link takes from the other parts: the gimbal's stated pitch when its tilt follows, and, with
        guidance.ground_gate on, the height above home for the ground-distance check (one pose lookup every
        height_poll_s, at an instant the node can bracket: it answers only for the past, API v2 4.3)."""
        cfg = self.cfg
        if self.tilt is not None and self.gimbal is not None:
            guidance.stamp = self.gimbal.stamp
        if self.gimbal_stream is not None and self._attitude_in_use():
            guidance.camera_attitude = self.gimbal_stream.camera_attitude
        if cfg.guidance.ground_gate.enabled:
            if self.gimbal is not None:
                guidance.attitude_at = self.gimbal.attitude_at
            node = cfg.node
            api = NodeApi.connect(node.url, self.tokens, node.timeout_s, node.requests_per_s)
            self.height = HeightSource(cfg.guidance.ground_gate, api.pose_at, now_ns,
                                       max(0.5, cfg.reports.pose_wait_ms / 1000 + 0.2),
                                       lambda why: self.health.count(f"ground-gate:height-error:{why}"))
            guidance.height_at = self.height.height_at

    def start(self) -> None:
        workers: dict[str, tuple[Callable[[], Any], Callable[[], None] | None]] = {
            "camera": (self.camera.step, self.camera.close),
            "detector": (self._detector_step, self.detector.close),
            "publisher": (self.publisher.step, None),
            "watcher": (self.watcher.run_once, None),
        }
        if self.gimbal is not None:
            workers["gimbal"] = (self.gimbal.step, self.gimbal.close)
        if self.gimbal_stream is not None:
            workers["gimbal-stream"] = (self.gimbal_stream.step, self.gimbal_stream.close)
        if self.guidance is not None:
            workers["guidance"] = (self.guidance.step, self.guidance.close)
        if self.tilt is not None:
            workers["tilt"] = (self.tilt.step, None)
        if self.height is not None:
            workers["height"] = (self.height.step, None)
        if self.video is not None:
            self.video.start()
        if self.detection_log is not None:
            self.detection_log.start()
        for name, (step, close) in workers.items():
            # The watcher may sit in a blocking read for up to its stream timeout, the gimbal keeper in its
            # bounded waits for the camera: daemons, so a silent socket can never hold shutdown hostage.
            # The device workers are joined.
            thread = threading.Thread(target=self._loop, args=(name, step, close), name=name,
                                      daemon=name in DAEMON_WORKERS)
            self.threads[name] = thread
            thread.start()
        gimbal, video = self.cfg.gimbal, self.cfg.video_out
        log(LOG, logging.INFO, "started", camera=self.cfg.camera.backend, detector=self.cfg.detector.backend,
            node=self.cfg.node.url, kind=self.cfg.reports.kind,
            gimbal=None if gimbal is None else f"{gimbal.mode} {gimbal.pitch_deg:g} deg",
            tilt="dynamic" if self.tilt is not None else None,
            video_out=(video.udp_target if video.sink == "udp" else video.sink) if self.video is not None else None)
        if gimbal is not None and gimbal.tilt.inactive:
            # A follow gimbal whose tilt stays fixed although nothing turns the dynamic tilt off: say why.
            log(LOG, logging.WARNING, "tilt-not-dynamic", detail=gimbal.tilt.inactive)
        if gimbal is not None and gimbal.mode != "fpv":
            # follow: right when the node declares the camera `stabilised: pitch_roll` (the watcher checks it and
            # publishes nothing otherwise). lock: the heading is held against the earth, no node can turn that.
            log(LOG, logging.WARNING, "gimbal-mode-not-airframe-fixed", mode=gimbal.mode,
                node_must_declare=gimbal_stabilisation(gimbal),
                detail=("no bearing is published in lock: the node cannot know the camera's heading"
                        if gimbal.mode == "lock" else
                        "bearings are published only while the node declares this camera stabilised: pitch_roll"))
        sd_notify("READY=1")

    def status(self) -> dict[str, Any]:
        return self.health.snapshot({
            "queue_depth": self.queue.depth(),
            "frames_dropped_oldest": self.queue.dropped_oldest,
            "pending_subjects": sorted(self.publisher.pending),
            "workers_alive": {n: t.is_alive() for n, t in self.threads.items()},
            # What is actually running: the model's identity (HEF sha256, HailoRT version, labels, threshold)
            # as the detector found it at its last open.
            "detector": getattr(self.detector.detector, "info", None),
            # The camera source's own counters, where it keeps any (rtsp: overwritten and stale frames).
            "camera": getattr(self.camera.source, "stats", None),
            # Corrupt or blank pictures and gaps in the stream (streamhealth.py).
            "stream": self.stream.status(),
            # None: not configured (the service never talks to the gimbal) / video out is off.
            "gimbal": self.gimbal.status() if self.gimbal is not None else None,
            # None: gimbal.attitude_stream is off (0x25 is never sent). Else its state, achieved rate, gaps, lookups.
            "gimbal_stream": self.gimbal_stream.status() if self.gimbal_stream is not None else None,
            # None: gimbal.tilt.dynamic is off (one fixed pitch). Else what the node asks for, or why it is held.
            "tilt": self.tilt.status() if self.tilt is not None else (
                {"following": False, "held": "not-dynamic", "why": self.cfg.gimbal.tilt.inactive}
                if self.cfg.gimbal is not None and self.cfg.gimbal.tilt.inactive else None),
            "video_out": self.video.stats() if self.video is not None else None,
            "guidance": self.guidance.status() if self.guidance is not None else None,
            "detection_log": self.detection_log.stats() if self.detection_log is not None else None,
            "metrics": self.metrics.snapshot(),
            "thermal": self.thermal.as_dict(),
        })

    def supervise_once(self) -> dict[str, Any]:
        hung = [w for w in self.health.stale_workers(self.cfg.status.hang_timeout_s) if w in HANG_WATCHED]
        dead = [n for n, t in self.threads.items() if not t.is_alive() and not self.stop.is_set()]
        for name in hung:
            self.health.degrade(f"hung:{name}", f"no progress for {self.cfg.status.hang_timeout_s:g} s")
        for name in dead:
            self.health.degrade(f"dead:{name}", "worker thread ended")
        self._watch_thermal()
        if self.feed is not None:
            self.feed.repeat_if_quiet()
        snap = self.status()
        if self.detection_log is not None:
            self.detection_log.status(snap)
        if self.cfg.status.path is not None:
            write_status(self.cfg.status.path, snap, self.cfg.status.min_free_mb)
        if not hung and not dead:
            sd_notify("WATCHDOG=1")
        reasons = ",".join(snap["reasons"]) or "ok"
        sd_notify(f"STATUS={'ready' if snap['ready'] else 'degraded'}: {reasons}"[:200])
        return snap

    def _watch_thermal(self) -> None:
        """Readiness says when the Pi is hot or under-powered: the firmware then slows the CPU (frames drop,
        latency grows) and an under-voltage can corrupt the SD card or reset the Pi mid-flight."""
        now = thermal.read(self.sys_root)
        before, self.thermal = self.thermal, now
        hot = now.soc_temp_c is not None and now.soc_temp_c >= thermal.HOT_C
        if hot:
            self.health.degrade("thermal:hot", f"SoC {now.soc_temp_c:.1f} °C (throttling from {thermal.HOT_C:g} °C)")
        else:
            self.health.recover("thermal:hot")
        if now.undervoltage:
            self.health.degrade("power:undervoltage", "the firmware reports under-voltage")
        else:
            self.health.recover("power:undervoltage")
        was_hot = before.soc_temp_c is not None and before.soc_temp_c >= thermal.HOT_C
        if hot != was_hot or bool(now.undervoltage) != bool(before.undervoltage):
            log(LOG, logging.WARNING if hot or now.undervoltage else logging.INFO, "thermal", **now.as_dict())

    def run(self) -> bool:
        """Run until stopped; True when the stop was clean (see shutdown)."""
        self.start()
        clean = False
        try:
            while not self.stop.wait(self.cfg.status.interval_s):
                self.supervise_once()
        finally:
            clean = self.shutdown()
        return clean

    def shutdown(self) -> bool:
        """Stop every worker and wait for the device workers to release their devices. Not clean when a
        device worker did not stop in time or the camera could not be closed (a wedged event loop)."""
        self.stop.set()
        sd_notify("STOPPING=1")
        clean = True
        for name, thread in self.threads.items():
            thread.join(timeout=JOIN_TIMEOUT_S if name not in DAEMON_WORKERS else 0.5)
            if thread.is_alive() and name not in DAEMON_WORKERS:
                clean = False
                log(LOG, logging.ERROR, "worker-did-not-stop", worker=name)
        if self.video is not None and not self.video.close():  # bounded (videoout.CLOSE_BUDGET_S)
            clean = False
            log(LOG, logging.ERROR, "worker-did-not-stop", worker="video-out")
        if self.detection_log is not None:
            self.detection_log.close()  # bounded; what is still queued is written first
        if self.camera.wedged:
            clean = False
        if self.cfg.status.path is not None:
            write_status(self.cfg.status.path, {**self.status(), "ready": False, "stopped": True},
                         self.cfg.status.min_free_mb)
        log(LOG, logging.INFO, "stopped", clean=clean, counters=dict(self.health.counters))
        return clean
