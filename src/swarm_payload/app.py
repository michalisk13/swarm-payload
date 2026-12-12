"""Wiring and supervision: four worker threads, readiness, the status file, systemd, clean shutdown.

    camera ──> FrameQueue (bounded, drop-oldest) ──> detector ──> Publisher ──> node API v2
                                                    watcher (picture, cameras, events) ──┘

Each worker runs `step()` in a loop that catches every exception (logged, counted, backed off), so a
fault degrades readiness instead of ending the thread. The supervisor (the main thread) writes the
status file, pings the systemd watchdog only while the device workers keep beating (a call wedged in
a driver cannot be interrupted from Python, so systemd restarts the service instead), and on stop
joins the workers, whose own threads release the camera and the accelerator.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import thermal
from .cameras import make_source
from .config import Config
from .detectors import make_detector
from .framequeue import FrameQueue
from .health import Health, sd_notify, write_status
from .logs import log
from .metrics import Metrics
from .model import Detector, FrameSource
from .node import NodeApi, TokenSource, load_token
from .pipeline import CameraStage, DetectorStage
from .publisher import NodeContext, Publisher
from .watcher import Watcher

LOG = logging.getLogger("swarm_payload")
JOIN_TIMEOUT_S = 5.0
IDLE_S = 0.05
HANG_WATCHED = ("camera", "detector", "publisher")


class App:
    def __init__(self, cfg: Config, *, token: str | None = None, source: FrameSource | None = None,
                 detector: Detector | None = None, now_ns: Callable[[], int] = time.monotonic_ns,
                 sys_root: Path = thermal.SYS) -> None:
        self.cfg = cfg
        self.sys_root = sys_root
        self.thermal = thermal.Thermal(None, None)
        self.now_ns = now_ns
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
                               cfg.camera, self.context, self.health, self.stop)
        self.camera = CameraStage(source or make_source(cfg.camera), self.queue, self.health, self.stop, now_ns,
                                  cfg.camera.fps, self.metrics)
        self.detector = DetectorStage(detector or make_detector(cfg.detector), cfg, self.queue, self.publisher,
                                      self.health, self.stop, now_ns, self.metrics)
        self.threads: dict[str, threading.Thread] = {}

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

    def start(self) -> None:
        workers: dict[str, tuple[Callable[[], Any], Callable[[], None] | None]] = {
            "camera": (self.camera.step, self.camera.close),
            "detector": (self.detector.step, self.detector.close),
            "publisher": (self.publisher.step, None),
            "watcher": (self.watcher.run_once, None),
        }
        for name, (step, close) in workers.items():
            # The watcher may sit in a blocking read for up to its stream timeout; it is a daemon so a
            # stuck socket can never hold shutdown hostage. The device workers are joined.
            thread = threading.Thread(target=self._loop, args=(name, step, close), name=name,
                                      daemon=name == "watcher")
            self.threads[name] = thread
            thread.start()
        log(LOG, logging.INFO, "started", camera=self.cfg.camera.backend, detector=self.cfg.detector.backend,
            node=self.cfg.node.url, kind=self.cfg.reports.kind)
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
        snap = self.status()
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
            thread.join(timeout=JOIN_TIMEOUT_S if name != "watcher" else 0.5)
            if thread.is_alive() and name != "watcher":
                clean = False
                log(LOG, logging.ERROR, "worker-did-not-stop", worker=name)
        if self.camera.wedged:
            clean = False
        if self.cfg.status.path is not None:
            write_status(self.cfg.status.path, {**self.status(), "ready": False, "stopped": True},
                         self.cfg.status.min_free_mb)
        log(LOG, logging.INFO, "stopped", clean=clean, counters=dict(self.health.counters))
        return clean
