"""Sightings to API v2 reports: latest-wins per subject, paced, pose-checked, retried safely.

One request at a time, at most `requests_per_s` (pose lookups and publishes share the budget), so the
app stays well inside API v2's per-client limits whatever the detector produces. Per subject only the
newest sighting is kept (a bearing is a state kind: the node would coalesce older ones anyway), and a
subject is published at most every `min_interval_s`, least recently published first.

With `reports.min_height_m` set, a sighting captured while the node's pose was below that height above home
is skipped and counted (`skipped:below-min-height`; `skipped:height-unknown` when the pose carries no height):
nothing is published from the ground. The check is on the pose every sighting is already looked up for.

A report is sent with its own Idempotency-Key. A transient refusal (429, 503) or no answer at all is
retried with the same key and body after the node's `retry_after_ms` (doubling, capped) until the
report's own deadline; a lost response therefore comes back as `200 replayed`, never as a second
report. Any other refusal is final for that report (counted by code); refusals that say the app may
not publish here (401, 403, 409) pause publishing and degrade readiness until a publish succeeds.

A 401 means the node no longer accepts our token: the token file is re-read (an operator rotating the
token does not need to restart the app), and publishing resumes at once with a new token or after a
doubling pause (2 s .. 30 s) with the same one. Codes from the node are clamped to the known set before
they become counter keys or readiness reasons (`node.code_key`).
"""

from __future__ import annotations

import itertools
import logging
import math
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .config import ReportsConfig
from .health import Health
from .logs import log
from .metrics import Metrics
from .model import Sighting
from .node import POSE_REASONS, NodeApi, NodeError, Problem, backoff, code_key
from .reports import CameraModel, MappingError, build_report

LOG = logging.getLogger("swarm_payload.publisher")
NS = 1_000_000_000
POSE_UNAVAILABLE = ("pose-unavailable", "no-pose-yet", "no-pose-source")
AUTH_PAUSE_S = 30.0  # the cap of the 401 pause
AUTH_FLOOR_S = 2.0
AUTH_RETRY_NEW_TOKEN_S = 0.2
NOT_PERMITTED_PAUSE_S = 60.0
NO_ANSWER_FLOOR_S = 0.5
RECENT_PER_SUBJECT = 16  # the floor of the per-subject buffer; see recent_per_subject()


def recent_per_subject(fps: float, pose_wait_ms: int) -> int:
    """How many recent sightings to keep per subject: more than arrive during one pose wait, or the oldest
    is pushed out before any ripens and nothing is ever published (60 fps x 300 ms is 18 > 16). Bounded by
    the config's limits: 60 fps x 2 s + 8 = 128."""
    return max(RECENT_PER_SUBJECT, math.ceil(fps * pose_wait_ms / 1000) + 8)
# Codes whose refusal means "not on this node as configured", not "this report was wrong".
NOT_PERMITTED = ("publish-not-granted", "tasking-off", "not-carried", "kind-not-publishable", "no-camera",
                 "no-pose-source", "unknown-camera", "scope-missing", "unauthenticated", "api-version")


class NodeContext:
    """What the publisher needs from the node's picture, refreshed by the watcher (another thread)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.camera: CameraModel | None = None
        self.subjects: frozenset[str] | None = None
        # Whether the node declares this camera `mount.yaw_source: measured`: it then knows `camera_attitude` (in a
        # report and in a measurement) and wants it. Any other node is sent none: one that does not know the field
        # refuses it as unknown. Set by the watcher.
        self.camera_attitude_ok = False
        self.refresh = threading.Event()
        self.refresh.set()

    def set(self, camera: CameraModel | None, subjects: frozenset[str] | None) -> None:
        with self._lock:
            self.camera, self.subjects = camera, subjects

    def get(self) -> tuple[CameraModel | None, frozenset[str] | None]:
        with self._lock:
            return self.camera, self.subjects


@dataclass
class InFlight:
    report: dict[str, Any]
    key: str
    deadline_ns: int
    retry_at_ns: int = 0
    wait_s: float = 0.0
    attempts: int = 0
    received_ns: int = 0


class Publisher:
    def __init__(self, cfg: ReportsConfig, capture_sigma_us: int | None, api: NodeApi, context: NodeContext,
                 health: Health, now_ns: Callable[[], int], run_id: str, metrics: Metrics | None = None,
                 fps: float = 30.0) -> None:
        self.cfg, self.sigma_us, self.api, self.context, self.health = cfg, capture_sigma_us, api, context, health
        self.now_ns, self.run_id, self.metrics = now_ns, run_id, metrics
        self._auth_wait_s = 0.0
        self.recent_max = recent_per_subject(fps, cfg.pose_wait_ms)
        self._lock = threading.Lock()
        self.pending: dict[str, deque[Sighting]] = {}
        self.last_sent_ns: dict[str, int] = {}
        self.inflight: InFlight | None = None
        self.paused_until_ns = 0
        self._keys = itertools.count(1)
        self._blocking: set[str] = set()  # readiness reasons a successful publish clears
        # Set by the app: where each report's audit line goes (detectionlog.DetectionLog.record), and the
        # gimbal's last read-back attitude to put in it. Called on this thread; neither may block.
        self.audit: Callable[[dict[str, Any]], None] | None = None
        self.gimbal_attitude: Callable[[], dict[str, Any] | None] | None = None

    # --- from the detector thread ------------------------------------------------------------------

    def offer(self, s: Sighting) -> None:
        """Never blocks on the node: a lock held for a few dict operations, nothing else (the detector
        thread calls it per detection)."""
        _, subjects = self.context.get()
        if subjects is not None and s.subject not in subjects:
            self.health.count("dropped:not-a-mission-subject")
            return
        if s.capture_mono_ns > s.received_mono_ns:
            # Captured after its frame arrived: a bad stamp (a readout_us longer than the real readout, a
            # source's clock). Kept, it would never ripen and, as the newest, would make every later
            # sighting of the subject look out of order: the subject silenced until the clock caught up.
            self.health.count("dropped:future-capture")
            return
        with self._lock:
            recent = self.pending.setdefault(s.subject, deque(maxlen=self.recent_max))
            if recent and s.capture_mono_ns <= recent[-1].capture_mono_ns:
                last = recent[-1]  # the same frame again (or out of order): keep the more confident one
                if s.capture_mono_ns == last.capture_mono_ns and s.detection.confidence > last.detection.confidence:
                    recent[-1] = s
                return
            if len(recent) == recent.maxlen:
                self.health.count("superseded-locally")
            recent.append(s)

    # --- the publisher thread ----------------------------------------------------------------------

    def step(self) -> bool:
        """One unit of work; False when there was nothing to do now (the worker may sleep briefly)."""
        now = self.now_ns()
        if now < self.paused_until_ns:
            return False
        if self.inflight is not None:
            return self._retry(now)
        camera, _ = self.context.get()
        if camera is None:
            return False
        sighting = self._next_due(now)
        if sighting is None:
            return False
        if now - sighting.capture_mono_ns > self.cfg.max_age_s * NS:
            self.health.count("dropped:stale-sighting")
            return True
        if not self.api.bucket.take():
            self._put_back(sighting)
            return False
        if not self._pose_ok(sighting, now):
            return True
        try:
            report = build_report(sighting, camera, self.cfg.ttl_s, self.sigma_us)
        except MappingError as error:
            self.health.count("dropped:mapping")
            log(LOG, logging.WARNING, "mapping-failed", subject=sighting.subject, error=str(error))
            return True
        # The report may be retried until whichever comes first: its ttl on the capture time, or the
        # retry bound (a long-dead capture is not worth a radio frame even if still inside its ttl).
        deadline = min(sighting.capture_mono_ns + self.cfg.ttl_s * NS, now + int(self.cfg.max_retry_s * NS))
        self.inflight = InFlight(report, f"{self.run_id}.{next(self._keys)}", deadline,
                                 received_ns=sighting.received_mono_ns)
        if self.audit is not None:
            self.audit(audit_line(self.inflight.key, sighting, report,
                                  self.gimbal_attitude() if self.gimbal_attitude is not None else None))
        self.last_sent_ns[sighting.subject] = now
        if self.api.bucket.take():
            self._send(self.inflight)
        return True

    def _next_due(self, now: int) -> Sighting | None:
        """The newest sighting old enough for the node to hold a pose bracketing it, of the least
        recently published subject that is due. A newer sighting does not starve an older one: under
        a continuous stream the newest is always too fresh, so a few recent ones are kept per subject."""
        ripe_before = now - self.cfg.pose_wait_ms * 1_000_000
        interval = int(self.cfg.min_interval_s * NS)
        with self._lock:
            due: list[tuple[int, str, Sighting]] = []
            for subject, recent in self.pending.items():
                last = self.last_sent_ns.get(subject, -interval)
                ripe = [x for x in recent if x.capture_mono_ns <= ripe_before]
                if ripe and now >= last + interval:
                    due.append((last, subject, ripe[-1]))
            if not due:
                return None
            _, subject, pick = min(due, key=lambda d: (d[0], d[1]))
            recent = self.pending[subject]
            while recent and recent[0].capture_mono_ns <= pick.capture_mono_ns:
                skipped = recent.popleft()
                if skipped is not pick:
                    self.health.count("superseded-locally")
            if not recent:
                del self.pending[subject]
            return pick

    def _put_back(self, s: Sighting) -> None:
        with self._lock:
            recent = self.pending.setdefault(s.subject, deque(maxlen=self.recent_max))
            if not recent or recent[0].capture_mono_ns > s.capture_mono_ns:
                recent.appendleft(s)

    def _pose_ok(self, s: Sighting, now: int) -> bool:
        """The node must hold a pose at the capture time: the bearing is useless without one, and the
        node never extrapolates. When it has none, the sighting is skipped and counted."""
        t0 = self.now_ns()
        try:
            pose = self.api.pose_at(s.capture_mono_ns)
        except NodeError as error:
            p = error.problem
            if p.code in POSE_UNAVAILABLE:
                why = code_key(p.reason, POSE_REASONS) if p.reason else code_key(p.code)
                self.health.count(f"skipped:pose-unavailable:{why}")
            elif p.transient:
                self._put_back(s)
                self._pause(now, backoff(0.0, p.retry_after_s or NO_ANSWER_FLOOR_S))
                self._degrade_transient(p)
            else:
                self._refused(p, now)
            return False
        if self.metrics is not None:
            self.metrics.observe("pose_lookup_ms", (self.now_ns() - t0) / 1e6)
        position, attitude = pose.get("position") or {}, pose.get("attitude") or {}
        if not (position.get("valid") and attitude.get("valid")):
            self.health.count("skipped:pose-invalid")
            return False
        floor = self.cfg.min_height_m
        if floor is not None:
            # On the ground or low in the climb the camera sees the home mat and the people around it, not the
            # search area (2026-12-18: the mat's red disc, published at 84-92 % before take-off, opened the
            # mission's decision window). The height is the node's own, at the capture time, above home: the
            # pose this lookup already fetched, no other source. Unknown is not "high enough".
            height = position.get("alt_rel_home_m")
            if isinstance(height, bool) or not isinstance(height, int | float) or not math.isfinite(height):
                self.health.count("skipped:height-unknown")
            elif height < floor:
                self.health.count("skipped:below-min-height")
            else:
                return True
            # Paced like a publish: one pose lookup per subject every min_interval_s while it stands there.
            self.last_sent_ns[s.subject] = now
            return False
        return True

    def _retry(self, now: int) -> bool:
        assert self.inflight is not None
        if now >= self.inflight.deadline_ns:
            self.health.count("gave-up")
            log(LOG, logging.WARNING, "report-gave-up", key=self.inflight.key, attempts=self.inflight.attempts)
            self.inflight = None
            return True
        if now < self.inflight.retry_at_ns or not self.api.bucket.take():
            return False
        self._send(self.inflight)
        return True

    def _send(self, f: InFlight) -> None:
        f.attempts += 1
        t0 = self.now_ns()
        try:
            answer = self.api.publish(f.report, f.key)
        except NodeError as error:
            p = error.problem
            if p.transient:
                f.wait_s = backoff(f.wait_s, p.retry_after_s or NO_ANSWER_FLOOR_S)
                f.retry_at_ns = self.now_ns() + int(f.wait_s * NS)
                self.health.count(f"retry:{code_key(p.code)}")
                self._degrade_transient(p)
            else:
                self.inflight = None
                self._refused(p, self.now_ns())
            return
        self.inflight = None
        self._auth_wait_s = 0.0
        if self.metrics is not None:
            now = self.now_ns()
            self.metrics.observe("publish_request_ms", (now - t0) / 1e6)
            self.metrics.observe("capture_to_accepted_ms", (now - f.report["captured_at"]["mono_ns"]) / 1e6)
            if f.received_ns:
                self.metrics.observe("receipt_to_accepted_ms", (now - f.received_ns) / 1e6)
        status = self.api.client.last_status
        self.health.count("replayed" if answer.get("replayed") else {202: "coalesced"}.get(status or 0, "accepted"))
        for reason in self._blocking:
            self.health.recover(reason)
        self._blocking.clear()
        log(LOG, logging.DEBUG, "report-accepted", key=f.key, report_id=answer.get("report_id"),
            state=answer.get("state"), attempts=f.attempts)

    def _degrade_transient(self, p: Problem) -> None:
        reason = "node-unreachable" if p.code == "no-answer" else f"node:{code_key(p.code)}"
        self._blocking.add(reason)
        self.health.degrade(reason, p.detail)

    def _refused(self, p: Problem, now: int) -> None:
        code = code_key(p.code)
        self.health.count(f"refused:{code}")
        if p.status == 401:
            reason = f"not-permitted:{code}"
            self._blocking.add(reason)
            self.health.degrade(reason, p.detail)
            if self.api.refresh_token():
                self.health.count("token-reloaded")
                self._pause(now, AUTH_RETRY_NEW_TOKEN_S)
            else:
                self._auth_wait_s = backoff(self._auth_wait_s, AUTH_FLOOR_S, AUTH_PAUSE_S)
                self._pause(now, self._auth_wait_s)
        elif p.code in NOT_PERMITTED or p.status == 403:
            reason = f"not-permitted:{code}"
            self._blocking.add(reason)
            self.health.degrade(reason, p.detail)
            self._pause(now, NOT_PERMITTED_PAUSE_S)
        elif p.code == "clock-epoch-changed":
            self.context.refresh.set()
        level = logging.ERROR if p.status == 400 else logging.INFO  # a 400 is a bug in this app
        log(LOG, level, "report-refused", status=p.status, code=p.code, detail=p.detail)

    def _pause(self, now: int, seconds: float) -> None:
        self.paused_until_ns = max(self.paused_until_ns, now + int(seconds * NS))


def audit_line(key: str, s: Sighting, report: dict[str, Any], gimbal: dict[str, Any] | None) -> dict[str, Any]:
    """One report's ray as the node was given it, with what it was made from: enough to redraw it after a flight."""
    d, body = s.detection, report["body"]
    return {"key": key, "subject": s.subject, "label": d.label, "confidence": round(float(d.confidence), 3),
            "capture_mono_ns": s.capture_mono_ns,
            "box_px": [round(float(v), 1) for v in (d.x_min, d.y_min, d.x_max, d.y_max)],
            "centre_px": [round((d.x_min + d.x_max) / 2, 1), round((d.y_min + d.y_max) / 2, 1)],
            "size": [s.frame_width, s.frame_height],
            "angle_x_rad": body["angle_x_rad"], "angle_y_rad": body["angle_y_rad"],
            "camera_pitch_deg": body.get("camera_pitch_deg"), "gimbal": gimbal}
