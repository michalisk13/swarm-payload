"""The worker that keeps the node's local target stream open and feeds it the newest detected frame.

    detector thread ── show() ──> one slot (the newest frame) ──> worker: Session ──> WebSocket ──> node

Off by default (`guidance.enabled`). On, the stream is open from start to stop, because the node starts a
standoff only on a stream that is already open and idle. The protocol is guidance.Session; this module owns
the connection, the clock, the reconnects and what the service reports about all of it.

- **Detection is never held up.** `show()` filters the frame's detections, replaces the one slot (an unsent
  older frame is dropped and counted) and wakes the worker. It never touches the socket.
- **No backlog in the socket either.** A measurement is sent only when the socket takes it at once, and the
  kernel's send buffer is kept small: a node that stops reading loses frames (counted `dropped:socket-busy`),
  it does not get old ones later.
- **Reconnect** after any close or refusal: 0.5 s doubling to 5 s, never sooner than the node's `Retry-After`,
  from 0.5 s again once a session was welcomed (contract R1). A 401 re-reads the token file.
- **Identity** is the bearer token of `node.token_file`, the one the reports use: the node takes the client the
  token belongs to as the app, and refuses any client without the `app` scope (403).
- **Readiness** says why the stream cannot serve: `guidance:<code>` while there is no welcomed session, and
  `guidance:frame-age`, `guidance:capture-sigma`, `guidance:low-rate` when this camera does not meet the
  limits the node sent; `guidance:frame-error` after a frame whose work raised (below), until FIT_WINDOW frames in
  a row went through; `guidance:ground-gate-no-motion-measure` when `guidance.ground_gate` is on and the
  camera-motion measure it needs cannot run.
- **One bad frame costs one frame.** An unexpected exception anywhere in a frame's work (the template, the
  comparison, the ground view, the session, the encoding) is caught here, where the frame is owned: the frame is
  dropped, nothing of it is sent, the held tracks are marked un-carried, and the next frame is served as usual. It
  is counted `frame-error:<stage>`, logged with its traceback once per stage and error type, and shown in the
  status (`frame_errors`). Before 2026-12-20 it reached the app's worker loop, which waits 1 s (doubling to 30 s)
  before the next step: seconds of silence under a lock for one bad picture.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import logging
import select
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Protocol
from urllib.parse import urlsplit

from . import __version__
from .config import Config
from .gimbal import GimbalGuard
from .groundgate import make_view
from .guidance import (
    BACKOFF_FACTOR,
    BACKOFF_INITIAL_S,
    BACKOFF_MAX_S,
    FIT_WINDOW,
    MAX_MESSAGE_BYTES,
    MS,
    NS,
    PATH,
    SUBPROTOCOL,
    Hello,
    Message,
    Observation,
    Session,
    SessionEnd,
    Target,
    known,
    observe,
)
from .health import Health
from .logs import log
from .metrics import Metrics
from .model import CameraAttitude, Detection, Frame
from .node import TokenBucket, TokenSource
from .publisher import NodeContext
from .streamhealth import blind_unless_seen
from .track import Motion
from .videofeed import reported
from .wsclient import WsClosed, WsConnection, WsError, WsRefused

LOG = logging.getLogger("swarm_payload.guidance")
POLL_S = 0.05
CONNECT_TIMEOUT_S = 2.0  # also the bound on one send; below the service's 5 s join
CLOSE_WAIT_S = 0.5
MAX_NODE_MESSAGE_BYTES = 16 * 1024
SEND_BUFFER_BYTES = 8 * 1024
STATUS_EVERY_NS = NS // 4
REFUSALS = frozenset({"node-restarting", "not-found", "unauthenticated", "forbidden", "subprotocol-required",
                      "too-many-streams", "upgrade-required"})
CLOSE_CODES = frozenset({1000, 1001, 1002, 1003, 1005, 1006, 1007, 1008, 1009, 1011, 1012, 4000})
BRIDGE_CONFIDENCE = 0.3  # the most `confidence_pct` a template find is sent with (x similarity): below any detection
MAX_TEMPLATES = 6  # appearance templates kept (the followed track, the lost lock's, a few before)
FIT_REASONS = ("frame-age", "capture-sigma", "low-rate")
STARTING = "starting:guidance"
NO_MOTION_MEASURE = "guidance:ground-gate-no-motion-measure"
FRAME_ERROR = "guidance:frame-error"
MAX_FRAME_ERROR_KINDS = 32  # (stage, error type) pairs kept in the status and logged once each; the rest as "other"

Connect = Callable[..., WsConnection]


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


COMPARE_CAP = 6  # boxes compared with the template in one frame
# ... and the time they may take together is `guidance.compare_budget_frac` of the frame's period (0.3: 12 ms at 25 fps;
# a stranger costs 3 to 6 ms median and 8 to 16 ms at p95 on the laptop, README); the rest are `uncompared`.
# The stages of a frame's work, each timed into `guidance_stage_<name>_ms` (the status's `metrics`): `prepare` is the
# small steps between the detections' angles and the session (marking a template find, the gimbal's stamp, the ground
# view, the attitude); `compare` is timed only in the frames that ran it, `session` without it.
STAGES = ("grey", "motion", "bridge", "observe", "prepare", "compare", "session", "send", "learn")


class _Reference(Protocol):
    """What the appearance code reads of the session: Session itself, or `_Before`."""

    def reference_ids(self) -> list[str]: ...

    def reference_subject(self) -> str | None: ...

    def exclude_box(self, frame_width_px: int) -> tuple[float, float, float, float] | None: ...

    def reference_size_px(self, frame_width_px: int) -> tuple[float, float] | None: ...


class _Before:
    """What `_compare` reads of the session, as it was before the frame went in. The comparison runs inside
    `Session.on_frame` (only when identity is in question), by when the frame has moved the tracks; its template,
    order and scale must be those an up-front comparison had."""

    def __init__(self, session: Session, frame_width_px: int) -> None:
        self._ids = session.reference_ids()
        self._subject = session.reference_subject()
        self._exclude = session.exclude_box(frame_width_px)
        self._size = session.reference_size_px(frame_width_px)

    def reference_ids(self) -> list[str]:
        return self._ids

    def reference_subject(self) -> str | None:
        return self._subject

    def exclude_box(self, _frame_width_px: int) -> tuple[float, float, float, float] | None:
        return self._exclude

    def reference_size_px(self, _frame_width_px: int) -> tuple[float, float] | None:
        return self._size


class GuidanceLink:
    """`show` is the detector tap's callback (videofeed.DetectorTap), `step` the app's worker loop; `close` runs
    on the worker's thread, `status` on the supervisor's."""

    # Set by the app with the detection log (DetectionLog.raw, never blocks): one `gh` line per picture while a lock or
    # an acquire is in force, what became of it and where its time went (detectionlog.py). None: nothing traced.
    trace: Callable[[dict[str, Any]], None] | None
    _tracing: bool
    _traced: dict[str, Any] | None

    def __init__(self, cfg: Config, tokens: TokenSource, context: NodeContext, health: Health, metrics: Metrics,
                 now_ns: Callable[[], int], guard: GimbalGuard | None = None, *,
                 connect: Connect = WsConnection.open, hello: Hello | None = None, propose: bool = False) -> None:
        self.cfg, self.tokens, self.context, self.health, self.metrics = cfg, tokens, context, health, metrics
        self.now_ns, self.guard, self._connect, self._propose = now_ns, guard, connect, propose
        parts = urlsplit(cfg.node.url)
        self.host, self.port = parts.hostname or "127.0.0.1", parts.port or 80
        self.hello = hello or Hello(__version__, cfg.camera.camera_id, cfg.camera.fps,
                                    tuple(sorted(set(cfg.reports.subjects.values()))))
        self.conn: WsConnection | None = None
        self.session: Session | None = None
        self._lock = threading.Lock()
        self._slot: tuple[Frame, list[Detection], int] | None = None
        self._open = False  # a welcomed session: frames are wanted
        self._wake_r, self._wake_w = socket.socketpair()
        self._wake_r.setblocking(False)
        self._wake_w.setblocking(False)
        self._track_ids = itertools.count(1)
        self._notes = TokenBucket(2.0, 20.0, lambda: now_ns() / 1e9)
        self._backoff_s = BACKOFF_INITIAL_S
        self._retry_at_ns = 0
        self._reason = STARTING
        health.degrade(STARTING, "the node has not welcomed the guidance stream yet")
        self._fit_at_ns = 0
        self._reported_misses: frozenset[str] = frozenset()
        self._attempts = 0
        self._last_end: str | None = None
        self._snapshot: dict[str, Any] | None = None
        # A run of template finds in a row: (capture time of the first, frames). The node's measurement has no field
        # to say a find is not a detection (backlog C9), so the run is logged here, start and end, and counted.
        self._bridge_run: tuple[int, int] | None = None
        self._bank: dict[str, Any] = {}  # appearance.Appearance by track id, newest last, a few only
        # A frame's work that raised (`_take`): where the frame was (`_stage`), how many of each kind (replaced whole,
        # the status reads it from another thread), and the frames in a row served since the last one.
        self._stage = ""
        self._frame_errors: dict[str, int] = {}
        self._clean_frames = 0
        self._appearance_ok = cfg.guidance.appearance
        self._ego: Any = None  # egomotion.EgoMotion, on the worker's thread; None: off or OpenCV missing
        if cfg.guidance.ego_motion or cfg.guidance.appearance:
            try:
                import cv2  # noqa: PLC0415

                cv2.setNumThreads(cfg.guidance.opencv_threads)  # process-wide: the Pi is shared with the VIO
            except ImportError:
                pass
        if cfg.guidance.ego_motion:
            try:
                from .egomotion import EgoMotion  # noqa: PLC0415

                self._ego = EgoMotion(cfg.guidance.ego_scale, cfg.guidance.ego_max_features,
                                      budget_ms=cfg.guidance.ego_budget_ms,
                                      masks=(cfg.guidance.ego_mask if cfg.guidance.ego_mask is not None
                                             else tuple(r.rect for r in cfg.reports.airframe_mask)))
            except ImportError:
                health.count("guidance:ego-motion-unavailable")
                if cfg.guidance.ground_gate.enabled:
                    # What the configuration cannot see (it refuses the gate with `ego_motion: false`): the measure is
                    # asked for and cannot run. The gate then never has a prior and answers `unavailable` every time;
                    # that a configured check is not working is a readiness reason, for the whole run.
                    health.degrade(NO_MOTION_MEASURE, "guidance.ground_gate is on but the camera-motion measure "
                                   "cannot run (OpenCV is missing): the pixel gate alone decides every re-acquisition")
        # Set by the app when the gimbal's tilt may follow the height (GimbalKeeper.stamp): for a frame captured
        # at an instant, whether it may be sent and the pitch it must state. None here: nothing is ever stated.
        self.stamp: Callable[[int], tuple[bool, float | None]] | None = None
        # Set by the app when guidance.ground_gate is on (groundgate.HeightSource.height_at): the node's height above
        # home near a capture instant and how old the reading is there. None: the check is unavailable, not guessed.
        self.height_at: Callable[[int], tuple[float | None, float]] | None = None
        # Set by the app with the gimbal keeper (GimbalKeeper.attitude_at): (pitch, roll, age) read back for a capture.
        self.attitude_at: Callable[[int], tuple[float, float, float] | None] | None = None
        # Set by the app with gimbal.attitude_stream in use (gimbal_stream.AttitudeStream.camera_attitude): the
        # gimbal's attitude at a capture, None when no sample is near it. None here: never stated.
        self.camera_attitude: Callable[[int], CameraAttitude | None] | None = None
        # Set by the app with the detection log (DetectionLog.raw, never blocks): one `gh` line per picture while a
        # lock or an acquire is in force, what became of it and where its time went. None: nothing traced.
        # `_tracing`: a lock or an acquire is in force (worker writes, detector thread reads); `_traced`: the line of
        # the frame being worked on (worker thread).
        self.trace, self._tracing, self._traced = None, False, None

    def _count(self, name: str) -> None:
        """On the worker's thread: count, and a drop reason goes on the line of the picture being worked on."""
        self.health.count(f"guidance:{name}")
        traced = self._traced
        if traced is not None and name.startswith(("dropped:", "candidate-withheld:")):
            traced.setdefault("drop", []).append(name.split(":", 1)[1])

    def _count_shown(self, name: str) -> None:
        """On the detector's thread: count only (Health.count takes its own lock). The worker's `_traced` is the
        line of another picture, owned by the worker and handed to the log's writer thread when the worker is
        done: a drop here goes on its own picture's line (`_trace_dropped`), never on that one, which it would
        mark wrongly (a sent picture "superseded") and could change while the writer serialises it."""
        self.health.count(f"guidance:{name}")

    def _trace_dropped(self, frame: Frame, why: str) -> None:
        """On the detector's thread: a picture that never reached the worker (TRACE_LINE in detectionlog.py)."""
        if self.trace is not None and self._tracing:
            self.trace({"t": "gh", "mono_ns": self.now_ns(), "seq": frame.seq, "c": frame.capture_mono_ns,
                        "drop": [why]})

    def _note(self, event: str, fields: dict[str, Any]) -> None:
        if self._notes.take():
            log(LOG, logging.INFO, event, **fields)
        else:
            self._count("log-suppressed")

    # ---- the detector's thread ---------------------------------------------------------------------

    def show(self, frame: Frame, detections: list[Detection], looked: bool, start_ns: int, done_ns: int) -> None:
        """Every frame the detector was given. One it failed on says nothing about the target: no measurement."""
        if not looked or not self._open:
            return
        blind = blind_unless_seen(frame, detections, self.cfg.camera.blind)
        if blind is not None:
            # The camera showed nothing it could have seen the target in (streamhealth.py): no measurement. The
            # node then sees silence (the contract's "the stream died": holds at stale_after, releases with
            # stale-stream), never `visible: false` ("looked and saw nothing"). The track coasts meanwhile.
            self._count_shown(f"dropped:camera-blind:{blind}")
            self._trace_dropped(frame, f"camera-blind:{blind}")
            return
        if self.guard is not None and not self.guard.confirmed_at(frame.capture_mono_ns):
            self._count_shown("dropped:gimbal-unconfirmed")  # its angles are not those of the mount the node applies
            self._trace_dropped(frame, "gimbal-unconfirmed")
            return
        kept = reported(self.cfg, frame, detections)
        with self._lock:
            old, self._slot = self._slot, (frame, kept, done_ns)
        if old is not None:
            self._count_shown("dropped:superseded")
            self._trace_dropped(old[0], "superseded")
        with contextlib.suppress(OSError):  # already awake (the pipe is full), or closing
            self._wake_w.send(b"\0")

    # ---- the worker --------------------------------------------------------------------------------

    def step(self) -> None:
        """One bounded turn: at most one connection attempt, or one wait of POLL_S and what it brought."""
        if self.conn is None:
            self._reconnect()
            return
        try:
            self._serve(self.conn)
        except SessionEnd as end:
            self._hang_up(end.reason)
            self._failed(end.reason, end.detail)
        except WsClosed as closed:
            self._closed(closed)

    def _reconnect(self) -> None:
        wait_s = (self._retry_at_ns - self.now_ns()) / NS
        if wait_s > 0:
            self._sleep(min(POLL_S, wait_s))
            return
        if self.context.get()[0] is None:
            # Without the declared camera no pixel is an angle; the watcher says what is missing.
            self._failed("no-camera-model", "waiting for the node's camera declaration", retry_s=BACKOFF_INITIAL_S)
            return
        self._attempts += 1
        self._count("connect-attempts")
        try:
            conn = self._connect(self.host, self.port, PATH, token=self.tokens.current(), subprotocol=SUBPROTOCOL,
                                 timeout_s=CONNECT_TIMEOUT_S, max_message_bytes=MAX_NODE_MESSAGE_BYTES)
        except WsRefused as refusal:
            code = known(refusal.code, REFUSALS)
            self._count(f"refused:{code}")
            if refusal.status == 401 and self.tokens.reload():
                self.health.count("token-reloaded")
            self._failed(code, str(refusal)[:200], refusal.retry_after_s)
            return
        except WsError as error:
            self._failed("unreachable", str(error)[:200])
            return
        self.conn = conn
        with contextlib.suppress(OSError):
            conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, SEND_BUFFER_BYTES)
        now = self.now_ns()
        g = self.cfg.guidance
        self.session = Session(self.hello, self._track_ids, now, gate=g.association_gate,
                               max_missed=g.max_missed_frames, count=self._count, note=self._note,
                               propose=self._propose, motion=Motion(g.accel_sigma, g.measurement_sigma,
                                                                    g.velocity_sigma, g.gate_probability,
                                                                    velocity_horizon_s=g.velocity_horizon_s,
                                                                    drift_sigma=g.drift_sigma),
                               lost_after_s=g.lost_after_s, relock_gate=g.relock_gate,
                               relock_window_s=g.relock_window_s, confirm=(g.confirm_hits, g.confirm_window),
                               reacquire_min_similarity=g.reacquire_min_similarity,
                               size_ratio_max=g.size_ratio_max, bridge_s=g.bridge_s,
                               age_warn_ms=g.frame_age_warn_ms)
        if g.ground_gate.enabled:
            self.session.ground_cfg = g.ground_gate
        try:
            self._send(conn, self.session.start(now))
        except WsClosed as closed:
            self._closed(closed)

    def _serve(self, conn: WsConnection) -> None:
        session = self.session
        assert session is not None
        texts = conn.receive(0.0)
        if not texts:
            ready, _, _ = select.select([conn.sock, self._wake_r], [], [], POLL_S)
            if self._wake_r in ready:
                self._drain_wake()
            if conn.sock in ready:
                texts = conn.receive(0.0)
        for text in texts:
            self._message(conn, session, text)
        with self._lock:
            taken, self._slot = self._slot, None
        if taken is not None:
            self._take(conn, session, *taken)
        now = self.now_ns()
        self._send(conn, session.tick(now))
        if now - self._fit_at_ns >= STATUS_EVERY_NS:
            self._fit_at_ns = now
            self._snapshot = session.status()
            self._report_fit(session.fit.misses() if session.fit is not None else {})

    def _message(self, conn: WsConnection, session: Session, text: str) -> None:
        try:
            message = json.loads(text, parse_constant=_no_constant)
        except (ValueError, RecursionError):
            message = None
        if not isinstance(message, dict):
            self._count("ignored:invalid-message")
            return
        before = session.welcomed
        self._send(conn, session.on_message(message, self.now_ns()))
        if session.welcomed and not before:
            self._backoff_s = BACKOFF_INITIAL_S
            self._open = True
            self._count("welcomed")
            self.health.recover(self._reason)
            self._reason = ""
            assert session.fit is not None
            log(LOG, logging.INFO, "guidance-welcomed", session=session.session_id, client=session.client_id,
                node_version=session.node_version, limits=session.fit.limits.as_dict())

    def _take(self, conn: WsConnection, session: Session, frame: Frame, kept: list[Detection], done_ns: int) -> None:
        """One frame's work, owned here: whatever it raises costs this frame and no more. The connection's own ends
        (SessionEnd, WsClosed, WsError) are not a frame's fault and go on to `step`."""
        self._stage = "start"
        self._tracing = self.trace is not None and (session.lock is not None or session.acquire is not None)
        if self._tracing:
            self._traced = {"t": "gh", "mono_ns": self.now_ns(), "seq": frame.seq, "c": frame.capture_mono_ns,
                            "ms": {}}
        try:
            self._frame(conn, session, frame, kept, done_ns)
        except (SessionEnd, WsClosed, WsError):
            raise
        except Exception as error:  # the per-frame code is OpenCV, numpy and arithmetic on what a camera sent
            self._frame_failed(session, frame, error)
            return
        finally:
            traced, self._traced = self._traced, None
            if traced is not None and self.trace is not None:
                self.trace(traced)
        if self._frame_errors and self.health.has(FRAME_ERROR):
            self._clean_frames += 1
            if self._clean_frames >= FIT_WINDOW:  # the window the camera's fit is judged over (guidance.py)
                self.health.recover(FRAME_ERROR)

    def _frame_failed(self, session: Session, frame: Frame, error: Exception) -> None:
        stage, kind = self._stage, type(error).__name__
        key = f"{stage}:{kind}" if (f"{stage}:{kind}" in self._frame_errors
                                    or len(self._frame_errors) < MAX_FRAME_ERROR_KINDS) else "other"
        first = key not in self._frame_errors
        self._frame_errors = {**self._frame_errors, key: self._frame_errors.get(key, 0) + 1}
        self._clean_frames = 0
        self._count(f"frame-error:{stage}")
        if stage != "learn":
            # The frame did not get through: nothing of it was sent (silence for one frame, never a wrong word). The
            # motion measure's chain restarts at the next frame, and the tracks the session holds were not, or not
            # all, carried through this one: their places are held, not carried (the ground gate has no prior).
            self._count("dropped:frame-error")
            self._forget_ego()
            session.unmeasured_frame()
        if first:
            lock = session.lock
            LOG.error("guidance-frame-error", exc_info=error, extra={"fields": {
                "stage": stage, "error": kind, "detail": str(error)[:200], "frame": frame.seq,
                "capture_mono_ns": frame.capture_mono_ns, "lock": None if lock is None else lock.lock_id,
                "track": None if lock is None else lock.track_id}})
        self.health.degrade(FRAME_ERROR, f"a frame's {stage} raised {kind} ({sum(self._frame_errors.values())} frames "
                            f"so far, see the log): each was dropped, not sent")

    def _frame(self, conn: WsConnection, session: Session, frame: Frame, kept: list[Detection], done_ns: int) -> None:
        """The frame's work up to its send, then what can wait (`learn`). Each stage is timed into
        `guidance_stage_<stage>_ms`, the whole hand-off into `guidance_handoff_ms`: a frame older than the node's
        max_frame_age when it is ready is dropped (`dropped:stale`), so these are what decide it."""
        camera = self.context.get()[0]
        if camera is None:  # the declaration went away or no longer agrees with the mount that is fitted
            self._count("dropped:no-camera-model")
            return
        began = lap = time.perf_counter()
        self._waited((self.now_ns() - done_ns) / MS)
        self._stage = "grey"
        grey, bridged = self._grey(frame), None
        lap = self._lap(lap, "grey")
        # The camera's motion since the previous frame the session took is measured first, because the template is
        # looked for where the target is *now* (the track's place moved through it), not where it was. A frame
        # dropped below was nevertheless the one it was measured from, so the chain restarts there.
        self._stage = "motion"
        ego = self._measure_ego(frame, session)
        lap = self._lap(lap, "motion")
        self._stage = "bridge"
        if grey is not None:
            kept, bridged = self._bridge(session, frame, grey, kept, ego)
        self._bridge_run_note(session, bridged is not None, frame.capture_mono_ns)
        lap = self._lap(lap, "bridge")
        self._stage = "observe"
        try:
            obs = observe(frame, kept, camera, self.cfg.reports.subjects, self.cfg.camera.capture_sigma_us)
        except ValueError:
            self._count("dropped:unmappable")
            self._forget_ego()
            return
        lap = self._lap(lap, "observe")
        # `obs.frame_width_px` is the frame's own width from here on (`observe` sets it, motion measure or not): every
        # pixel quantity below is in this frame's pixels.
        self._stage = "compare"
        compared: list[float] = []  # the comparison's own time, when the session asked for it
        if grey is not None:
            obs = self._deferred_compare(obs, session, grey, bridged, self._bgr(frame), compared)
        stamped = self._stamped(obs, frame, ego)
        if stamped is None:
            return
        obs = stamped
        lap = self._lap(lap, "prepare")
        now = self.now_ns()
        self._stage = "session"
        messages = session.on_frame(obs, now, self.now_ns)
        lap = self._lap(lap, "session", minus_ms=self._compared(obs, compared))
        self._stage = "send"
        sent = self._send(conn, messages)
        lap = self._lap(lap, "send")
        self.metrics.observe("guidance_handoff_ms", (lap - began) * 1000.0)
        if self._traced is not None:
            self._traced["handoff_ms"] = round((lap - began) * 1000.0, 1)
        # From here the frame is through: what it had to say was sent. The template's update waits for the send.
        self._stage = "learn"
        if grey is not None:
            self._learn(session, grey, self._bgr(frame))
            self._lap(lap, "learn")
        if sent:
            self.metrics.observe("guidance_detected_to_sent_ms", (now - done_ns) / MS)
            self.metrics.observe("guidance_capture_to_sent_ms", (now - obs.capture_mono_ns) / MS)

    def _waited(self, ms: float) -> None:
        """Detected to taken by this worker."""
        self.metrics.observe("guidance_wait_ms", ms)
        if self._traced is not None:
            self._traced["wait_ms"] = round(ms, 1)

    def _compared(self, obs: Observation, spent: list[float]) -> float:
        """After the session's step: the comparison's time (ms, 0 when it did not run), which ran inside that step and
        is timed as its own stage, not the session's."""
        if spent:
            self.metrics.observe("guidance_stage_compare_ms", spent[0])
            if self._traced is not None:
                self._traced["ms"]["compare"] = round(spent[0], 1)
            return spent[0]
        if obs.appearance is not None:
            self._count("appearance-unneeded")  # nothing ambiguous in this frame: no comparison was spent
        return 0.0

    def _stamped(self, obs: Observation, frame: Frame, ego: Any) -> Observation | None:
        """The gimbal's pitch for the frame, the camera's motion, the ground view and the attitude; None: the frame is
        dropped (the gimbal moved since it was captured)."""
        self._stage = "stamp"
        pitch: float | None = None
        if self.stamp is not None:
            publish, pitch = self.stamp(frame.capture_mono_ns)
            if not publish:  # the gimbal moved since the frame: its angles belong to no pitch we can state
                self._count("dropped:gimbal-pitch-unknown")
                self._forget_ego()
                return None
            if pitch is not None:
                obs = replace(obs, camera_pitch_deg=pitch)
        if ego is not None:
            obs = replace(obs, ego=ego)
        self._stage = "ground"
        if self.cfg.guidance.ground_gate.enabled:
            obs = self._ground(obs, pitch)
        if self.camera_attitude is not None and self.context.camera_attitude_ok:
            obs = replace(obs, camera_attitude=self.camera_attitude(frame.capture_mono_ns))
        return obs

    def _lap(self, since: float, stage: str, minus_ms: float = 0.0) -> float:
        """The time since `since` into stage's histogram (one of STAGES); returns now (perf_counter, monotonic)."""
        now = time.perf_counter()
        ms = (now - since) * 1000.0 - minus_ms
        self.metrics.observe(f"guidance_stage_{stage}_ms", ms)
        if self._traced is not None:
            self._traced["ms"][stage] = round(ms, 1)
        return now

    def _deferred_compare(self, obs: Observation, session: Session, grey: Any, bridged: Detection | None, bgr: Any,
                          spent: list[float]) -> Observation:
        """The bridged box marked now (`visual`, which the session filters on), and the comparison with the template
        left to the session: `Observation.appearance` runs `_compare` on the session's first question, with what the
        session was before this frame (`_Before`), once. In a frame where nothing is ambiguous (one box of the
        colour inside the followed track's gate, no re-acquisition) it never runs: it was the largest share of a
        locked frame's hand-off (flight r000275, 2026-12-21: 25 to 31 ms mean with two red boxes, 14 before the lock).
        Its time goes into `spent` (ms); its errors are counted as stage `compare` (`_take`)."""
        if bridged is not None:
            box = (bridged.x_min, bridged.y_min, bridged.x_max, bridged.y_max)
            obs = replace(obs, targets=tuple(replace(t, visual=t.box_px == box) for t in obs.targets))
        before = _Before(session, obs.frame_width_px)
        if self._reference(before) is None or not self._order(obs, before):
            return obs  # nothing to compare with, or no box of the followed colour: similarity None, as before
        memo: list[tuple[Target, ...]] = []

        def appearance() -> tuple[Target, ...]:
            if not memo:
                stage, self._stage = self._stage, "compare"
                started = time.perf_counter()
                memo.append(self._compare(obs, before, grey, bridged, bgr).targets)
                spent.append((time.perf_counter() - started) * 1000.0)
                self._stage = stage
            return memo[0]

        return replace(obs, appearance=appearance)

    def _ground(self, obs: Observation, stamped_pitch: float | None) -> Observation:
        """The frame's ground view (groundgate.py): the node's height above home near the capture, and the camera's
        pitch against the horizon: the gimbal's read-back when the tilt states one, else the pitch the gimbal is kept
        at (follow: earth-frame) or the mount (fpv: the airframe's own pitch is unknown, so a larger sigma)."""
        cfg = self.cfg
        height, age = (None, 0.0) if self.height_at is None else self.height_at(obs.capture_mono_ns)
        gimbal = cfg.gimbal
        body_fixed = gimbal is None or gimbal.mode == "fpv"
        read = None if self.attitude_at is None else self.attitude_at(obs.capture_mono_ns)
        if read is not None:  # the gimbal's own read-back nearest the capture, within its confirmation
            pitch, roll, pitch_age = read[0], read[1], read[2]
        else:
            pitch = stamped_pitch if stamped_pitch is not None else (
                cfg.camera.mount.pitch_deg if gimbal is None else gimbal.pitch_deg)
            roll, pitch_age = 0.0, 0.0
        view, why = make_view(cfg.guidance.ground_gate, height, age, pitch, body_fixed, roll, pitch_age,
                              0.0 if gimbal is None else gimbal.tolerance_deg)
        return replace(obs, ground=view, ground_why=why)

    # ---- appearance (appearance.py), on the worker's thread -------------------------------------------

    def _grey(self, frame: Frame) -> Any:
        image = frame.image
        if not self._appearance_ok or getattr(image, "ndim", 0) < 2:
            return None
        try:
            from .appearance import to_grey  # noqa: PLC0415

            return to_grey(image)
        except ImportError:
            self._appearance_ok = False
            self._count("appearance-unavailable")
            return None

    def _reference(self, session: _Reference) -> Any:
        for track_id in session.reference_ids():
            if track_id in self._bank:
                return self._bank[track_id]
        return None

    def _bridge(self, session: Session, frame: Frame, grey: Any, kept: list[Detection],
                ego: Any = None) -> tuple[list[Detection], Detection | None]:
        """Where the detector gave nothing for the locked target, the template is looked for near the expected place
        (at most `bridge_s` since the last detection): a find is a detection of lesser weight (`visual`)."""
        g = self.cfg.guidance
        expected = session.expected_px(frame.width, g.bridge_s, frame.capture_mono_ns) if g.bridge_s > 0 else None
        ref = self._reference(session)
        if expected is None or ref is None:
            return kept, None
        subject, cx, cy, w, h = expected
        if ego is not None and ego.h is not None:
            from .egomotion import apply_h  # noqa: PLC0415

            cx, cy = apply_h(ego.h, cx, cy)  # the track's place is that of the last frame: it moves with the picture
        labels = [label for label, mapped in self.cfg.reports.subjects.items() if mapped == subject]
        if not labels or any(d.label in labels and abs((d.x_min + d.x_max) / 2 - cx) < max(w, h)
                             and abs((d.y_min + d.y_max) / 2 - cy) < max(w, h) for d in kept):
            return kept, None  # the detector has it, or nothing of this subject is mapped
        found = ref.search(grey, (cx, cy), (w, h), 0.75 * max(w, h))
        if found is None or found[2] < g.bridge_min_similarity:
            return kept, None
        x, y, score = found
        box = Detection(labels[0], BRIDGE_CONFIDENCE * max(0.0, min(1.0, score)), max(0.0, x - w / 2),
                        max(0.0, y - h / 2), min(float(frame.width), x + w / 2), min(float(frame.height), y + h / 2))
        if not box.valid_for(frame.width, frame.height):
            return kept, None
        self._count("bridge-found")
        return [*kept, box], box

    def _bridge_run_note(self, session: Session, found: bool, capture_ns: int) -> None:
        """Logs when the lock starts and stops living on template finds (counter `bridge-found` is per frame): the
        measurements of such a run say `visible: true` with three times the noise and the node cannot tell them from
        detections (backlog C9), so the record is here."""
        run = self._bridge_run
        if found:
            self._bridge_run = (capture_ns, 1) if run is None else (run[0], run[1] + 1)
            if run is None:
                self._note("guidance-bridge-start", {"lock": session.lock.lock_id if session.lock else None})
        elif run is not None:
            self._bridge_run = None
            self._note("guidance-bridge-end", {"frames": run[1], "lasted_ms": round((capture_ns - run[0]) / 1e6, 1)})

    @staticmethod
    def _order(obs: Observation, session: _Reference) -> list[int]:
        """The indices of the boxes that can be the followed target (its own subject: another colour is never taken
        for it, so it is never compared), the nearest to where it is expected first. Both sides of the distance are
        in the frame's pixels: `Target.box_px`, and the expected box at the frame's own width (`frame_width_px`)."""
        subject = session.reference_subject()
        boxed = [i for i, t in enumerate(obs.targets) if t.box_px is not None and t.subject == subject]
        expected_px = session.exclude_box(obs.frame_width_px)
        if expected_px is None:
            return boxed
        cx_px, cy_px = (expected_px[0] + expected_px[2]) / 2, (expected_px[1] + expected_px[3]) / 2

        def far_px(i: int) -> float:
            b = obs.targets[i].box_px or (0.0, 0.0, 0.0, 0.0)
            return abs((b[0] + b[2]) / 2 - cx_px) + abs((b[1] + b[3]) / 2 - cy_px)

        return sorted(boxed, key=far_px)

    def _compare(self, obs: Observation, session: _Reference, grey: Any, bridged: Detection | None,
                 bgr: Any = None) -> Observation:
        """Each box's similarity to the template of the target being followed (or of the one lost).

        A comparison costs milliseconds (the turned and scaled search), so a frame compares at most COMPARE_CAP boxes
        of the followed subject, nearest the expected place first, and for no longer than `guidance.compare_budget_frac`
        of the frame's period. A box that was not compared is marked `uncompared`: where identity must be proved (a
        re-acquisition) it is NOT proven and is never taken (guidance.Session._same_object), it can be on a later
        frame; it is not the same as a box with no template to compare with, which the gate alone decides."""
        ref = self._reference(session)
        expected = session.reference_size_px(obs.frame_width_px)
        done: dict[int, float | None] = {}
        late: set[int] = set()
        if ref is not None:
            started = time.perf_counter()  # a local deadline: monotonic
            budget_s = self.cfg.guidance.compare_budget_frac / max(1.0, float(self.cfg.camera.fps))
            for n, i in enumerate(self._order(obs, session)):
                # The nearest box is always compared (the budget is for the others): it is the one that decides.
                if n >= COMPARE_CAP or (n > 0 and time.perf_counter() - started > budget_s):
                    late.add(i)
                    self._count("appearance-skipped")
                    continue
                box = obs.targets[i].box_px
                done[i] = None if box is None else ref.similarity(grey, box, expected, bgr=bgr)
        targets = []
        for i, t in enumerate(obs.targets):
            visual = bridged is not None and t.box_px == (bridged.x_min, bridged.y_min, bridged.x_max, bridged.y_max)
            similarity = done.get(i)
            targets.append(replace(t, similarity=None if similarity is None else round(similarity, 3), visual=visual,
                                   uncompared=i in late))
        return replace(obs, targets=tuple(targets))

    @staticmethod
    def _bgr(frame: Frame) -> Any:
        """The colour picture when the frame has one (the grey one is made from it)."""
        image = getattr(frame, "image", None)
        return image if getattr(image, "ndim", 0) == 3 else None

    def _learn(self, session: Session, grey: Any, bgr: Any = None) -> None:
        """The detection the followed track took becomes part of its template (a find of the template itself never
        does: it would only confirm itself)."""
        taken, track = session.taken, session.track
        if taken is None or taken.visual or track is None or taken.box_px is None:
            return
        from .appearance import Appearance  # noqa: PLC0415

        g = self.cfg.guidance
        alpha = g.template_alpha
        mine = self._bank.get(track.id)
        if mine is None:
            parent = self._bank.get(track.parent) if track.parent else None
            if parent is not None:
                mine = self._bank[track.id] = parent.copy()  # a relock inherits what the lost target looked like
                mine.update(grey, taken.box_px, alpha, g.reacquire_min_similarity, bgr=bgr)
            else:
                self._bank[track.id] = Appearance(grey, taken.box_px, bgr=bgr, identity=self.cfg.camera.identity)
            # The oldest goes, except the ones a track in play is compared with: the lost lock's template while
            # its prior is alive must outlast the newer ones a flurry of false tracks makes.
            keep = set(session.reference_ids())
            while len(self._bank) > MAX_TEMPLATES:
                oldest = next((k for k in self._bank if k not in keep), None)
                if oldest is None:
                    break
                self._bank.pop(oldest)
            return
        if not mine.update(grey, taken.box_px, alpha, g.reacquire_min_similarity):
            self._count("template-update-refused")  # looks nothing like the target: not learnt, whoever took it

    def _measure_ego(self, frame: Frame, session: Session) -> Any:
        """The camera's motion since the previous frame this worker saw, from the picture. A frame without pixels
        has none; a failure of the measure is counted and, like the first frame after a restart of the chain, is a
        result without a matrix: the tracks then widen by the no-matrix variance instead of staying as they were."""
        from .egomotion import EgoResult  # noqa: PLC0415

        image = frame.image
        if self._ego is None or getattr(image, "ndim", 0) < 2:
            return None
        if not session.tracking():
            self._ego.reset()  # nothing to carry through the camera's motion: the 15 ms are not spent
            return None
        try:
            result = self._ego(image, session.exclude_box(frame.width))
        except Exception:  # OpenCV raises its own error types: a frame it cannot use is no result
            self._count("ego-motion-error")
            self._ego.reset()
            return EgoResult(None)
        if result is None:
            return EgoResult(None)
        if result.overrun:
            self._count("ego-motion-overrun")  # abandoned: the tracks widen by the no-matrix variance this frame
        return result

    def _forget_ego(self) -> None:
        if self._ego is not None:
            self._ego.reset()

    def _send(self, conn: WsConnection, messages: list[Message]) -> bool:
        sent = False
        for message in messages:
            kind = message["type"]
            if kind in ("measurement", "candidate") and not select.select([], [conn.sock], [], 0.0)[1]:
                self._count("dropped:socket-busy")
                continue
            text = json.dumps(message, separators=(",", ":"), allow_nan=False)
            if len(text) > MAX_MESSAGE_BYTES:  # ASCII: characters are bytes
                raise SessionEnd("message-too-big", f"a {kind} of {len(text)} bytes (labels too many or too long)")
            conn.send_text(text)
            self._count(f"sent:{kind}")
            sent = True
            traced = self._traced
            if traced is not None and kind in ("measurement", "candidate"):
                at = self.now_ns()
                traced.update(sent=kind, sent_mono_ns=at,
                              age_ms=round((at - message["captured_at"]["mono_ns"]) / MS, 1))
        return sent

    # ---- ends and failures -------------------------------------------------------------------------

    def _closed(self, closed: WsClosed) -> None:
        refused = self.session.refused if self.session is not None else None
        self._drop()
        self._count(f"closed:{closed.code if closed.code in CLOSE_CODES else 'other'}")
        self._failed(refused or ("node-restarting" if closed.code == 1012 else "closed"), str(closed)[:200])

    def _failed(self, code: str, detail: str, retry_after_s: float | None = None, *,
                retry_s: float | None = None) -> None:
        """No stream, for this reason; try again after the backoff (or `retry_s`, which is not a failure)."""
        wait_s = retry_s if retry_s is not None else max(self._backoff_s, retry_after_s or 0.0)
        if retry_s is None:
            self._backoff_s = min(BACKOFF_MAX_S, self._backoff_s * BACKOFF_FACTOR)
        self._retry_at_ns = self.now_ns() + int(wait_s * NS)
        self._last_end = f"{code}: {detail}"
        reason = f"guidance:{code}"
        if reason != self._reason:
            self.health.recover(self._reason)
            self._reason = reason
        self.health.degrade(reason, detail)

    def _drop(self) -> None:
        conn, self.conn, self.session, self._snapshot = self.conn, None, None, None
        self._open = False
        with self._lock:
            self._slot = None  # a new connection starts from frames taken after it (contract R2)
        self._report_fit({})  # the limits were that session's
        if conn is not None:
            conn.abort()

    def _hang_up(self, reason: str) -> None:
        conn, session = self.conn, self.session
        if conn is not None and session is not None:
            with contextlib.suppress(WsClosed, WsError, SessionEnd, OSError):
                self._send(conn, session.release(reason, self.now_ns()))
                conn.close(1000, reason, wait_s=CLOSE_WAIT_S)
        self._drop()

    def release(self, reason: str) -> None:
        """Give the lock up and stay connected. On the worker's thread."""
        if self.conn is not None and self.session is not None:
            self._send(self.conn, self.session.release(reason, self.now_ns()))

    def _report_fit(self, misses: dict[str, str]) -> None:
        for code in FIT_REASONS:
            if code in misses:
                if code not in self._reported_misses:
                    self._count(f"camera-unfit:{code}")
                    log(LOG, logging.WARNING, "guidance-camera-unfit", limit=code, detail=misses[code])
                self.health.degrade(f"guidance:{code}", misses[code])
            elif code in self._reported_misses:
                self.health.recover(f"guidance:{code}")
        self._reported_misses = frozenset(misses)

    def _sleep(self, seconds: float) -> None:
        if select.select([self._wake_r], [], [], seconds)[0]:
            self._drain_wake()

    def _drain_wake(self) -> None:
        with contextlib.suppress(BlockingIOError):
            self._wake_r.recv(4096)

    def close(self) -> None:
        """On the worker's thread at shutdown: the lock is given up and the stream closed (1000), bounded."""
        self._hang_up("app-stopping")
        self._wake_r.close()
        self._wake_w.close()

    def status(self) -> dict[str, Any]:
        """From any thread: the worker replaces its snapshot whole, about four times a second."""
        return {"connected": self._open, "attempts": self._attempts, "last_failure": self._last_end,
                "frame_errors": self._frame_errors, **(self._snapshot or {"state": "disconnected"})}
