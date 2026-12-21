"""The app's side of the node's local target stream, without I/O: the detection-to-measurement mapping,
the association of one target across frames, and the protocol state of one connection.

Contract: swarm-orchestrator docs/api/guidance-stream.md and guidance-v1.schema.json (stream 1.1, read at
release/2026-12-14, 83ed5b73; of later additions the welcome's `task_limits`, `measurement.camera_pitch_deg` and
`measurement.camera_attitude`). **The app measures; the node decides; the drone's own gateway flies.** The
worker that owns the connection is guidance_link.py, the WebSocket is wsclient.py.

Rules kept here (each has a test):
- **The node's limits are the limits.** Frame age, capture 1-sigma and rates come from `welcome`
  (`task_limits.<task>` over `limits`, when the node sends them); none is a constant of this module.
- **Never late.** At send time a capture that is too old, in the future, or not newer than the last one sent
  is dropped and counted. Nothing is queued for later.
- **A frame whose capture sigma is over the node's bound is still sent, with its true sigma.** The node
  accepts it and holds (`capture-uncertain`), which says on the wire what is wrong. `CameraFit` says the same
  on our side, lock or no lock, so it is known before the drone needs the stream.
- **One object per track id** (track.py: a constant-velocity Kalman filter, gated nearest neighbour in the
  Mahalanobis distance). Missed frames are sent as `visible: false`. The locked track coasts until the
  node's own lost-after time (`welcome` `limits.lost_after_ms`) without a detection, so a target that comes
  back while the node still holds the lock is measured under the same id; an unlocked track is over after
  `max_missed_frames` looked-at frames. A blind camera (streamhealth.py) sends nothing: the node sees
  silence, which the contract reads as "the stream died", not "looked and saw nothing".
- **A relock follows the previous lock.** After a locked track ends (the node released it, or it was over),
  the next track of that subject is the detection nearest the old track's prediction within the relock gate,
  for `relock_window_s`; a detection outside it is refused and counted, never the most confident in frame.
- **Nothing survives a connection** (contract R2): a Session is one connection.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from .config import GroundGateConfig
from .egomotion import EgoResult
from .groundgate import GroundView, evaluate
from .model import CameraAttitude, CaptureBasis, Detection, Frame
from .reports import CameraModel
from .track import Attitude, Motion, Track, rotation_shift

MS = 1_000_000
NS = 1_000_000_000

# The contract's transport constants (x-swarm-contract). The limits are not here: `welcome` carries them.
STREAM_VERSION = "1.1"
SUBPROTOCOL = "swarm-guidance.v1"
PATH = "/api/v2/local/target"
MAX_MESSAGE_BYTES = 4096
TASK = "target_servo"
RATE_WINDOW_S = 2.0
MAX_FUTURE_MS = 100
ANGLE_MARGIN_RAD = 0.02
BACKOFF_INITIAL_S, BACKOFF_FACTOR, BACKOFF_MAX_S = 0.5, 2.0, 5.0
CAPTURE_SIGMA_DEFAULT_US: dict[str, int] = {"mid_exposure_row": 1000, "frame_start": 20_000, "arrival": 50_000}
MAX_LABELS = 32
LOST_AFTER_DEFAULT_S = 3.0  # the contract's lost-after, used until `welcome` states the node's own
MAX_LOST_AFTER_S = 30.0  # a node's value is believed up to this: a coasting track is never kept for ever
RELOCK_WINDOW_DEFAULT_S = 15.0

PING_INTERVAL_S = 1.5  # the contract asks for one at least every 2 s while idle
CANDIDATE_INTERVAL_S = 0.5
GRANT_GRACE_S = 1.0  # a grant can cross our local expiry of its acquire
NODE_SILENT_S = 5.0  # the node sends guidance_state at 2 Hz: this long without a word, it is gone
SEND_MARGIN_MS = 2.0  # our clock read to the node's receipt, on loopback
MAX_TARGETS = 64
# The Session's defaults for a caller that states none; the service states both from its configuration
# (guidance.reacquire_min_similarity, guidance.size_ratio_max).
REACQUIRE_MIN_SIMILARITY = 0.45  # normalised correlation of a box with the lost target's template
SIZE_RATIO_MAX = 2.5  # a re-acquired box is within this ratio of the old track's width
EDGE_PX = 2.0  # a box within this of the picture's border is cut off by it (reports.EDGE_PX)
DUPLICATE_IOU = 0.5  # boxes of one label overlapping this much (intersection over union) are one object
DUPLICATE_CONTAINED = 0.8  # or one lying this far inside the other
PART_AREA_RATIO = 1.0 / 0.6  # a part: its box has under 0.6 of the area of the whole's
MAX_ENDED_LOCKS = 16
FIT_WINDOW, FIT_OVER = 50, 5  # frames looked back on, and how many over a limit mean the camera cannot meet it

ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
STATES = frozenset({"idle", "candidate", "locked", "tracking", "holding", "released"})
HOLD_REASONS = frozenset({"stale", "not-visible", "low-rate", "capture-uncertain", "low-confidence"})
RELEASE_REASONS = frozenset({
    "operator-released", "app-released", "lost", "stale-stream", "geofence", "low-battery", "pilot-takeover",
    "fc-failsafe", "landed", "landing-hold", "mode-changed", "task-ended"})
ERROR_CODES = frozenset({
    "invalid-json", "invalid-field", "unknown-field", "hello-required", "hello-repeated", "unsupported-version",
    "unknown-camera", "camera-too-slow", "unknown-label", "not-locked", "wrong-track", "out-of-order", "stale",
    "rate-limited", "out-of-view"})
LOCK_REFUSALS = frozenset({"lock-active", "task-not-declared"})
# A lock that ended because the picture of the target was lost (the node's words) is followed by a relock on that
# same object. Any other end (the task finished, the operator or the app let go, a failsafe) leaves nothing to follow.
DISTANCE_WEIGHT = 0.5  # similarity that the gate's edge costs a candidate against one at the filter's prediction
LOST_RELEASES = frozenset({"lost", "stale-stream"})

Message = dict[str, Any]
Count = Callable[[str], None]
Note = Callable[[str, dict[str, Any]], None]


def known(value: object, codes: frozenset[str]) -> str:
    """A node-sent code safe for a counter key or the status: itself when known, else "other"."""
    return value if isinstance(value, str) and value in codes else "other"


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def _pixels_per_frame_width(frame_width_px: int) -> float:
    """The factor from the tracks' unit (frame widths) to a frame's pixels. A width that is not one is refused, not
    defaulted: with `obs.frame_width or 1` (before 2026-12-20) the expected place came out in frame widths and was
    compared with boxes in pixels, so "the box nearest the target" was the one nearest the top-left corner."""
    if isinstance(frame_width_px, bool) or not isinstance(frame_width_px, int) or frame_width_px <= 0:
        raise ValueError(f"a frame's width in pixels is a positive integer, not {frame_width_px!r}")
    return float(frame_width_px)


class SessionEnd(Exception):
    """The app ends the connection: `reason` is a fixed code, `detail` is for people."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


# ---- detections to measurements ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Target:
    """One detection of a mission subject, in the stream's terms (undistorted angles from the optical axis)."""

    subject: str
    confidence_pct: int
    capture_mono_ns: int
    angle_x_rad: float
    angle_y_rad: float
    size_x_rad: float
    size_y_rad: float
    u: float  # the box centre in frame widths, both axes: the association's plane
    v: float
    # Radians of angle per frame width of image at this point (the camera model's local scale): what turns the
    # smoothed centre of a track back into the angles sent. 0 where unknown: the box is sent as it is.
    kx: float = 0.0
    ky: float = 0.0
    width: float = 0.0  # the box's width, frame widths: the centre is less sure of a larger box
    height: float = 0.0  # the box's height, frame widths
    edge: bool = False  # the picture's border cuts the box off: its centre is not the object's
    box_px: tuple[float, float, float, float] | None = None  # x0, y0, x1, y1 in the frame's pixels (appearance.py)
    # How much the box looks like the target it is compared with (appearance.Appearance.similarity, -1..1), None
    # when nothing was compared; and whether the box is the template's own find (a bridge over a missed detection).
    similarity: float | None = None
    visual: bool = False
    # The box was not compared although a template exists (the frame's comparison cap or time budget): identity is
    # NOT proven for it, unlike a box with no template to compare with (similarity None, uncompared False).
    uncompared: bool = False

    def fields(self) -> Message:
        return {"confidence_pct": self.confidence_pct, "angle_x_rad": self.angle_x_rad,
                "angle_y_rad": self.angle_y_rad, "size_x_rad": self.size_x_rad, "size_y_rad": self.size_y_rad}


@dataclass(frozen=True, slots=True)
class Observation:
    """One processed frame: what it showed, and when it was taken. No targets means looked and saw none."""

    capture_mono_ns: int
    basis: CaptureBasis
    sigma_us: int | None  # None: the contract's default for the basis applies
    targets: tuple[Target, ...] = ()
    # The camera's pitch as the gimbal measured it for this frame, only when its tilt follows the height
    # (guidance_link.py): sent with the measurement, which the node then places with it.
    camera_pitch_deg: float | None = None
    # The gimbal's attitude at this frame's capture, from its stream (gimbal_stream.py). Set only for a node whose
    # camera declaration says mount.yaw_source: measured (guidance_link.py): another node refuses an unknown field.
    camera_attitude: CameraAttitude | None = None
    # How the camera moved since the previous frame this session saw, from the picture (egomotion.EgoResult; None
    # when nobody measures it, `h` None when it could not be).
    ego: EgoResult | None = None
    # The frame's width in PIXELS: what turns a track's place (frame widths) into the frame's pixels, for the motion
    # matrix and for every pixel box (`Target.box_px`). `observe` always sets it from the frame itself, with or
    # without a motion measure; 0 only in an observation built by hand without a picture (nothing is carried then).
    frame_width_px: int = 0
    # What the ground-distance check needs for this frame (groundgate.py), or why there is none (`ground_why`).
    ground: GroundView | None = None
    ground_why: str = ""
    # The targets again, each with its similarity to the followed target's template (`Target.similarity`,
    # `uncompared`), worked out on the first call only (guidance_link.py). The comparison costs milliseconds and is
    # read only where identity is in question (Session._looked): a frame in which nothing is ambiguous never pays it.
    # None: nothing to compare with, or the targets already carry their similarities.
    appearance: Callable[[], tuple[Target, ...]] | None = None

    @property
    def effective_sigma_us(self) -> int:
        return self.sigma_us if self.sigma_us is not None else CAPTURE_SIGMA_DEFAULT_US[self.basis]

    def captured_at(self, capture_mono_ns: int) -> Message:
        out: Message = {"mono_ns": capture_mono_ns, "basis": self.basis}
        if self.sigma_us is not None:
            out["sigma_us"] = self.sigma_us
        return out


def merge_duplicates(detections: Sequence[Detection], iou_min: float = DUPLICATE_IOU,
                     contained_min: float = DUPLICATE_CONTAINED, larger: float = PART_AREA_RATIO) -> list[Detection]:
    """One box per object: of two boxes of one label that overlap as one object does (IoU of `iou_min`, or one
    inside the other to `contained_min` of its area) the more confident is kept (non-maximum suppression), except
    that a box which is a part of a clearly larger one (the larger has `larger` times its area) gives way to the
    larger, with the better confidence of the two: close up a detector boxes the whole target pad and its
    brighter half, and the centre of the whole is the one wanted. Two similar boxes that merely touch or overlap
    a little (two target pads side by side) are both kept."""
    kept: list[Detection] = []
    for d in sorted(detections, key=lambda d: -d.confidence):
        for i, k in enumerate(kept):
            if k.label == d.label and _overlap(k, d, iou_min, contained_min):
                if _area(d) >= larger * _area(k):
                    kept[i] = replace(d, confidence=max(d.confidence, k.confidence))
                break
        else:
            kept.append(d)
    return kept


def _area(d: Detection) -> float:
    return (d.x_max - d.x_min) * (d.y_max - d.y_min)


def _overlap(a: Detection, b: Detection, iou_min: float, contained_min: float) -> bool:
    w = min(a.x_max, b.x_max) - max(a.x_min, b.x_min)
    h = min(a.y_max, b.y_max) - max(a.y_min, b.y_min)
    if w <= 0 or h <= 0:
        return False
    inter = w * h
    area_a, area_b = (a.x_max - a.x_min) * (a.y_max - a.y_min), (b.x_max - b.x_min) * (b.y_max - b.y_min)
    return inter / (area_a + area_b - inter) >= iou_min or inter / min(area_a, area_b) >= contained_min


def observe(frame: Frame, detections: Sequence[Detection], camera: CameraModel, subjects: Mapping[str, str],
            capture_sigma_us: int | None = None) -> Observation:
    """The frame in the stream's terms. `detections` are those the service reports (videofeed.reported);
    the stream's label of a target pad is its subject id. Raises ValueError (MappingError) when the camera
    model cannot place a pixel. `capture_sigma_us` wins over the source's own sigma, as in the reports.

    `distance_m` is not here: this app has no range yet (docs/camera-integration-2026-12-16.md T2), and a
    guess would be worse than the node's flat-ground fallback."""
    sx, sy = camera.width_px / frame.width, camera.height_px / frame.height
    targets = []
    for d in sorted(merge_duplicates(detections), key=lambda d: -d.confidence)[:MAX_TARGETS]:
        u, v = (d.x_min + d.x_max) / 2, (d.y_min + d.y_max) / 2
        x0, y0 = camera.normalised(d.x_min * sx, d.y_min * sy)
        x1, y1 = camera.normalised(d.x_max * sx, d.y_max * sy)
        xc, yc = camera.normalised(u * sx, v * sy)
        angles = (math.atan(xc), math.atan(yc), abs(math.atan(x1) - math.atan(x0)), abs(math.atan(y1) - math.atan(y0)))
        if not all(math.isfinite(a) for a in angles):
            raise ValueError("the camera model gives no finite angle")
        ax, ay, size_x, size_y = (round(a, 6) for a in angles)
        step = 0.01 * frame.width  # a hundredth of the picture's width, for the local scale
        kx = (math.atan(camera.normalised((u + step) * sx, v * sy)[0]) - math.atan(xc)) / 0.01
        ky = (math.atan(camera.normalised(u * sx, (v + step) * sy)[1]) - math.atan(yc)) / 0.01
        targets.append(Target(subjects[d.label], round(100 * d.confidence), frame.capture_at_row(v), ax, ay,
                              size_x, size_y, u / frame.width, v / frame.width,
                              kx if math.isfinite(kx) else 0.0, ky if math.isfinite(ky) else 0.0,
                              (d.x_max - d.x_min) / frame.width,
                              (d.y_max - d.y_min) / frame.width,
                              d.x_min <= EDGE_PX or d.y_min <= EDGE_PX or d.x_max >= frame.width - EDGE_PX
                              or d.y_max >= frame.height - EDGE_PX,
                              (d.x_min, d.y_min, d.x_max, d.y_max)))
    sigma = capture_sigma_us if capture_sigma_us is not None else frame.sigma_us
    return Observation(frame.capture_mono_ns, frame.basis, sigma, tuple(targets), frame_width_px=frame.width)


# ---- the node's limits and whether this camera meets them -------------------------------------------


@dataclass(frozen=True, slots=True)
class Limits:
    min_rate_hz: float
    max_rate_hz: float
    max_frame_age_ms: float
    max_capture_sigma_us: float

    @classmethod
    def from_welcome(cls, m: Mapping[str, Any], task: str) -> Limits:
        """`limits`, with what `task_limits.<task>` (an optional field, proposed for stream 1.2) replaces."""
        merged: dict[str, object] = {}
        per_task = m.get("task_limits")
        for source in (m.get("limits"), per_task.get(task) if isinstance(per_task, dict) else None):
            if isinstance(source, dict):
                merged.update(source)
        values = {}
        for name in cls.__slots__:
            value = _number(merged.get(name))
            if value is None or value < 0 or (value == 0 and name != "max_capture_sigma_us"):
                raise SessionEnd("invalid-welcome", f"limits.{name} is missing or not a positive number")
            values[name] = value
        return cls(**values)

    def as_dict(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in self.__slots__}


class _Exceeded:
    """Whether a limit is broken, over the last FIT_WINDOW frames: set by FIT_OVER frames over it, cleared
    only by a window without one (a value that hovers at the limit does not toggle readiness)."""

    def __init__(self) -> None:
        self._over: deque[bool] = deque(maxlen=FIT_WINDOW)
        self.broken = False

    def add(self, over: bool) -> None:
        self._over.append(over)
        n = sum(self._over)
        if n >= FIT_OVER:
            self.broken = True
        elif n == 0 and len(self._over) == FIT_WINDOW:
            self.broken = False


class CameraFit:
    """Can this camera meet the node's limits? Judged on every processed frame from `welcome` on."""

    def __init__(self, limits: Limits, now_ns: int) -> None:
        self.limits, self.since_ns = limits, now_ns
        self._age, self._sigma = _Exceeded(), _Exceeded()
        self._arrivals: deque[int] = deque(maxlen=1024)
        self.age_ms: float | None = None
        self.sigma_us: int | None = None
        self.rate_hz: float | None = None  # None until a whole window has been seen

    def frame(self, obs: Observation, now_ns: int) -> None:
        self.age_ms = (now_ns - obs.capture_mono_ns) / MS
        self.sigma_us = obs.effective_sigma_us
        self._age.add(self.age_ms + SEND_MARGIN_MS > self.limits.max_frame_age_ms)
        self._sigma.add(self.sigma_us > self.limits.max_capture_sigma_us)
        self._arrivals.append(now_ns)

    def tick(self, now_ns: int) -> None:
        window = int(RATE_WINDOW_S * NS)
        while self._arrivals and self._arrivals[0] <= now_ns - window:
            self._arrivals.popleft()
        if now_ns - self.since_ns >= window:
            self.rate_hz = len(self._arrivals) / RATE_WINDOW_S

    def misses(self) -> dict[str, str]:
        """The limits not met: a fixed code to what was measured, in words."""
        out = {}
        if self._age.broken:
            out["frame-age"] = (f"frames are {self.age_ms or 0:.0f} ms old when ready to send, the node takes "
                                f"{self.limits.max_frame_age_ms:g} ms: they are dropped here, not sent")
        if self._sigma.broken:
            out["capture-sigma"] = (f"the capture time's 1-sigma is {self.sigma_us} us, the node uses at most "
                                    f"{self.limits.max_capture_sigma_us:g} us: it holds and never uses them")
        if self.rate_hz is not None and self.rate_hz < self.limits.min_rate_hz:
            out["low-rate"] = f"{self.rate_hz:g} frames/s processed, the node needs {self.limits.min_rate_hz:g}"
        return out

    def as_dict(self) -> dict[str, Any]:
        misses = self.misses()
        return {"meets_limits": not misses if self.age_ms is not None else None, "misses": misses,
                "frame_age_ms": None if self.age_ms is None else round(self.age_ms, 1),
                "capture_sigma_us": self.sigma_us, "rate_hz": self.rate_hz, "limits": self.limits.as_dict()}


# ---- one connection ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Hello:
    """What the app declares. `tasks` is what it can serve: the service declares target_servo alone (the
    conformance driver, tools/guidance_harness_app.py, adds `follow` to reach the harness's other scenarios)."""

    app_version: str
    camera_id: str
    frame_rate_hz: float
    labels: tuple[str, ...]
    tasks: tuple[str, ...] = (TASK,)

    def message(self) -> Message:
        return {"type": "hello", "version": STREAM_VERSION, "app_version": self.app_version,
                "camera_id": self.camera_id, "frame_rate_hz": self.frame_rate_hz, "tasks": list(self.tasks),
                "labels": list(self.labels)}


@dataclass
class Acquire:
    request_id: str
    labels: tuple[str, ...]  # the asked labels we can propose, in the node's order
    deadline_ns: int
    answered: bool = False
    # The track of a lock that was lost (LOST_RELEASES), for this acquire's relock to follow and for no other: it
    # lives and dies with this request.
    prior: Track | None = None


@dataclass(frozen=True)
class Lock:
    lock_id: str
    track_id: str
    task: str
    subject: str
    granted_ns: int


@dataclass
class NodeState:
    """The node's last guidance_state, reduced to known values."""

    state: str = "idle"
    gate: str = "closed"
    reason: str | None = None
    rate_hz: float = 0.0
    accepted: int = 0
    dropped: dict[str, int] = field(default_factory=dict)


class Session:
    """One connection's protocol state. Every method takes the monotonic time and returns the messages to send
    now, in order. Not thread-safe: the link's worker owns it."""

    def __init__(self, hello: Hello, track_ids: Iterator[int], now_ns: int, *, gate: float, max_missed: int,
                 count: Count, note: Note = lambda event, fields: None, propose: bool = False,
                 motion: Motion | None = None, lost_after_s: float = LOST_AFTER_DEFAULT_S,
                 relock_gate: float | None = None, relock_window_s: float = RELOCK_WINDOW_DEFAULT_S,
                 attitude_at: Callable[[int], Attitude | None] | None = None,
                 confirm: tuple[int, int] = (3, 5), reacquire_min_similarity: float = REACQUIRE_MIN_SIMILARITY,
                 size_ratio_max: float = SIZE_RATIO_MAX, bridge_s: float = 1.0, age_warn_ms: float = 0.0) -> None:
        self.hello, self.max_missed = hello, max_missed
        # A measurement or candidate sent with less than this left before the node's max_frame_age is counted
        # `sent-near-age-limit` (0: never): the frames that a few more milliseconds of work would have cost.
        self.age_warn_ms = age_warn_ms
        self._targets: tuple[Target, ...] = ()  # the frame being processed: its targets ...
        self._appearance: Callable[[], tuple[Target, ...]] | None = None  # ... and their similarities, on demand
        self.looked = False  # the frame just processed asked for its similarities (the comparison ran)
        # `gate` is the Euclidean ceiling of the association (frame widths); the filter's own gate is inside it.
        self.motion = replace(motion or Motion(), max_gate=gate)
        self.relock_gate = gate if relock_gate is None else relock_gate
        # Replaced by the node's own lost-after when `welcome` carries it: the locked track coasts that long.
        self.lost_after_s, self.relock_window_s = lost_after_s, relock_window_s
        self.bridge_s = bridge_s  # a template find counts at most this long after the last real detection
        self.count, self.note = count, note
        # The camera's attitude at a capture instant (None: none sampled around it). Two samples give the image
        # displacement the camera's own turn caused, so a track is predicted through a turn instead of guessing a
        # speed (track.rotation_shift). Without it the gate only grows with the time unseen.
        self.attitude_at = attitude_at
        # guidance.ground_gate (groundgate.py): None is OFF, exactly the pixel gate. The view is the frame's, set by
        # on_frame; `ground_counts` are the totals the status shows.
        self.ground_cfg: GroundGateConfig | None = None
        self._ground: GroundView | None = None
        self._ground_why = ""
        self.ground_counts: dict[str, int] = {}
        self._ground_last_fallback = ""
        self._ego_frame = False  # this frame carries a camera-motion measurement (egomotion.py)
        # Identity (appearance.py): a target found again after a silence, or a relock, must look like the one lost
        # (similarity at least this when it was compared) and be of a consistent size (within this ratio).
        self.reacquire_min_similarity, self.size_ratio_max = reacquire_min_similarity, size_ratio_max
        self.taken: Target | None = None  # the detection the followed track took from the frame just processed
        self.confirm = confirm  # (need, window): a track is proposed or locked once seen in `need` of `window` frames
        self.propose = propose  # propose unasked while idle (the conformance driver only)
        self._track_ids = track_ids
        self.last_tx_ns = self.last_rx_ns = self.last_ping_ns = now_ns
        self.session_id: str | None = None
        self.client_id: str | None = None
        self.node_version: str | None = None
        self.welcome: Message = {}
        self.fit: CameraFit | None = None  # set by welcome
        self.fov_rad: tuple[float, float] = (math.pi, math.pi)
        self.refused: str | None = None  # the error that answered hello
        self.acquire: Acquire | None = None
        self.last_request_id: str | None = None
        self.track: Track | None = None
        # The track of the lock in force that was lost with it still held (the node's lost-after passed), for the
        # candidates under that lock; after the lock ends it is followed by the acquires after it
        # (`Acquire.prior`) until it expires
        # or a lock is granted.
        self.prior: Track | None = None
        # The track of a lock that ended lost (LOST_RELEASES), kept for the acquires within `relock_window_s`.
        self.carried: Track | None = None
        self.lock: Lock | None = None
        self.ended_locks: deque[str] = deque(maxlen=MAX_ENDED_LOCKS)
        self.locked_tracks: deque[str] = deque(maxlen=MAX_ENDED_LOCKS)  # ids that were ever under a lock
        self.last_release: str | None = None
        self.seq = 0
        self.ping_id = 0
        self._last_capture_ns = -1
        self._last_frame_ns = -1  # the capture time of the last frame the session took
        self._sends: deque[int] = deque()
        self._candidate_at: tuple[str, int] | None = None  # (track id, when)
        self.node = NodeState()

    @property
    def welcomed(self) -> bool:
        return self.fit is not None

    def start(self, now_ns: int) -> list[Message]:
        return self._out(now_ns, self.hello.message())

    def _out(self, now_ns: int, *messages: Message) -> list[Message]:
        if messages:
            self.last_tx_ns = now_ns
        return list(messages)

    # ---- from the node ---------------------------------------------------------------------------

    def on_message(self, m: Mapping[str, Any], now_ns: int) -> list[Message]:
        self.last_rx_ns = now_ns
        kind = m.get("type")
        handlers: dict[str, Callable[[Mapping[str, Any], int], list[Message]]] = {
            "welcome": self._on_welcome, "acquire": self._on_acquire, "lock_granted": self._on_granted,
            "lock_refused": self._on_lock_refused, "guidance_state": self._on_state,
            "lock_released": self._on_released, "error": self._on_error, "pong": lambda m, now: [],
        }
        handler = handlers.get(kind) if isinstance(kind, str) else None
        if handler is None:
            self.count("ignored:unknown-message")
            return []
        if not self.welcomed and kind not in ("welcome", "error"):
            self.count("ignored:before-welcome")
            return []
        return handler(m, now_ns)

    def _on_welcome(self, m: Mapping[str, Any], now_ns: int) -> list[Message]:
        if self.welcomed:
            self.count("ignored:repeated-welcome")
            return []
        version = str(m.get("version"))[:16]
        if version.split(".")[0] != STREAM_VERSION.split(".", maxsplit=1)[0]:
            raise SessionEnd("unsupported-version", f"the node speaks stream {version}, this app {STREAM_VERSION}")
        limits = Limits.from_welcome(m, self.hello.tasks[0])
        camera = m.get("camera")
        intrinsics = camera.get("intrinsics") if isinstance(camera, dict) else None
        if not isinstance(camera, dict) or not isinstance(intrinsics, dict) or camera.get("id") != self.hello.camera_id:
            raise SessionEnd("invalid-welcome", f"not the camera we named ({self.hello.camera_id})")
        hfov, vfov = _number(intrinsics.get("hfov_deg")), _number(intrinsics.get("vfov_deg"))
        if hfov is None or vfov is None or not (0 < hfov <= 180 and 0 < vfov <= 180):
            raise SessionEnd("invalid-welcome", "the camera has no field of view")
        self.fov_rad = (math.radians(hfov), math.radians(vfov))
        limits_m = m.get("limits")
        lost_ms = _number(limits_m.get("lost_after_ms")) if isinstance(limits_m, dict) else None
        if lost_ms is not None and lost_ms > 0:
            self.lost_after_s = min(lost_ms / 1000.0, MAX_LOST_AFTER_S)
        self.session_id, self.client_id = str(m.get("session_id"))[:64], str(m.get("client_id"))[:64]
        self.node_version, self.welcome = version, dict(m)
        self.fit = CameraFit(limits, now_ns)
        return []

    def _on_acquire(self, m: Mapping[str, Any], now_ns: int) -> list[Message]:
        request_id, labels, expires = m.get("request_id"), m.get("labels"), _number(m.get("expires_ms"))
        if (not isinstance(request_id, str) or not ID_RE.match(request_id) or not isinstance(labels, list)
                or expires is None or expires <= 0):
            self.count("ignored:invalid-acquire")
            return []
        if request_id == self.last_request_id:
            self.count("ignored:repeated-acquire")
            return []
        if m.get("task") not in self.hello.tasks:
            self.count("ignored:acquire-task")
            return []
        if self.lock is not None:
            self.count("ignored:acquire-while-locked")
            return []
        self.last_request_id = request_id
        ours = tuple(x for x in labels[:MAX_LABELS] if isinstance(x, str) and x in self.hello.labels)
        self.note("guidance-acquire", {"request": request_id, "labels": [str(x)[:64] for x in labels[:8]],
                                       "known": bool(ours)})
        if not ours:
            self.count("acquire-unknown-label")  # never proposed: the acquire lapses, as the contract says
            return []
        self.count("acquire")
        self.acquire = Acquire(request_id, ours, now_ns + int(min(expires, 60_000.0) * MS))
        # A new question gets a new track. What a lost lock leaves is followed by the acquires that come after it,
        # until it expires (`relock_window_s`) or a lock is granted: the node re-issues an acquire when its first
        # one lapses, and the second must not forget what was lost.
        self.acquire.prior = self.carried
        self.track = None
        return []  # answered from the next frame, which is newer than any already seen

    def _on_granted(self, m: Mapping[str, Any], now_ns: int) -> list[Message]:
        lock_id, track = m.get("lock_id"), self.track
        if not isinstance(lock_id, str) or not ID_RE.match(lock_id):
            self.count("ignored:invalid-grant")
            return []
        if lock_id in self.ended_locks or (self.lock is not None and self.lock.lock_id == lock_id):
            self.count("ignored:repeated-grant")
            return []
        proposed = track is not None and m.get("track_id") == track.id and m.get("task") in self.hello.tasks
        if self.lock is not None or track is None or not proposed:
            # A lock on something this app did not propose cannot be measured: given back, not faked.
            self.count("grant-given-back")
            self.ended_locks.append(lock_id)
            return self._out(now_ns, {"type": "release", "lock_id": lock_id, "reason": "not-proposed"})
        self.lock = Lock(lock_id, track.id, str(m["task"]), track.subject, now_ns)
        self.prior = self.carried = None  # the relock happened: this track is the one followed now
        self.locked_tracks.append(track.id)
        self.acquire, self.last_release = None, None
        self.node = NodeState(state="locked")
        self.count("lock-granted")
        self.note("guidance-locked", {"lock": lock_id, "track": track.id, "subject": track.subject})
        return []

    def _on_lock_refused(self, m: Mapping[str, Any], now_ns: int) -> list[Message]:
        self.count(f"lock-refused:{known(m.get('reason'), LOCK_REFUSALS)}")
        return []

    def _on_state(self, m: Mapping[str, Any], now_ns: int) -> list[Message]:
        lock_id = m.get("lock_id")
        if lock_id is not None and (self.lock is None or lock_id != self.lock.lock_id):
            self.count("ignored:state-of-another-lock")
            return []
        reason, dropped = m.get("reason"), m.get("dropped")
        accepted = _number(m.get("accepted"))
        counts: dict[str, int] = {}
        for code, n in (dropped.items() if isinstance(dropped, dict) else ()):
            if (value := _number(n)) is not None:
                key = known(code, ERROR_CODES)
                counts[key] = counts.get(key, 0) + int(value)
        new = NodeState(known(m.get("state"), STATES), "open" if m.get("gate") == "open" else "closed",
                        None if reason is None else known(reason, HOLD_REASONS | RELEASE_REASONS),
                        _number(m.get("rate_hz")) or 0.0, int(accepted or 0), counts)
        if (new.state, new.reason) != (self.node.state, self.node.reason) and lock_id is not None:
            self.note("guidance-state", {"state": new.state, "reason": new.reason, "accepted": new.accepted,
                                         "dropped": new.dropped})
        self.node = new
        return []

    def _on_released(self, m: Mapping[str, Any], now_ns: int) -> list[Message]:
        lock_id, reason = m.get("lock_id"), known(m.get("reason"), RELEASE_REASONS)
        if self.lock is None or lock_id != self.lock.lock_id:
            if isinstance(lock_id, str) and ID_RE.match(lock_id) and lock_id not in self.ended_locks:
                self.ended_locks.append(lock_id)  # its grant, should it come later, is not a lock any more
            self.count("ignored:release-of-another-lock")
            return []
        self._end_lock(reason)
        self.count(f"released:{reason}")
        return []

    def _end_lock(self, reason: str) -> None:
        lock = self.lock
        assert lock is not None
        self.ended_locks.append(lock.lock_id)
        self.lock, self.last_release = None, reason
        last = self.track if self.track is not None and self.track.id == lock.track_id else self.prior
        if self.track is not None and self.track.id == lock.track_id:
            self.track = None
        # Only a lock lost with the target out of sight leaves something to follow. After a task's normal end
        # (or the operator's, a failsafe's) the next request is a new target pad: a prior would refuse it
        # (review of 2026-12-18).
        self.prior, self.carried = None, (last if reason in LOST_RELEASES else None)
        self._sends.clear()
        self.note("guidance-released", {"lock": lock.lock_id, "reason": reason})

    def _on_error(self, m: Mapping[str, Any], now_ns: int) -> list[Message]:
        code = known(m.get("code"), ERROR_CODES)
        self.count(f"error:{code}")
        self.note("guidance-node-error", {"code": code, "detail": str(m.get("detail"))[:200]})
        if not self.welcomed:
            self.refused = code  # the node closes next
        elif code == "not-locked" and self.lock is not None and m.get("seq") == self.seq:
            self._end_lock("not-locked")  # the node does not hold our lock: stop measuring it
        return []

    # ---- from the camera -------------------------------------------------------------------------

    def on_frame(self, obs: Observation, now_ns: int, clock: Callable[[], int] | None = None) -> list[Message]:
        """One processed frame: a measurement under a lock, a candidate when one is asked for, or nothing.

        `clock` (the link's monotonic clock): when the frame's comparison ran in here (`_looked`), after `now_ns` was
        read, the time is read again before what is sent is judged, so a frame's age is never judged on a time older
        than the work done for it."""
        if self.fit is None:
            return []
        if obs.capture_mono_ns <= self._last_frame_ns:
            # A frame captured no later than the last one taken (a backlog flushed in the wrong order, a stream timed
            # from its arrival): it would put the track back at an older place, and never reaches it.
            self.count("dropped:out-of-order-frame")
            self.unmeasured_frame()  # the camera's motion was measured into this frame and is not applied
            return []
        self._last_frame_ns = obs.capture_mono_ns
        self._ground, self._ground_why = obs.ground, obs.ground_why
        self._targets, self._appearance = obs.targets, obs.appearance
        self.fit.frame(obs, now_ns)
        self._coast(obs)
        self.taken = None
        self.looked = False
        target = self._follow(obs, now_ns)
        if self.looked and clock is not None:
            now_ns = max(now_ns, clock())
        if self.lock is not None:
            mine = target if self.track is not None and self.track.id == self.lock.track_id else None
            out = self._measurement(self.lock, obs, mine, now_ns)
            return out + (self._candidate(obs, target, now_ns) if target is not None and mine is None else [])
        if target is not None and (self.propose or (self.acquire is not None and now_ns < self.acquire.deadline_ns)):
            return self._candidate(obs, target, now_ns)
        return []

    def _retire(self, track: Track | None) -> None:
        """A track stops being followed; one that was ever locked becomes the prior a relock must follow."""
        if track is not None and track.id in self.locked_tracks:
            self.prior = track

    def _over(self, track: Track, obs: Observation) -> bool:
        if self.lock is not None and track.id == self.lock.track_id:
            # Coasts as long as the node keeps the lock: a target back within lost-after is the same object.
            return track.unseen_s(obs.capture_mono_ns) > self.lost_after_s
        return track.missed > self.max_missed

    def _coast(self, obs: Observation) -> None:
        """Carry every track this session holds (the followed one, a lost lock's prior) through the camera's own
        motion since the last frame, measured from the picture, whether or not it was detected in this one."""
        self._ego_frame = obs.ego is not None
        if obs.ego is None or obs.frame_width_px <= 0:
            self.unmeasured_frame()
            return
        for track in self._held():
            track.coast(obs.capture_mono_ns, obs.ego.h, obs.frame_width_px)
        self.count("ego-measured" if obs.ego.h is not None else "ego-failed")

    def _held(self) -> list[Track]:
        """Every track this session holds, once each: the followed one, a lost lock's, one waiting for an acquire."""
        out: list[Track] = []
        for track in (self.track, self.prior, self.carried, self.acquire.prior if self.acquire else None):
            if track is not None and not any(track is other for other in out):
                out.append(track)
        return out

    def unmeasured_frame(self) -> None:
        """A frame went by that the held tracks were not carried through: nobody measured the camera's motion (the
        measure is off, OpenCV is missing, the frame has no pixels), or the frame was dropped after the measure was
        taken from it (out of order here, a failed stage in the link). Their places are then held, not carried, and
        the ground check says `unavailable:camera-motion-unmeasured` until the next real detection (track.py)."""
        for track in self._held():
            track.hold()

    def exclude_box(self, frame_width_px: int) -> tuple[float, float, float, float] | None:
        """Where the target is expected, as a box in the frame's PIXELS (x0, y0, x1, y1): kept out of the camera-motion
        measurement, and the place the boxes of a frame are ordered by. The followed track, else the lost lock's."""
        track = self.track or self._prior()
        if track is None or track.size[0] <= 0:
            return None
        px = _pixels_per_frame_width(frame_width_px)
        u, v = track.position
        w, h = track.size
        return (u - w / 2) * px, (v - h / 2) * px, (u + w / 2) * px, (v + h / 2) * px

    def _shift(self, track: Track) -> Callable[[int], tuple[float, float] | None] | None:
        """For a capture time: the image displacement the camera's own turn caused since `track`'s last detection,
        from the camera's attitude at the two instants. None when there is no attitude source, or no sample
        brackets either instant (an attitude is interpolated, never extrapolated: the gate then only grows with
        the time unseen)."""
        source = self.attitude_at
        if source is None or self._ego_frame:  # the picture's own measurement is the primary one
            return None

        def shift(capture_ns: int) -> tuple[float, float] | None:
            before, after = source(track.last_ns), source(capture_ns)
            if before is None or after is None:
                return None
            try:
                return rotation_shift(track.u, track.v, before, after, self.fov_rad)
            except ValueError:
                return None
        return shift

    @staticmethod
    def _smoothed(track: Track, target: Target) -> Target:
        """The target with the track's filtered centre in place of the raw box centre: the angle is moved by the
        difference (in frame widths) through the camera model's local scale. The filter's covariance has no
        field in the stream (contract 1.1); the node is told the filtered position and the box's own size."""
        u, v = track.position
        if not (target.kx or target.ky):
            return target
        return replace(target, angle_x_rad=round(target.angle_x_rad + (u - target.u) * target.kx, 6),
                       angle_y_rad=round(target.angle_y_rad + (v - target.v) * target.ky, 6))

    def _choose(self, track: Track, targets: Sequence[Target], max_gate: float | None,
                shift: Callable[[int], tuple[float, float] | None] | None, reacquire: bool) -> int | None:
        """The detection that is `track`'s among those inside its gate, or None.

        Of several inside the gate the one that looks most like the target wins when appearance was compared
        (a different red object nearby must not take the lock), else the nearest in the Mahalanobis distance.
        A re-acquisition (`reacquire`: after a lost picture, or a relock) takes only a box of consistent size
        that looks enough like the target when it was compared."""
        inside: list[tuple[int, float, Target]] = []
        for i, t in enumerate(targets):
            d2 = track.distance2(t, max_gate, None if shift is None else shift(t.capture_mono_ns))
            if d2 is None:
                continue
            if reacquire:
                looked = self._looked(t)  # identity must be proved: the comparison is needed
                if not self._same_object(track, looked) or not self._on_the_ground(track, looked, shift):
                    continue
                inside.append((i, d2, looked))
                continue
            inside.append((i, d2, t))
        if not inside:
            return None
        if len(inside) > 1:
            inside = [(i, d2, self._looked(t)) for i, d2, t in inside]  # several to choose from: compared
        if len(inside) > 1 and any(t.similarity is not None for _, _, t in inside):
            self.count("identity-by-appearance")
            # Look and place together: the similarity less DISTANCE_WEIGHT of the way to the gate's edge (d2 over the
            # chi-square threshold). Two same-coloured target pads differ in similarity by 0.2 to 0.3 by chance
            # (measured: tests/test_appearance.py's strangers 0.26 against 1.0 for the target), so a rival that
            # merely looks a little better must not outrank the one the filter expects; one that looks more than
            # DISTANCE_WEIGHT better than a candidate on the gate's edge still does.
            gate2 = track.motion.threshold
            return max(inside, key=lambda c: (-2.0 if c[2].similarity is None else c[2].similarity)
                       - DISTANCE_WEIGHT * min(1.0, c[1] / gate2))[0]
        return min(inside, key=lambda c: c[1])[0]

    def _on_the_ground(self, track: Track, t: Target,
                       shift: Callable[[int], tuple[float, float] | None] | None) -> bool:
        """The ground-distance evidence (groundgate.py), one more term beside the pixel gate and the appearance: the box
        is where the target pad should be in metres. Asked of a re-acquisition and a relock only: a track held frame to
        frame has a tight pixel gate and its own target pad in view, the lookalike behind it is a problem of a lock
        that was lost. Off (`ground_cfg` None) it is always True. Without what it needs
        (a fresh height, a depression, a ray below the horizon, the camera's local scale, and a place carried through
        a camera motion that was measured on every frame since the last detection) the pixel gate alone decides
        and the reason is counted: the check never accepts or refuses on missing data."""
        cfg = self.ground_cfg
        if cfg is None:
            return True
        view = self._ground
        why = self._ground_why or "no-view"
        if view is not None and (t.kx == 0.0 or t.ky == 0.0):
            view, why = None, "no-scale"
        if view is None:
            self._ground_fallback(why)
            return True
        # The ceiling is the one the configuration states, if any (`spacing_m`; none is assumed). The seam for its
        # proper source: the mission's value, sent by the node with the acquire (backlog C11), goes in here.
        verdict = evaluate(track, t, None if shift is None else shift(t.capture_mono_ns), view, cfg,
                           ceiling_m=cfg.ceiling_m)
        if verdict.why.startswith("unavailable"):
            self._ground_fallback(verdict.why.split(":", 1)[1])
            return True
        if not verdict.ok:
            self._ground_count(f"ground-refused:{verdict.why}")
            # One log line per refusal (the link rate-limits notes): what the owner reads from a flight's log.
            self.note("guidance-ground-refused", {
                "track": track.id, "why": verdict.why,
                "metres": None if verdict.metres is None else round(verdict.metres, 1),
                "chi2": None if verdict.chi2 is None else round(verdict.chi2, 1),
                "height_m": round(view.height_m, 1), "depression_deg": round(view.depression_deg, 1)})
            return False
        self._ground_count("ground-accepted")
        return True

    def _ground_fallback(self, why: str) -> None:
        """The check had nothing to go on: the pixel gate alone decided. Counted every time; logged when the reason
        changes, so a flight's log says why and since when."""
        self._ground_count(f"ground-gate-unavailable:{why}")
        if why != self._ground_last_fallback:
            self._ground_last_fallback = why
            self.note("guidance-ground-fallback", {"why": why})

    def _ground_count(self, key: str) -> None:
        self.ground_counts[key] = self.ground_counts.get(key, 0) + 1
        self.count(key)

    def _looked(self, t: Target) -> Target:
        """`t` with its similarity to the template (Observation.appearance), worked out now if it was not yet. Asked
        only where the similarity decides: a re-acquisition or relock, and a choice between several boxes inside the
        gate. The comparison's inputs (template, expected place and size) were taken before the frame went in, so the
        result is the one an up-front comparison would have given."""
        if self._appearance is None:
            return t
        self.looked = True
        for mine, looked in zip(self._targets, self._appearance(), strict=True):
            if mine is t:
                return looked
        return t

    def _same_object(self, track: Track, t: Target) -> bool:
        old = track.size[0]
        if old > 0 and t.width > 0 and max(old / t.width, t.width / old) > self.size_ratio_max:
            self.count("identity-refused:size")
            return False
        if t.uncompared:
            self.count("identity-refused:uncompared")  # not proven: it may be one on a later frame
            return False
        if t.similarity is not None and t.similarity < self.reacquire_min_similarity:
            self.count("identity-refused:appearance")
            return False
        return True

    def tracking(self) -> bool:
        """Is any track held (followed, a lost lock's, or waiting for an acquire) for the camera's motion to carry."""
        return bool(self._held())

    def reference_subject(self) -> str | None:
        """The subject (colour) of the followed track, else the lost lock's: the one the template belongs to."""
        track = self.track or self._prior()
        return None if track is None else track.subject

    def reference_size_px(self, frame_width_px: int) -> tuple[float, float] | None:
        """The followed track's (or the lost lock's) box in pixels, the scale a border-cut box is compared at."""
        track = self.track or self._prior()
        if track is None or track.size[0] <= 0 or track.size[1] <= 0:
            return None
        px = _pixels_per_frame_width(frame_width_px)
        return track.size[0] * px, track.size[1] * px

    def reference_ids(self) -> list[str]:
        """The track ids whose template the next frame's boxes are compared with, best first."""
        out = []
        for track in (self.track, self._prior()):
            if track is not None:
                out += [track.id] + ([track.parent] if track.parent else [])
        return out

    def expected_px(self, frame_width_px: int, bridge_s: float,
                    capture_ns: int) -> tuple[str, float, float, float, float] | None:
        """For the locked track that has been unseen for no more than `bridge_s`: (subject, centre x, centre y,
        width, height) in the frame's pixels where the target is expected: the place the template is looked for
        in a frame the detector gave nothing in."""
        track = self.track
        if (self.lock is None or track is None or track.id != self.lock.track_id or track.size[0] <= 0
                or not 0.0 < track.unseen_s(capture_ns) <= bridge_s):
            return None
        px = _pixels_per_frame_width(frame_width_px)
        u, v = track.position
        return track.subject, u * px, v * px, track.size[0] * px, track.size[1] * px

    def _prior(self) -> Track | None:
        """The track a new one must follow: the lost lock's, for the lock in force or the acquire in progress, and
        for nothing else. Past `relock_window_s` unseen it has expired: a bounded memory, not a standing claim."""
        if self.lock is not None:
            prior = self.prior
        elif self.acquire is not None:
            prior = self.acquire.prior
        else:
            prior = self.carried if self.propose else None
        return prior

    def _follow(self, obs: Observation, now_ns: int) -> Target | None:
        if self.track is not None:
            shift = self._shift(self.track)
            # A template find counts only within `bridge_s` of the last real detection, however the finder was
            # configured: past it the lock coasts and `lost_after_s` runs, so a template that matches anything
            # cannot hold a lock for ever.
            late = self.track.unseen_s(obs.capture_mono_ns) > self.bridge_s
            targets = tuple(t for t in obs.targets if not (t.visual and late))
            # A target back after more than the velocity horizon without a detection is a re-acquisition.
            index = self._choose(self.track, targets, None, shift,
                                 self.track.unseen_s(obs.capture_mono_ns) > self.motion.velocity_horizon_s)
            if index is not None:
                target = targets[index]
                if self.track.missed:
                    self.count("track-reattached")
                    self.note("guidance-track-reattached", {"track": self.track.id, "missed": self.track.missed,
                                                            "unseen_s": round(self.track.unseen_s(
                                                                target.capture_mono_ns), 3)})
                self.track.take(target, None if shift is None else shift(target.capture_mono_ns))
                self.taken = target
                return self._smoothed(self.track, target)
            self.track.miss()
            if not self._over(self.track, obs):
                return None
            self.count("track-lost")
            self._retire(self.track)
            self.track = None
        prior = self._prior()
        if prior is not None and prior.unseen_s(obs.capture_mono_ns) > self.relock_window_s:
            self.prior = self.carried = prior = None
            if self.acquire is not None:
                self.acquire.prior = None
            self.count("relock-prior-expired")
        wanted: tuple[str, ...] = ()
        if self.lock is not None:
            wanted = (self.lock.subject,)
        elif self.acquire is not None and now_ns < self.acquire.deadline_ns:
            wanted = self.acquire.labels
        elif self.propose:
            wanted = self.hello.labels
        for subject in wanted:
            seen = [t for t in obs.targets if t.subject == subject and not t.visual]
            if not seen:
                continue
            if prior is not None and prior.subject == subject:
                # A relock: the detection nearest the previous lock's prediction, inside the relock gate.
                index = self._choose(prior, seen, self.relock_gate, self._shift(prior), True)
                if index is None:
                    self.count("relock-refused:outside-gate")
                    continue
                target = seen[index]
                self.count("relock-followed")
            else:
                if len(seen) > 1:
                    self.count("ambiguous-target")  # two of one colour: the more confident one is proposed
                target = max(seen, key=lambda t: t.confidence_pct)
            self.track = Track(f"trk-{next(self._track_ids)}", target, self.motion, self.confirm)
            if prior is not None and prior.subject == subject:
                self.track.parent = prior.id  # its template is the reference for what this track must look like
            self.taken = target
            return target
        return None

    def _unsendable(self, capture_ns: int, target: Target | None, now_ns: int) -> str | None:
        assert self.fit is not None
        age_ms = (now_ns - capture_ns) / MS
        if age_ms + SEND_MARGIN_MS > self.fit.limits.max_frame_age_ms:
            return "stale"
        if age_ms < -MAX_FUTURE_MS:
            return "future"
        if target is not None and (abs(target.angle_x_rad) > self.fov_rad[0] / 2 + ANGLE_MARGIN_RAD
                                   or abs(target.angle_y_rad) > self.fov_rad[1] / 2 + ANGLE_MARGIN_RAD):
            return "out-of-view"  # our calibration sees further than the field of view the node declares
        return None

    def _near_age_limit(self, capture_ns: int, now_ns: int) -> None:
        """A frame sent (not dropped) with less than `age_warn_ms` of the node's max_frame_age left: a warning that the
        work between capture and send is close to costing frames (`dropped:stale`), before it does."""
        assert self.fit is not None
        if self.age_warn_ms > 0 and ((now_ns - capture_ns) / MS + SEND_MARGIN_MS
                                     > self.fit.limits.max_frame_age_ms - self.age_warn_ms):
            self.count("sent-near-age-limit")

    def _measurement(self, lock: Lock, obs: Observation, target: Target | None, now_ns: int) -> list[Message]:
        assert self.fit is not None
        capture = target.capture_mono_ns if target is not None else obs.capture_mono_ns
        why = self._unsendable(capture, target, now_ns)
        if why is None and capture <= self._last_capture_ns:
            why = "out-of-order"
        while self._sends and self._sends[0] <= now_ns - int(RATE_WINDOW_S * NS):
            self._sends.popleft()
        if why is None and len(self._sends) >= int(self.fit.limits.max_rate_hz * RATE_WINDOW_S):
            why = "rate-limited"
        if why is not None:
            self.count(f"dropped:{why}")
            return []
        self._sends.append(now_ns)
        self._near_age_limit(capture, now_ns)
        self._last_capture_ns = capture
        self.seq += 1
        m: Message = {"type": "measurement", "lock_id": lock.lock_id, "seq": self.seq,
                      "captured_at": obs.captured_at(capture), "visible": target is not None}
        if target is not None:
            m.update(track_id=lock.track_id, **target.fields())
        if obs.camera_pitch_deg is not None:
            m["camera_pitch_deg"] = round(obs.camera_pitch_deg, 2)
        if obs.camera_attitude is not None and capture == obs.capture_mono_ns:
            m["camera_attitude"] = obs.camera_attitude.as_dict()
        if obs.effective_sigma_us > self.fit.limits.max_capture_sigma_us:
            self.count("sent-over-sigma")
        return self._out(now_ns, m)

    def _candidate(self, obs: Observation, target: Target, now_ns: int) -> list[Message]:
        assert self.track is not None
        if not self.track.confirmed:
            self.count("candidate-unconfirmed")  # seen too few times yet: a lone false detection is not proposed
            return []
        last = self._candidate_at
        if last is not None and last[0] == self.track.id and now_ns - last[1] < int(CANDIDATE_INTERVAL_S * NS):
            return []
        why = self._unsendable(target.capture_mono_ns, target, now_ns)
        if why is not None:
            # A lock on a target we cannot then measure in time would only freeze the drone.
            self.count(f"candidate-withheld:{why}")
            return []
        self._candidate_at = (self.track.id, now_ns)
        self._near_age_limit(target.capture_mono_ns, now_ns)
        if self.acquire is not None:
            self.acquire.answered = True
        return self._out(now_ns, {"type": "candidate", "track_id": self.track.id, "label": target.subject,
                                  "captured_at": obs.captured_at(target.capture_mono_ns), **target.fields()})

    # ---- time, and the app's own end ---------------------------------------------------------------

    def tick(self, now_ns: int) -> list[Message]:
        if now_ns - self.last_rx_ns > int(NODE_SILENT_S * NS):
            raise SessionEnd("node-silent", f"nothing from the node for {NODE_SILENT_S:g} s")
        if self.fit is None:
            return []
        self.fit.tick(now_ns)
        if self.acquire is not None and now_ns >= self.acquire.deadline_ns + int(GRANT_GRACE_S * NS):
            self.count("acquire-expired:" + ("not-granted" if self.acquire.answered else "no-candidate"))
            self.note("guidance-acquire-expired", {"labels": list(self.acquire.labels),
                                                   "proposed": self.acquire.answered})
            self.acquire = self.track = None
        # Without a lock a ping is due whatever else was sent (contract K1: a candidate does not stand in for
        # one). Under a lock only when the measurements stop (a stalled camera): the connection stays, and the
        # node still sees that nothing is measured.
        if now_ns - (self.last_ping_ns if self.lock is None else self.last_tx_ns) >= int(PING_INTERVAL_S * NS):
            self.last_ping_ns = now_ns
            self.ping_id = (self.ping_id + 1) & 0xFFFFFFFF
            return self._out(now_ns, {"type": "ping", "id": self.ping_id})
        return []

    def release(self, reason: str, now_ns: int) -> list[Message]:
        """Give the lock up."""
        if self.lock is None:
            return []
        lock_id = self.lock.lock_id
        self._end_lock("app-released")
        self.count("released-by-app")
        return self._out(now_ns, {"type": "release", "lock_id": lock_id, "reason": reason})

    def status(self) -> dict[str, Any]:
        lock, n = self.lock, self.node
        return {
            "session": self.session_id, "client_id": self.client_id, "node_version": self.node_version,
            "state": ("hello" if self.fit is None else "locked" if lock is not None
                      else "acquiring" if self.acquire is not None else "idle"),
            "lock": None if lock is None else {"id": lock.lock_id, "track": lock.track_id, "subject": lock.subject,
                                               "missed": self.track.missed if self.track is not None
                                               and self.track.id == lock.track_id else None},
            "lost_after_s": self.lost_after_s, "relock_pending": self._prior() is not None,
            "last_release": self.last_release, "seq": self.seq,
            "node": {"state": n.state, "gate": n.gate, "reason": n.reason, "rate_hz": n.rate_hz,
                     "accepted": n.accepted, "dropped": dict(n.dropped)},
            "camera_fit": None if self.fit is None else self.fit.as_dict(),
            "ground_gate": None if self.ground_cfg is None else dict(self.ground_counts),
        }
