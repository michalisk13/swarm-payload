"""Ground-distance check for a re-acquisition and an association (guidance.ground_gate; README "Ground-distance gate").

The pixel gate of the track cannot tell a red object some way BEHIND the target pad along the line of sight from the
target pad itself: at the 2026-12-18 flights (18 to 68 m away) an object injected 25 m behind was only 87 to 234 px
from it, inside a relock gate of about 190 px in 37 % of detections. On the ground it is metres away. This module
places two pixels of one frame on the ground and compares them.

No distance between target pads is assumed (owner, 2026-12-20): the test is the chi-square gate on the difference's
covariance. A ceiling in metres is applied only when the caller passes one (`check(..., ceiling_m=)`): today that is
the operator's stated `guidance.ground_gate.spacing_m`, later the mission's own value sent by the node with the
acquire (proposed field `min_same_colour_separation_m`; not built, backlog C11).

What it does and does not need:

- Heading-less. Both points are placed in the SAME frame (forward = the camera's line of sight on the ground, right =
  to its right), relative to the point below the camera, so the drone's heading, position and the target pad's
  absolute place are not needed; what is compared is a difference.
- Needs a height above ground (here: the node's height above HOME, an approximation on sloping ground), the camera's
  depression below the horizon (the gimbal's earth-frame pitch in follow mode, else the mount with a large sigma)
  and the roll. Without a usable one the answer is "unavailable" and the pixel gate alone decides (fail closed in
  the sense that nothing is accepted on the strength of this check, and nothing refused either).
- Needs a prior it can trust: the place the track was CARRIED to through the camera's measured motion
  (egomotion.py). When any frame since the last real detection had no measured motion, the place was only held and
  the answer is "unavailable:camera-motion-unmeasured" (`evaluate`). `guidance.ground_gate.enabled` without
  `guidance.ego_motion` is therefore refused when the configuration is read.
- A bias common to both points (a wrong height or pitch scales the whole picture's ground distances alike) mostly
  cancels in the difference; what is left is propagated through a numerical Jacobian of the difference.

What it cannot catch without the heading: nothing about WHICH of several equally distant objects it is; an object at
the target pad's ground place (or within the gate's metres of it) passes, and so does a same-colour pad that is
nearer than the gate allows; it cannot tell a displaced pad (someone moved the sheet) from a stranger. Full
north/east ground positions with heading (pose stream, gimbal 0x25 stream) and several target pads of one colour kept
by track id are seams, not built (backlog C10).
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .config import GroundGateConfig

NS = 1_000_000_000
MAX_RATE_MPS = 15.0  # a climb or dive faster than this is not believed from two readings
MAX_AGE_EXTRAP_S = 3.0  # the rate carries a reading this far, no further


@dataclass(frozen=True, slots=True)
class GroundView:
    """What a frame's ground check needs; built by the guidance link, one per frame."""

    height_m: float
    depression_deg: float  # the camera's optical axis below the horizon, positive down
    roll_deg: float
    sigma_height_m: float  # already includes the reading's age
    sigma_pitch_deg: float
    sigma_roll_deg: float
    min_depression_deg: float


@dataclass(frozen=True, slots=True)
class Verdict:
    ok: bool
    why: str  # "", "far", "ceiling", or "unavailable:<reason>"
    chi2: float | None = None
    metres: float | None = None


def _ground(view_h: float, depression: float, roll: float, ax: float, ay: float,
            min_dep: float) -> tuple[float, float] | None:
    """(forward, right) metres on the ground from the point below the camera of the ray at the angles (ax, ay)
    from the optical axis, None when the ray is not at least `min_dep` degrees below the horizon."""
    x, y = math.tan(ax), math.tan(ay)
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    x, y = x * cr - y * sr, x * sr + y * cr  # the camera turned about its axis by the roll
    cd, sd = math.cos(math.radians(depression)), math.sin(math.radians(depression))
    forward, down = cd - y * sd, sd + y * cd  # the axis points `depression` below the horizon, y is image-down
    if down <= math.sin(math.radians(min_dep)) * math.sqrt(1 + x * x + y * y):
        return None
    t = view_h / down
    return t * forward, t * x


def delta(view: GroundView, a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float] | None:
    """Ground offset (forward, right) metres of the ray at angles `a` from the one at `b`."""
    pa = _ground(view.height_m, view.depression_deg, view.roll_deg, *a, view.min_depression_deg)
    pb = _ground(view.height_m, view.depression_deg, view.roll_deg, *b, view.min_depression_deg)
    if pa is None or pb is None:
        return None
    return pa[0] - pb[0], pa[1] - pb[1]


def check(view: GroundView, cfg: GroundGateConfig, box: tuple[float, float], predicted: tuple[float, float],
          var_angle: tuple[float, float], ceiling_m: float | None = None) -> Verdict:
    """Is the box (angles from the optical axis, radians) where the target pad should be on the ground?

    `ceiling_m`: a box further than this many metres from the predicted place is refused whatever the covariance says
    ("ceiling"). None (the default): no such limit, the chi-square test alone decides ("far"). The value is the
    caller's to source (a stated site spacing today, the mission's through the node's acquire later); this function
    assumes none.

    `var_angle` is the variance of (box - predicted) in radians^2 per image axis: the track's innovation variance
    (its prediction and the detector's noise together) turned into angle through the local scale. Covariance of the
    difference: the pixel part through a Jacobian of the ground map at the box, plus the common bias (height, pitch,
    roll), each through its own Jacobian of the difference."""
    d0 = delta(view, box, predicted)
    if d0 is None:
        return Verdict(True, "unavailable:ray-near-horizon")
    eps = 1e-4
    j_pix = [[0.0, 0.0], [0.0, 0.0]]
    for k in range(2):
        hi = (box[0] + (eps if k == 0 else 0.0), box[1] + (eps if k == 1 else 0.0))
        lo = (box[0] - (eps if k == 0 else 0.0), box[1] - (eps if k == 1 else 0.0))
        dh, dl = delta(view, hi, predicted), delta(view, lo, predicted)
        if dh is None or dl is None:
            return Verdict(True, "unavailable:ray-near-horizon")
        for r in range(2):
            j_pix[r][k] = (dh[r] - dl[r]) / (2 * eps)
    cov = [[sum(j_pix[r][k] * j_pix[c][k] * var_angle[k] for k in range(2)) for c in range(2)] for r in range(2)]
    for name, sigma, step in (("h", view.sigma_height_m, 0.05), ("dep", math.radians(view.sigma_pitch_deg), 1e-3),
                              ("roll", math.radians(view.sigma_roll_deg), 1e-3)):
        if sigma <= 0:
            continue
        v2 = replace_view(view, name, step)
        v1 = replace_view(view, name, -step)
        dp, dm = delta(v2, box, predicted), delta(v1, box, predicted)
        if dp is None or dm is None:
            return Verdict(True, "unavailable:ray-near-horizon")
        g = [(dp[0] - dm[0]) / (2 * step), (dp[1] - dm[1]) / (2 * step)]
        for r in range(2):
            for c in range(2):
                cov[r][c] += g[r] * g[c] * sigma * sigma
    metres = math.hypot(*d0)
    det = cov[0][0] * cov[1][1] - cov[0][1] * cov[1][0]
    if det <= 1e-12:
        return Verdict(True, "unavailable:degenerate-covariance")
    inv = [[cov[1][1] / det, -cov[0][1] / det], [-cov[1][0] / det, cov[0][0] / det]]
    chi2 = d0[0] * (inv[0][0] * d0[0] + inv[0][1] * d0[1]) + d0[1] * (inv[1][0] * d0[0] + inv[1][1] * d0[1])
    if ceiling_m is not None and metres > ceiling_m:
        return Verdict(False, "ceiling", chi2, metres)
    if chi2 > cfg.chi2:
        return Verdict(False, "far", chi2, metres)
    return Verdict(True, "", chi2, metres)


def evaluate(track: Any, t: Any, shift: tuple[float, float] | None, view: GroundView, cfg: GroundGateConfig,
             ceiling_m: float | None = None) -> Verdict:
    """`check` for a detection `t` (a guidance.Target) against `track` (track.Track): the track's prediction at the
    capture time, in angles through the target's local scale (`kx`, `ky`: radians per frame width). `ceiling_m` is
    passed on to `check` (None: no ceiling).

    The variance is the detector's noise plus `track.carry_var`, the camera-motion measure's own error since the last
    real detection, and NOT the filter's velocity and drift terms: a target pad does not move on the ground, so how
    far the pixel gate has opened with the time unseen says nothing about where on the ground it can be. (A subject
    that moves would need those terms; this check is for target pads.)

    The carried place is a prior only while the camera's motion was MEASURED on every frame since the last real
    detection (`track.carry_measured`). After one frame without a measure the place was held, not moved, and nothing
    states how far the picture went meanwhile: the check is then unavailable and the pixel gate decides. Refusing
    instead would repeat on every frame (a refused box never corrects the place) for as long as the track lives,
    which is longer than the node keeps asking: the true target pad would be withheld for the whole visit."""
    if not track.carry_measured:
        return Verdict(True, "unavailable:camera-motion-unmeasured")
    pu, pv, _, _ = track.predicted(t.capture_mono_ns, shift)
    predicted = (t.angle_x_rad + (pu - t.u) * t.kx, t.angle_y_rad + (pv - t.v) * t.ky)
    r = track.motion.meas_sigma * (1.6 if t.edge else 1.0)
    var = track.carry_var + r * r
    return check(view, cfg, (t.angle_x_rad, t.angle_y_rad), predicted, ((t.kx ** 2) * var, (t.ky ** 2) * var),
                 ceiling_m)


def replace_view(view: GroundView, name: str, step: float) -> GroundView:
    if name == "h":
        return GroundView(view.height_m + step, view.depression_deg, view.roll_deg, view.sigma_height_m,
                          view.sigma_pitch_deg, view.sigma_roll_deg, view.min_depression_deg)
    if name == "dep":
        return GroundView(view.height_m, view.depression_deg + math.degrees(step), view.roll_deg, view.sigma_height_m,
                          view.sigma_pitch_deg, view.sigma_roll_deg, view.min_depression_deg)
    return GroundView(view.height_m, view.depression_deg, view.roll_deg + math.degrees(step), view.sigma_height_m,
                      view.sigma_pitch_deg, view.sigma_roll_deg, view.min_depression_deg)


def make_view(cfg: GroundGateConfig, height_m: float | None, height_age_s: float, pitch_deg: float | None,
              body_fixed: bool, roll_deg: float = 0.0, pitch_age_s: float = 0.0,
              tolerance_deg: float = 0.0) -> tuple[GroundView | None, str]:
    """(the view, "") or (None, why it is unavailable). `pitch_deg` negative is down (the config's convention);
    `pitch_age_s` is how old the read-back it comes from is at the capture, `tolerance_deg` how far the gimbal may sit
    from it while it counts as confirmed (gimbal.tolerance_deg): both widen the pitch's and the roll's sigma. A pitch
    that is changing is never seen here: frames captured while the gimbal is not confirmed are dropped upstream."""
    if height_m is None or not math.isfinite(height_m):
        return None, "no-height"
    if height_age_s > cfg.height_max_age_s:
        return None, "height-stale"
    if height_m < 2.0:
        return None, "on-the-ground"  # at the ground a ray's range is not worth a gate
    if pitch_deg is None or not math.isfinite(pitch_deg):
        return None, "no-pitch"
    sigma_h = math.hypot(cfg.sigma_height_m, cfg.climb_mps * max(0.0, height_age_s))
    if pitch_age_s > cfg.pitch_max_age_s:
        return None, "pitch-stale"
    if not math.isfinite(roll_deg):
        roll_deg = 0.0
    wide = math.hypot(tolerance_deg, cfg.pitch_drift_dps * max(0.0, pitch_age_s))
    sigma_p = math.hypot(cfg.sigma_pitch_body_deg if body_fixed else cfg.sigma_pitch_deg, wide)
    sigma_r = math.hypot(cfg.sigma_roll_deg, wide)
    return GroundView(height_m, -pitch_deg, roll_deg, sigma_h, sigma_p, sigma_r, cfg.min_depression_deg), ""


class HeightSource:
    """The node's height above home, polled: `step()` is one bounded unit of work for the app's worker loop (one pose
    lookup every `height_poll_s`). The node answers a pose only for a past instant (API v2 4.3: interpolated, never
    extrapolated), so the reading is `lag_s` old when it arrives; `age_s` says how old at any later instant."""

    def __init__(self, cfg: GroundGateConfig, pose_at: Callable[[int], dict[str, Any]], now_ns: Callable[[], int],
                 lag_s: float, on_error: Callable[[str], None] = lambda why: None) -> None:
        self.cfg, self.pose_at, self.now_ns, self.lag_ns = cfg, pose_at, now_ns, int(lag_s * NS)
        self.on_error = on_error
        self._due_ns = 0
        self._lock = threading.Lock()
        self._reading: tuple[float, int] | None = None  # (height, the instant it is the height at)
        self._rate_mps = 0.0  # from the last two readings, 0 until there are two

    def step(self) -> bool:
        now = self.now_ns()
        if now < self._due_ns:
            return False
        self._due_ns = now + int(self.cfg.height_poll_s * NS)
        at = now - self.lag_ns
        try:
            pose = self.pose_at(at)
        except Exception as error:  # the node's errors are many; this worker must not die on one
            self.on_error(type(error).__name__)
            return True
        height = (pose.get("position") or {}).get("alt_rel_home_m") if isinstance(pose, dict) else None
        if isinstance(height, bool) or not isinstance(height, int | float) or not math.isfinite(height):
            self.on_error("no-height-in-pose")
            return True
        with self._lock:
            previous = self._reading
            self._reading = (float(height), at)
            dt = 0.0 if previous is None else (at - previous[1]) / NS
            # The rate of the last two readings, so a dive or a climb of several m/s does not leave the height of
            # half a second ago in force; unusable (too close, or too far apart) it is 0 and only the age widens sigma.
            usable = previous is not None and 0.2 <= dt <= 5.0
            rate = (float(height) - previous[0]) / dt if usable and previous is not None else 0.0
            self._rate_mps = max(-MAX_RATE_MPS, min(MAX_RATE_MPS, rate))
        return True

    def height_at(self, capture_ns: int) -> tuple[float | None, float]:
        """(height above home carried to `capture_ns` at the readings' rate, seconds between the reading's instant and
        `capture_ns`); (None, 0) without one. The age still widens the view's sigma (make_view)."""
        with self._lock:
            reading, rate = self._reading, self._rate_mps
        if reading is None:
            return None, 0.0
        age = (capture_ns - reading[1]) / NS
        return reading[0] + rate * max(-MAX_AGE_EXTRAP_S, min(MAX_AGE_EXTRAP_S, age)), abs(age)
