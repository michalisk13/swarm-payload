"""One target followed across frames: a constant-velocity Kalman filter in the image plane, with gated
nearest-neighbour association. Pure and clock-free: every time is a capture time passed in.

The model (per image axis, independent; positions in frame widths, `u` right and `v` down):

    state x = [p, p'],   x(t+dt) = F x(t) + w,   F = [[1, dt], [0, 1]]
    w: white acceleration, piecewise constant over dt:  Q = a^2 [[dt^4/4, dt^3/2], [dt^3/2, dt^2]]
    measurement z = p + n,   n ~ N(0, r^2)

A detection is the track's when its squared Mahalanobis distance to the prediction, d^2 = sum over the two axes
of y^2 / S (y the innovation, S = P_pp + r^2 its variance), is within the chi-square gate of 2 degrees of
freedom at probability `gate_probability` (closed form for 2 dof: d^2 <= -2 ln(1 - P)), **and** within
`max_gate` frame widths of the predicted or of the last measured position. Of the detections that pass, the
nearest in d^2 is taken (gated nearest neighbour). The ceiling exists because the filter's own gate grows as
a^2 dt^4 / 4 while it coasts: after 0.5 s it spans the frame, and "anything of that colour anywhere" is not
the same object. The last measured position is also accepted as a centre because a drone that holds stops the
image motion the velocity estimate still extrapolates.

Missed frames do not change the estimate: the filter coasts (the prediction is made from the last update to
the frame's capture time, so its covariance grows with the time without a measurement, blind frames
included). Who decides when a coasting track is over is the caller (guidance.Session): a locked track lives
until the node's lost-after time, an unlocked one for `max_missed` looked-at frames.

Parameters (config `guidance:`) were measured on drone 1's flights of 2026-12-18 (README "Lock continuity"):
over 5332 innovations of 17 tracks of all three colours, turns included, a = 1.0 frame widths/s^2,
r = 0.003 frame widths and an initial velocity sigma of 0.2 frame widths/s put 5 innovations (0.094 %) outside
the 99.9 % gate. The image motion is heavier-tailed than a Gaussian (a drone's turns are manoeuvres): the mean
normalised innovation squared is 0.23 where a consistent filter gives 2, so the filter is conservative (its
gate is wider than the calm-hover noise needs, about 24 px at 25 fps) to keep the turns inside it.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

NS = 1_000_000_000


def chi2_2dof(probability: float) -> float:
    """The chi-square quantile of 2 degrees of freedom: P(d^2 <= x) = 1 - exp(-x / 2)."""
    if not 0.0 < probability < 1.0:
        raise ValueError("a gate probability is within (0, 1)")
    return -2.0 * math.log1p(-probability)


@dataclass(frozen=True, slots=True)
class Motion:
    """The filter's noise model and gate (frame widths, seconds)."""

    accel_sigma: float = 1.0  # a: white acceleration, frame widths/s^2
    meas_sigma: float = 0.003  # r: the box centre's 1-sigma, frame widths (3.8 px at 1280)
    velocity_sigma: float = 0.2  # a new track's velocity 1-sigma, frame widths/s
    gate_probability: float = 0.999  # chi-square, 2 dof
    max_gate: float = 0.15  # frame widths: the Euclidean ceiling on any gate
    # The image velocity is believed for this long and no longer: the estimate is of a drone's calm hover, and a
    # turn that began since is not in it (review of 2026-12-18: 10 s of a stale velocity reached a red object
    # 636 px away). Past it the prediction holds its position and only the uncertainty keeps growing.
    velocity_horizon_s: float = 0.3
    # Image motion nothing in the filter explains (the drone turned while the picture was lost), frame widths per
    # second of the time past the horizon, 1-sigma. 0.05 is about 5 degrees per second of turn at 90 degrees of
    # field of view. Used when no attitude is known for the interval; with one (`shift`), `attitude_sigma`.
    drift_sigma: float = 0.05
    attitude_sigma: float = 0.01  # frame widths: what is left of a rotation compensated from attitude samples
    # A box's centre is less sure when the box is large (a part of a close target, a whole one) and when the picture's
    # border cuts it off. Measured on drone 1's logs of 2026-12-18 (README "Lock continuity"): boxes touching the
    # border have 2 to 2.5 times the mean normalised innovation of those that do not (variance), so 1.6 times the
    # sigma; no dependence on the box's width was found in the 0.02..0.15 frame widths the flights had, so that
    # factor is 0 here (the mechanism stays for closer targets).
    size_sigma: float = 0.0  # added to the sigma per frame width of the box's width
    edge_sigma_factor: float = 1.6
    # Camera motion measured from the picture (egomotion.py): the error of carrying a point through the
    # homography of one frame transition, and what is added for a transition that could not be measured.
    h_sigma_px: float = 1.5
    noh_sigma_px: float = 25.0
    visual_sigma_factor: float = 3.0  # a template find (not a detection) is this many times less sure

    @property
    def threshold(self) -> float:
        return chi2_2dof(self.gate_probability)


Attitude = tuple[float, float, float]  # a camera's (yaw, pitch, roll) in degrees: heading clockwise from north,
# pitch up positive, roll right-wing-down positive. Sampled at an instant, never extrapolated.


def _axes(att: Attitude) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """The camera's right, down and forward axes in a north-east-down world."""
    yaw, pitch, roll = (math.radians(a) for a in att)
    f = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), -math.sin(pitch))
    r0 = (-math.sin(yaw), math.cos(yaw), 0.0)
    d0 = (f[1] * r0[2] - f[2] * r0[1], f[2] * r0[0] - f[0] * r0[2], f[0] * r0[1] - f[1] * r0[0])  # f x r0
    c, s = math.cos(roll), math.sin(roll)
    right = tuple(c * a + s * b for a, b in zip(r0, d0, strict=True))
    down = tuple(c * b - s * a for a, b in zip(r0, d0, strict=True))
    return right, down, f  # type: ignore[return-value]


def rotation_shift(u: float, v: float, before: Attitude, after: Attitude,
                   fov_rad: tuple[float, float]) -> tuple[float, float]:
    """Where a fixed far-away object seen at (u, v) (frame widths, pinhole model) is after the camera turned
    from `before` to `after`, as the displacement (du, dv). Rotation only: a camera that also moves sees a
    different shift for near objects, which the gate's uncertainty has to cover."""
    f = 0.5 / math.tan(fov_rad[0] / 2)  # focal length in frame widths
    cv = f * math.tan(fov_rad[1] / 2)  # the picture's vertical centre in frame widths
    x, y = (u - 0.5) / f, (v - cv) / f
    r0, d0, f0 = _axes(before)
    r1, d1, f1 = _axes(after)
    w = tuple(x * a + y * b + c for a, b, c in zip(r0, d0, f0, strict=True))
    cx, cy, cz = (sum(p * q for p, q in zip(w, axis, strict=True)) for axis in (r1, d1, f1))
    if cz <= 1e-6:  # the object is now behind the camera plane: no position to give
        raise ValueError("the rotation takes the object out of the picture")
    return 0.5 + f * cx / cz - u, cv + f * cy / cz - v


class Point(Protocol):
    """What the track needs of a detection (guidance.Target)."""

    @property
    def subject(self) -> str: ...

    @property
    def u(self) -> float: ...

    @property
    def v(self) -> float: ...

    @property
    def capture_mono_ns(self) -> int: ...


def measurement_sigma(motion: Motion, point: object) -> float:
    """The 1-sigma of a detection's centre, frame widths: the base, plus what its box's width adds, times the border
    factor when the box is cut off by the picture's border (a point without those fields has the base)."""
    sigma = motion.meas_sigma + motion.size_sigma * float(getattr(point, "width", 0.0))
    sigma *= motion.edge_sigma_factor if getattr(point, "edge", False) else 1.0
    return sigma * (motion.visual_sigma_factor if getattr(point, "visual", False) else 1.0)


class _Axis:
    """One axis of the constant-velocity filter: the posterior mean and covariance at the last update."""

    __slots__ = ("p", "p00", "p01", "p11", "v")

    def __init__(self, position: float, meas_var: float, velocity_var: float) -> None:
        self.p, self.v = position, 0.0
        self.p00, self.p01, self.p11 = meas_var, 0.0, velocity_var

    def predict(self, dt: float, q: float) -> tuple[float, float, float, float, float]:
        """The prior at dt after the last update: mean position, velocity, covariance (00, 01, 11)."""
        q2 = q * q
        p00 = self.p00 + 2 * dt * self.p01 + dt * dt * self.p11 + q2 * dt ** 4 / 4
        p01 = self.p01 + dt * self.p11 + q2 * dt ** 3 / 2
        p11 = self.p11 + q2 * dt * dt
        return self.p + self.v * dt, self.v, p00, p01, p11

    def advance(self, dt: float, q: float) -> None:
        """Move the posterior forward by dt: the filter's own prediction, stored."""
        self.p, self.v, self.p00, self.p01, self.p11 = self.predict(dt, q)

    def reset(self, position: float, meas_var: float, velocity_var: float) -> None:
        """Start again from one measurement: the velocity estimate is not carried over a long silence."""
        self.p, self.v = position, 0.0
        self.p00, self.p01, self.p11 = meas_var, 0.0, velocity_var

    def update(self, z: float, dt: float, q: float, r2: float, offset: float = 0.0) -> None:
        """The measurement's update; `offset` is the image shift the camera's own turn caused since the last one."""
        p, v, p00, p01, p11 = self.predict(dt, q)
        p += offset
        s = p00 + r2
        k0, k1 = p00 / s, p01 / s
        y = z - p
        self.p, self.v = p + k0 * y, v + k1 * y
        # Joseph-free form, exact for the scalar measurement: P+ = (I - K H) P-.
        self.p00, self.p01, self.p11 = (1 - k0) * p00, (1 - k0) * p01, p11 - k1 * p01


class Track:
    """One object followed through its detections. `id` and `subject` never change."""

    def __init__(self, track_id: str, first: Point, motion: Motion, confirm: tuple[int, int] = (1, 1)) -> None:
        self.id, self.subject, self.motion = track_id, first.subject, motion
        # Confirmation: seen in `need` of the last `window` frames it was looked for in (a lone false detection
        # is not a track worth a lock; one missed frame does not unconfirm a good one).
        self.confirm = confirm
        self.parent: str | None = None  # the track this one relocked (its template is the reference)
        self.hits: deque[bool] = deque([True], maxlen=confirm[1])
        r2, v2 = motion.meas_sigma ** 2, motion.velocity_sigma ** 2
        self._axes = (_Axis(first.u, r2, v2), _Axis(first.v, r2, v2))
        self.last_ns = first.capture_mono_ns  # the instant the filter's state is at: the last detection or coast
        self.seen_ns = first.capture_mono_ns  # the last real detection taken (a template find is not one)
        self.coasted_s = 0.0  # seconds the state has been moved on without a detection (coast)
        # A frame passed whose camera motion could not be measured (coast with no matrix): detections after it moved by
        # the camera's turn as well as the target's, so the velocity they taught is partly the camera's. It is dropped
        # when a matrix returns (it would then be counted twice), not at every detection: a scene whose motion is
        # never measured keeps learning the velocity from them.
        self.unmeasured = False
        self.u, self.v = first.u, first.v  # the last measured position
        self.missed = 0  # looked-at frames in a row without it
        # What a STATIC object's carried place can be wrong by, in frame widths squared: only the camera-motion
        # measure's own error since the last real detection (h_sigma_px per measured frame, noh_sigma_px per frame
        # that could not be measured). The filter's velocity and drift terms are for things that move; the ground
        # check (groundgate.py) judges a target pad that does not, so it uses this alone.
        self.carry_var = 0.0
        # Whether `carry_var` is the whole story: True while EVERY frame since the last real detection came with a
        # measured camera motion. One frame without it (no matrix: an overrun, blur, a restarted chain; or no measure at
        # all: `guidance.ego_motion` off, OpenCV missing, a frame without pixels) and the place is a HELD one, not a
        # carried one: how far the picture moved meanwhile is unknown and no variance states it. A check that judges a
        # box against the carried place then has no prior and must say so (groundgate.evaluate: `unavailable`), or it
        # refuses the true target pad on every frame, because a refused box never corrects the place.
        self.carry_measured = True
        self.updates = 1
        self.size = (float(getattr(first, "width", 0.0)), float(getattr(first, "height", 0.0)))  # box, frame widths

    def _dt(self, t_ns: int) -> float:
        return max(0.0, (t_ns - self.last_ns) / NS)  # a reordered frame is judged at the last update

    def predicted(self, t_ns: int, shift: tuple[float, float] | None = None,
                  meas_sigma: float | None = None) -> tuple[float, float, float, float]:
        """Predicted (u, v) at t and the innovation variance of each axis.

        The mean moves with the estimated velocity for at most `velocity_horizon_s`, and the filter's covariance is
        taken at that time too (its own white-acceleration growth, a^2 dt^4 / 4, is not believed for seconds: it
        would make the gate span the picture); for the time past the horizon the covariance grows by a stated
        drift (`drift_sigma`) instead.
        `shift` is the image displacement the camera's own rotation since the last update causes, from attitude
        samples at both instants (never extrapolated: None when either is missing); with it the drift term is
        replaced by the small residual `attitude_sigma`."""
        m = self.motion
        dt, q, r2 = self._dt(t_ns), m.accel_sigma, (m.meas_sigma if meas_sigma is None else meas_sigma) ** 2
        held = min(dt, max(0.0, m.velocity_horizon_s - self.coasted_s))
        extra = (m.attitude_sigma ** 2 if shift is not None
                 else (m.drift_sigma * max(0.0, dt - held)) ** 2)
        out: list[float] = []
        for axis, d in zip(self._axes, shift or (0.0, 0.0), strict=True):
            at_horizon = axis.predict(held, q)
            out += [at_horizon[0] + d, at_horizon[2] + extra + r2]
        return out[0], out[2], out[1], out[3]

    def distance2(self, point: Point, max_gate: float | None = None,
                  shift: tuple[float, float] | None = None) -> float | None:
        """The squared Mahalanobis distance of a detection of this subject, or None when it is outside the gate.
        `max_gate` replaces the motion's Euclidean ceiling (a relock's own gate)."""
        if point.subject != self.subject:
            return None
        pu, pv, su, sv = self.predicted(point.capture_mono_ns, shift, measurement_sigma(self.motion, point))
        d2 = (point.u - pu) ** 2 / su + (point.v - pv) ** 2 / sv
        last = (self.u + (shift[0] if shift else 0.0), self.v + (shift[1] if shift else 0.0))
        near = min(math.hypot(point.u - pu, point.v - pv), math.hypot(point.u - last[0], point.v - last[1]))
        ceiling = self.motion.max_gate if max_gate is None else max_gate
        if d2 > self.motion.threshold or near > ceiling:
            return None
        return d2

    def nearest(self, points: Sequence[Point], max_gate: float | None = None,
                shift: Callable[[int], tuple[float, float] | None] | None = None) -> int | None:
        """Gated nearest neighbour: the index of the detection nearest in d^2 among those within the gate.
        `shift(capture_ns)` is the camera-rotation displacement since the last update, when known."""
        best: tuple[float, int] | None = None
        for i, point in enumerate(points):
            d2 = self.distance2(point, max_gate, None if shift is None else shift(point.capture_mono_ns))
            if d2 is not None and (best is None or d2 < best[0]):
                best = (d2, i)
        return None if best is None else best[1]

    def take(self, point: Point, shift: tuple[float, float] | None = None) -> None:
        """The detection is this track's: the filter's update at its capture time."""
        dt, q = self._dt(point.capture_mono_ns), self.motion.accel_sigma
        r2 = measurement_sigma(self.motion, point) ** 2
        for axis, z, d in zip(self._axes, (point.u, point.v), shift or (0.0, 0.0), strict=True):
            if dt > self.motion.velocity_horizon_s:
                # The velocity was believed for `velocity_horizon_s` only; what a longer silence leaves of it is a
                # guess, so the estimate restarts from this measurement rather than learn from a wrong prediction.
                axis.reset(z, r2, self.motion.velocity_sigma ** 2)
            else:
                axis.update(z, dt, q, r2, d)
        self.last_ns = max(self.last_ns, point.capture_mono_ns)
        self.u, self.v = point.u, point.v
        if getattr(point, "visual", False):
            # A find by the template is the picture's own answer, not a detection: it moves the estimate but is
            # neither a confirmation, nor a reset of the clocks (`seen_ns`, `coasted_s`, `missed`) that bound
            # how long a lock may live without the detector, or a template that matches anything would hold it.
            self.updates += 1
            return
        self.seen_ns, self.coasted_s = max(self.seen_ns, point.capture_mono_ns), 0.0
        self.carry_var, self.carry_measured = 0.0, True  # the place is a measured one again
        self.missed = 0
        self.updates += 1
        self.hits.append(True)
        width, height = float(getattr(point, "width", 0.0)), float(getattr(point, "height", 0.0))
        if width > 0 and height > 0:
            self.size = (0.7 * self.size[0] + 0.3 * width if self.size[0] else width,
                         0.7 * self.size[1] + 0.3 * height if self.size[1] else height)

    def hold(self) -> None:
        """A frame passed that this track was not carried through (nobody measured the camera's motion, or the frame
        was dropped after it was measured): the state stays as it is and the carried place is no longer a prior."""
        self.carry_measured = False

    def miss(self) -> None:
        """A frame it was looked for in without it."""
        self.missed += 1
        self.hits.append(False)

    @property
    def confirmed(self) -> bool:
        return sum(self.hits) >= self.confirm[0]

    def coast(self, t_ns: int, h: tuple[float, ...] | None, width_px: float) -> None:
        """Move the state to the frame captured at `t_ns` without a detection, through the camera's own motion.

        `h` is the homography (egomotion.EgoResult.h, full-frame pixels) from the previous frame to this one; the
        position goes through it, the velocity through its Jacobian, and the variance grows by the transfer
        error `h_sigma` per frame. Without it (None: blind, too few features) nothing is guessed: the variance
        grows by `noh_sigma` instead. The velocity moves the position for the first `velocity_horizon_s` of
        coasting only; past it the position is held and the stated drift (`drift_sigma`) widens the variance.
        Frame widths are the unit of the state, so pixels are `width_px` times that."""
        from .egomotion import apply_h, jacobian  # noqa: PLC0415  (cv2 is not needed without ego-motion)

        m = self.motion
        dt = max(0.0, (t_ns - self.last_ns) / NS)
        if dt == 0.0:
            return
        if h is not None and self.unmeasured:
            self.unmeasured = False
            for axis in self._axes:
                axis.v, axis.p01, axis.p11 = 0.0, 0.0, m.velocity_sigma ** 2
        believed = min(dt, max(0.0, m.velocity_horizon_s - self.coasted_s))
        for axis in self._axes:
            axis.advance(believed, m.accel_sigma)
            axis.p00 += (m.drift_sigma * (dt - believed)) ** 2
        x, y = self._axes[0].p * width_px, self._axes[1].p * width_px
        if h is not None:
            nx, ny = apply_h(h, x, y)
            jxx, jxy, jyx, jyy = jacobian(h, x, y)
            vu, vv = self._axes[0].v, self._axes[1].v
            self._axes[0].p, self._axes[1].p = nx / width_px, ny / width_px
            lx, ly = apply_h(h, self.u * width_px, self.v * width_px)  # the last measured place moves with the picture
            self.u, self.v = lx / width_px, ly / width_px
            self._axes[0].v, self._axes[1].v = jxx * vu + jxy * vv, jyx * vu + jyy * vv
            # Variance through the Jacobian, the cross terms neglected (the Jacobian is near the identity or a
            # small rotation of it for a camera that turns a few degrees between two frames).
            self._axes[0].p00 = jxx * jxx * self._axes[0].p00 + (m.h_sigma_px / width_px) ** 2
            self._axes[1].p00 = jyy * jyy * self._axes[1].p00 + (m.h_sigma_px / width_px) ** 2
            self.carry_var += (m.h_sigma_px / width_px) ** 2
        else:
            self.unmeasured = True
            self.carry_measured = False
            for axis in self._axes:
                axis.p00 += (m.noh_sigma_px / width_px) ** 2
            self.carry_var += (m.noh_sigma_px / width_px) ** 2
        self.coasted_s += dt
        self.last_ns = t_ns
        if self.coasted_s >= m.velocity_horizon_s:
            for axis in self._axes:
                axis.v, axis.p01, axis.p11 = 0.0, 0.0, m.velocity_sigma ** 2

    @property
    def position(self) -> tuple[float, float]:
        """The filter's estimate of the centre at the last update (frame widths): the measurement smoothed with
        what the track knew, so that boxes of one object that differ by a few pixels do not move it."""
        return self._axes[0].p, self._axes[1].p

    @property
    def sigma(self) -> tuple[float, float]:
        """The 1-sigma of `position`, frame widths."""
        return math.sqrt(self._axes[0].p00), math.sqrt(self._axes[1].p00)

    def unseen_s(self, t_ns: int) -> float:
        """Seconds from the last detection taken to `t_ns`."""
        return max(0.0, (t_ns - self.seen_ns) / NS)
