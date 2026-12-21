"""The service's keeper of the SIYI gimbal's mode and pitch.

- `GimbalKeeper`: a worker. At start, and again whenever the gimbal can no longer be vouched for, it runs
  the measured procedure (`siyi_pointing.point`: mode, read-back, wait until still, angle) with bounded
  waits, and retries with backoff; in between it reads the mode back every `recheck_s`.
- `SightingGate`: drops (and counts) every sighting captured while the gimbal was not confirmed. The node
  turns image angles into a ray with the declared mount, so a camera at another angle would give wrong
  bearings without any error.

In fpv the camera's reading alone cannot confirm the angle (siyi_pointing.py; `pitch_judged: false`). With the
airframe's roll and pitch from the node it can: the keeper compares the reading with the pitch a camera fixed at
the commanded angle must have (`gimbal.angle_check`). This catches another controller (the flight controller's
mount driver, the pilot's RC, SIYI's app) tilting the camera without changing its mode. Pitch only: what the yaw
reading is relative to in fpv is not measured, so a camera turned sideways is not caught.

With `gimbal.tilt.dynamic` (follow only) the pitch is not one number: `request_pitch` (tilt.py, from what the node
asks for) gives the keeper a new one. The keeper then stops vouching (state `moving`: the gate drops what was
captured from then on), points the gimbal, and vouches again once the read-back is within the tolerance. Every
sighting passed after that carries the pitch the gimbal read back (`stamp`), which the node turns its bearing
with: a measured pitch, never the commanded one. A move that fails is retried like any other failed pointing.
While the node declares no dynamic tilt (an older node, or one configured for a fixed tilt) the keeper is asked
for `gimbal.pitch_deg` and to state nothing: the service then behaves as with the switch off. Going from one
to the other is a move like any other: nothing captured before it is published after it.

This is the only module of the service that commands the gimbal. One other reaches the camera's SDK port, on a
socket of its own and only with `gimbal.attitude_stream.enabled`: gimbal_stream.py, which asks for the attitude
stream and reads it (it sets nothing). Neither sends anything to the flight controller or the node.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Protocol

from .config import GimbalConfig
from .health import Health
from .logs import log
from .model import CameraAttitude, Sighting
from .pipeline import Retry, SightingSink
from .siyi import SiyiClient, SiyiError
from .siyi_pointing import GimbalNotConfirmed, Sleep, expected_pitch_deg, point

LOG = logging.getLogger("swarm_payload.gimbal")
NS = 1_000_000_000
ANGLE_READS = 3  # readings in a row that must all be off: one gust or late answer is no verdict
ANGLE_READ_GAP_S = 1.0
# The node answers for a past instant only (it interpolates, never extrapolates): the wait before asking.
POSE_WAIT_S = 0.5
# Not judged while the camera turns faster than this (its reading and the node's attitude are then compared a
# few ms apart) or the airframe leans further than this to the side (how the camera orders its angles is not measured).
ANGLE_MAX_RATE_DPS = 10.0
ANGLE_MAX_ROLL_DEG = 10.0
# A camera pushed by hand can stay where it was pushed (drone 1, 2026-12-16: confirmed at -42.9, at -2.5 by the
# first re-check, pushed up around then), and it is handled most just after power-up. So the first re-checks after
# each pointing come quickly: EARLY_RECHECKS of them, EARLY_RECHECK_S apart.
EARLY_RECHECK_S = 5.0
EARLY_RECHECKS = 12
# Under `warn` a camera found off its angle is pointed again this often, until a reading is right; then it is
# only reported. Bounded: a wrong airframe angle must not move the camera and close the gate for ever.
WARN_REPOINTS = 3

# The airframe's (roll, pitch) in degrees at a monotonic instant, or None when the node has none for it.
Airframe = Callable[[int], "tuple[float, float] | None"]


class _Stopping(Exception):
    """The service is stopping: the procedure in progress is abandoned at its next wait."""


class GimbalGuard(Protocol):
    """What the sighting gate asks of the keeper."""

    def confirmed_at(self, capture_mono_ns: int) -> bool: ...


class GimbalKeeper:
    """Owns the gimbal for the service. `step()` is one bounded unit of work (the app's worker loop calls
    it; tests call it directly on a controlled clock).

    States, as `status()["state"]` gives them: `starting` (never confirmed yet), `confirmed`,
    `unconfirmed` (was confirmed, then a re-check or the camera stream said otherwise). Not confirmed
    means readiness reason `gimbal` (or `starting:gimbal`) and a closed sighting gate.

    Retries: one attempt is bounded by the client's timeout x tries per request and `settle_s` per wait;
    a failed attempt is repeated after 1, 2, 4 ... 30 s for as long as the service runs, like the camera
    (giving up would leave the drone without detection for the rest of the flight).

    `disturbed` returns a number that changes whenever the camera's stream had to be reopened (the camera
    may have been power-cycled, and whether it keeps its mode and angle over that is not known): the
    keeper then points the gimbal again before vouching for it.
    """

    def __init__(self, cfg: GimbalConfig, health: Health, stop: threading.Event, now_ns: Callable[[], int], *,
                 connect: Callable[[], SiyiClient] | None = None, disturbed: Callable[[], int] = lambda: 0,
                 sleep: Sleep | None = None, airframe: Airframe | None = None) -> None:
        self.cfg, self.health, self.stop, self.now_ns = cfg, health, stop, now_ns
        self._connect = connect if connect is not None else self._open
        self._disturbed = disturbed
        self._airframe = airframe
        self._sleep_inner = sleep if sleep is not None else self._stop_wait
        self._client: SiyiClient | None = None
        self._retry = Retry(1.0, now_ns)
        self._due_ns = 0
        self._generation = disturbed()
        self._lock = threading.Lock()  # guards what other threads read: the two fields below and _status
        self._confirmed = False
        self._confirmed_since_ns = 0
        self._ever = False
        self._early_left = 0
        self._repoints = 0
        # The pitch being kept: gimbal.pitch_deg, or with gimbal.tilt.dynamic the last one asked for and accepted.
        self._target_deg = cfg.pitch_deg
        # Under the lock, written by request_pitch on another thread: (the pitch, whether sightings state it).
        self._requested: tuple[float, bool] = (cfg.pitch_deg, False)
        self._stated = False  # under the lock: sightings state the measured pitch (the node declares a dynamic tilt)
        self._measured_deg: float | None = None  # under the lock: the read-back the current confirmation rests on
        # Read-backs of the gimbal's own attitude, (when in hand, pitch, roll) deg, newest last: the pitch and roll a
        # frame was taken with are looked up by its capture time (attitude_at), not taken from the latest one.
        self._readings: deque[tuple[int, float, float, int]] = deque(maxlen=64)
        self._epoch = 0  # counts the confirmations: a read-back belongs to the one it was taken in
        self._moved_ns = -1  # when the last move to a new pitch began: nothing captured up to then has that pitch
        self._retargeted = False  # a retarget is waiting for its confirmation (worker thread only)
        self._status: dict[str, Any] = {"state": "starting", "mode_wanted": cfg.mode, "pitch_wanted_deg": cfg.pitch_deg}
        health.degrade("starting:gimbal")

    # ---- read from other threads ------------------------------------------------------------------

    def confirmed_at(self, capture_mono_ns: int) -> bool:
        """Whether a frame captured at that instant was taken with the gimbal confirmed (and still so now)."""
        with self._lock:
            return self._confirmed and capture_mono_ns >= self._confirmed_since_ns

    def attitude_at(self, capture_mono_ns: int) -> tuple[float, float, float] | None:
        """(pitch, roll, seconds between the read-back and the capture) for a frame captured at that instant: the
        read-back nearest in time within the current confirmation (the gimbal pointed, and still so now). None when
        the gimbal was not confirmed at that instant or has no read-back of that confirmation."""
        with self._lock:
            if not (self._confirmed and capture_mono_ns >= self._confirmed_since_ns):
                return None
            epoch = [r for r in self._readings if r[3] == self._epoch]
        if not epoch:
            return None
        read_ns, pitch, roll, _ = min(epoch, key=lambda r: abs(r[0] - capture_mono_ns))
        return pitch, roll, abs(read_ns - capture_mono_ns) / 1e9

    def stamp(self, capture_mono_ns: int) -> tuple[bool, float | None]:
        """For a frame captured at that instant: (may it be published, the pitch it must state).

        (False, None): the gimbal was not confirmed then or is not now: the frame's angles belong to no pitch
        that can be vouched for. (True, None): confirmed at `gimbal.pitch_deg` with nothing to state (the node
        declares a fixed tilt). (True, pitch): confirmed, and the node turns the bearing with this pitch, the
        gimbal's own read-back (against the horizon, negative down)."""
        with self._lock:
            if not (self._confirmed and capture_mono_ns >= self._confirmed_since_ns):
                return False, None
            if not self._stated:
                return True, None
            return self._measured_deg is not None, self._measured_deg

    def request_pitch(self, pitch_deg: float, stated: bool = True) -> bool:
        """Any thread: keep this pitch from now on, and state it with every sighting (`stated`) or not. False (and
        nothing changes) unless gimbal.tilt.dynamic is on and the pitch is inside gimbal.tilt's own bounds. The
        worker moves the gimbal at its next step."""
        tilt = self.cfg.tilt
        if not tilt.dynamic or not tilt.min_pitch_deg <= pitch_deg <= tilt.max_pitch_deg:
            return False
        with self._lock:
            self._requested = (float(pitch_deg), stated)
        return True

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    # ---- the worker ---------------------------------------------------------------------------------

    def _open(self) -> SiyiClient:
        return SiyiClient.open(self.cfg.host, self.cfg.port, bind=self.cfg.bind, timeout_s=self.cfg.timeout_s,
                               retries=self.cfg.retries)

    def _stop_wait(self, seconds: float) -> None:
        self.stop.wait(seconds)

    def _sleep(self, seconds: float) -> None:
        self._sleep_inner(seconds)
        if self.stop.is_set():
            raise _Stopping

    def _clock(self) -> float:
        return self.now_ns() / NS

    def step(self) -> bool:
        """False when nothing was due (the worker may sleep briefly)."""
        now = self.now_ns()
        generation = self._disturbed()
        if generation != self._generation:
            self._generation = generation
            if self._confirmed:
                self._unconfirm("the camera stream was reopened: pointing the gimbal again")
                self._due_ns = now
        with self._lock:
            requested, stated = self._requested
            changed = requested != self._target_deg or stated != self._stated
        if changed:
            self._retarget(requested, stated, now)
        if now < self._due_ns:
            return False
        try:
            if self._client is None:
                self._client = self._connect()
            if self._confirmed:
                self._recheck()
            else:
                self._apply()
        except _Stopping:
            return False
        except SiyiError as error:
            self._failed(error)
        return True

    def _retarget(self, pitch_deg: float, stated: bool, now: int) -> None:
        """A new pitch to keep, or a change of whether it is stated (gimbal.tilt.dynamic). From here on nothing
        is vouched for until the gimbal has been pointed and read back: frames captured before or while it moves
        are dropped by the gate, so none is published under the other pitch or the other rule. Readiness is not
        degraded for the move itself (it is the service working, not a fault); a move that fails is.

        The gate closes even for a step smaller than tolerance_deg. Kept open, the frames taken while the gimbal moves
        would state the old read-back (up to the step off), and the next read-back would come only at the re-check:
        the rule is that a stated pitch is the read-back of the confirmation the frame was captured in. The hold this
        costs is the confirmation's own time, short in follow since the yaw is not waited for (`gimbal.confirm_yaw`)."""
        was = self._target_deg
        self._target_deg = pitch_deg
        self._moved_ns = now
        self._retargeted = True
        self._due_ns = now
        self._retry.reset()
        with self._lock:
            if self._confirmed:
                self._confirmed = False
                self._status.update(state="moving")
            self._stated = stated
            self._status.update(pitch_wanted_deg=pitch_deg, pitch_stated=stated)
        self.health.count("gimbal-retargeted")
        log(LOG, logging.INFO, "gimbal-retarget", pitch_from_deg=was, pitch_to_deg=pitch_deg)

    def _apply(self) -> None:
        assert self._client is not None
        cfg = replace(self.cfg, pitch_deg=self._target_deg)
        done = point(self._client, cfg.mode, cfg.pitch_deg, tolerance_deg=cfg.tolerance_deg, settle_s=cfg.settle_s,
                     clock=self._clock, sleep=self._sleep, judge_yaw=cfg.confirm_yaw == "judge")
        if not done.settled:
            raise GimbalNotConfirmed(f"the gimbal was still moving {cfg.settle_s:g} s after the command")
        read_ns = self.now_ns()  # when the read-back that the status keeps was in hand (just after it was taken)
        off = self._angle_off()
        if off is not None and cfg.angle_check == "enforce":
            raise GimbalNotConfirmed(off)
        now = self.now_ns()
        # A new pitch's hold, from the request to the read-back that ends it (frames are dropped meanwhile); None
        # for a pointing that was not a retarget.
        moved_s = None if not self._retargeted else round((read_ns - self._moved_ns) / NS, 3)
        self._retargeted = False
        self._retry.reset()
        self._early_left = EARLY_RECHECKS
        self._due_ns = self._next_recheck(now)
        with self._lock:
            # Strictly after the move began, whatever the clock's resolution: a frame captured at the old pitch
            # must never be given the new one.
            self._confirmed, self._confirmed_since_ns, self._ever = True, max(now, self._moved_ns + 1), True
            self._measured_deg = done.attitude.pitch_deg if done.pitch_judged else None
            self._epoch += 1
            self._readings.append((read_ns, done.attitude.pitch_deg, done.attitude.roll_deg, self._epoch))
            self._status.update(
                pitch_measured_deg=self._measured_deg,
                state="confirmed", mode=done.mode, mode_changed=done.mode_changed, pitch_judged=done.pitch_judged,
                yaw_judged=done.yaw_judged, retarget_confirm_s=moved_s,
                pitch_read_deg=done.attitude.pitch_deg, yaw_read_deg=done.attitude.yaw_deg,
                roll_read_deg=done.attitude.roll_deg, read_mono_ns=read_ns, error=None)
        self.health.count("gimbal-pointed")
        self.health.recover("starting:gimbal")
        self.health.recover("gimbal")
        log(LOG, logging.INFO, "gimbal-confirmed", mode=done.mode, mode_changed=done.mode_changed,
            pitch_wanted_deg=cfg.pitch_deg, pitch_read_deg=done.attitude.pitch_deg, pitch_judged=done.pitch_judged,
            yaw_read_deg=done.attitude.yaw_deg, yaw_judged=done.yaw_judged, retarget_confirm_s=moved_s)

    def _next_recheck(self, now: int) -> int:
        if not self.cfg.recheck_s:
            return 2**62
        wait = self.cfg.recheck_s
        if self._early_left > 0:
            self._early_left -= 1
            wait = min(wait, EARLY_RECHECK_S)
        return now + int(wait * NS)

    def _recheck(self) -> None:
        """Read-only: the mode, then the angle (`_angle_off`); wrong, the gimbal is pointed again (under `warn`
        at most WARN_REPOINTS times in a row). The angle is not re-sent while it is right
        (whether a repeated identical angle command disturbs the gimbal is not measured)."""
        assert self._client is not None
        mode = self._client.gimbal_mode().name
        if mode != self.cfg.mode:
            self.health.count("gimbal-mode-lost")
            self._unconfirm(f"gimbal mode is {mode}, not {self.cfg.mode}: pointing the gimbal again")
            self._due_ns = self.now_ns()
            return
        if self.cfg.tilt.dynamic and not self._pitch_still_right():
            return
        off = self._angle_off()
        if off is not None and (self.cfg.angle_check == "enforce" or self._repoints < WARN_REPOINTS):
            self._repoints += 1
            self.health.count("gimbal-angle-repointed")
            self._unconfirm(f"{off}: pointing the gimbal again")
            self._due_ns = self.now_ns()
            return
        self.health.count("gimbal-rechecks")
        self._due_ns = self._next_recheck(self.now_ns())

    def _pitch_still_right(self) -> bool:
        """gimbal.tilt.dynamic (follow: the reading is against the horizon): the pitch every sighting states must
        still be the gimbal's. Read back at each re-check; within the tolerance it replaces the stated pitch, off
        it the gimbal is pointed again (False). A reading taken while the gimbal turns says nothing: kept."""
        assert self._client is not None
        att = self._client.attitude()
        if abs(att.pitch_rate_dps) > ANGLE_MAX_RATE_DPS:
            self.health.count("gimbal-pitch-unjudged")
            return True
        if abs(att.pitch_deg - self._target_deg) > self.cfg.tolerance_deg:
            self.health.count("gimbal-pitch-lost")
            self._unconfirm(f"the gimbal reads pitch {att.pitch_deg:+.1f} deg, {self._target_deg:+.1f} wanted: "
                            "pointing the gimbal again")
            self._due_ns = self.now_ns()
            return False
        read_ns = self.now_ns()
        with self._lock:
            self._measured_deg = att.pitch_deg
            self._readings.append((read_ns, att.pitch_deg, att.roll_deg, self._epoch))
            self._status.update(pitch_measured_deg=att.pitch_deg, pitch_read_deg=att.pitch_deg, read_mono_ns=read_ns)
        return True

    def _angle_off(self) -> str | None:
        """In words, a camera that is not at the commanded pitch against the airframe; None when it is, or when
        it cannot be judged (then the status says `angle: unjudged` and the mode alone is vouched for, as it is
        without a node: a missing attitude must not stop the detection)."""
        if self.cfg.mode != "fpv" or self.cfg.angle_check == "off" or self._airframe is None:
            return None
        read = expected = 0.0
        for attempt in range(ANGLE_READS):
            if attempt:
                self._sleep(ANGLE_READ_GAP_S)
            judged = self._read_angle()
            if judged is None:
                self._note_angle("unjudged", None, None)
                self.health.count("gimbal-angle-unjudged")
                return None
            read, expected = judged
            if abs(read - expected) <= self.cfg.angle_tolerance_deg:
                self._note_angle("ok", read, expected)
                self._repoints = 0
                return None
        self._note_angle("off", read, expected)
        self.health.count("gimbal-angle-off")
        detail = (f"the camera reads pitch {read:+.1f} deg, {expected:+.1f} expected for {self.cfg.pitch_deg:g} "
                  "against the airframe (pushed, restarted, or moved by another controller?)")
        log(LOG, logging.WARNING, "gimbal-angle-off", detail=detail, angle_check=self.cfg.angle_check)
        return detail

    def _read_angle(self) -> tuple[float, float] | None:
        """(read, expected) pitch against the horizon, or None when this reading cannot be judged."""
        assert self._client is not None and self._airframe is not None
        before = self.now_ns()
        att = self._client.attitude()
        at = (before + self.now_ns()) // 2
        self._sleep(POSE_WAIT_S)
        airframe = self._airframe(at)
        if airframe is None or abs(airframe[0]) > ANGLE_MAX_ROLL_DEG:
            return None
        if max(abs(att.pitch_rate_dps), abs(att.roll_rate_dps)) > ANGLE_MAX_RATE_DPS:
            return None
        return att.pitch_deg, expected_pitch_deg(self.cfg.pitch_deg, *airframe)

    def _note_angle(self, state: str, read: float | None, expected: float | None) -> None:
        with self._lock:
            self._status.update(angle=state, angle_read_deg=read,
                                angle_expected_deg=None if expected is None else round(expected, 1))

    def _unconfirm(self, detail: str) -> None:
        with self._lock:
            self._confirmed = False
            self._status.update(state="unconfirmed", error=detail)
        self.health.degrade("gimbal", detail)
        log(LOG, logging.WARNING, "gimbal-unconfirmed", detail=detail)

    def _failed(self, error: SiyiError) -> None:
        detail = f"{type(error).__name__}: {error}"
        self.health.count("gimbal-failed")
        with self._lock:
            self._confirmed = False
            self._status.update(state="unconfirmed" if self._ever else "starting", error=detail)
        # One reason for "not confirmed"; starting:gimbal stays beside it until the first confirmation.
        self.health.degrade("gimbal", detail)
        wait = self._retry.failed()
        self._due_ns = self._retry.at_ns
        if not isinstance(error, GimbalNotConfirmed):
            self._close_client()  # a fresh socket for the next attempt (unreachable, or a local socket fault)
        log(LOG, logging.WARNING, "gimbal-failed", error=detail, retry_in_s=wait)

    def _close_client(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            client.close()

    def close(self) -> None:
        """On the worker's own thread at shutdown. The gimbal is left as it is."""
        self._close_client()


class SightingGate:
    """Between the detector stage and the Publisher: a sighting whose frame was captured while the gimbal
    was not confirmed is dropped and counted, never published.

    `stamp` (only with gimbal.tilt.dynamic; GimbalKeeper.stamp): while the node declares a dynamic tilt every
    sighting passed states the pitch the gimbal read back for its frame, and one without (the gimbal has moved
    since) is dropped and counted."""

    def __init__(self, inner: SightingSink, guard: GimbalGuard, health: Health,
                 stamp: Callable[[int], tuple[bool, float | None]] | None = None,
                 attitude: Callable[[int], CameraAttitude | None] | None = None) -> None:
        self.inner, self.guard, self.health, self.stamp = inner, guard, health, stamp
        # gimbal.attitude_stream in use: the gimbal's attitude at the capture (None: none near it, or the node does
        # not know the field). A sighting without one is still published: the node falls back by itself.
        self.attitude = attitude

    def offer(self, s: Sighting) -> None:
        if not self.guard.confirmed_at(s.capture_mono_ns):
            self.health.count("dropped:gimbal-unconfirmed")
            return
        if self.stamp is not None:
            publish, pitch = self.stamp(s.capture_mono_ns)
            if not publish:
                self.health.count("dropped:gimbal-pitch-unknown")
                return
            if pitch is not None:
                s = replace(s, camera_pitch_deg=pitch)
        if self.attitude is not None:
            measured = self.attitude(s.capture_mono_ns)
            if measured is not None:
                s = replace(s, camera_attitude=measured)
        self.inner.offer(s)
