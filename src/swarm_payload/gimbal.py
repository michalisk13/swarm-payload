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

This is the only module of the service that talks to the camera's SDK port. It sends gimbal commands to
the camera and nothing to the flight controller or the node.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any, Protocol

from .config import GimbalConfig
from .health import Health
from .logs import log
from .model import Sighting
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
        self._status: dict[str, Any] = {"state": "starting", "mode_wanted": cfg.mode, "pitch_wanted_deg": cfg.pitch_deg}
        health.degrade("starting:gimbal")

    # ---- read from other threads ------------------------------------------------------------------

    def confirmed_at(self, capture_mono_ns: int) -> bool:
        """Whether a frame captured at that instant was taken with the gimbal confirmed (and still so now)."""
        with self._lock:
            return self._confirmed and capture_mono_ns >= self._confirmed_since_ns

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

    def _apply(self) -> None:
        assert self._client is not None
        cfg = self.cfg
        done = point(self._client, cfg.mode, cfg.pitch_deg, tolerance_deg=cfg.tolerance_deg, settle_s=cfg.settle_s,
                     clock=self._clock, sleep=self._sleep)
        if not done.settled:
            raise GimbalNotConfirmed(f"the gimbal was still moving {cfg.settle_s:g} s after the command")
        off = self._angle_off()
        if off is not None and cfg.angle_check == "enforce":
            raise GimbalNotConfirmed(off)
        now = self.now_ns()
        self._retry.reset()
        self._early_left = EARLY_RECHECKS
        self._due_ns = self._next_recheck(now)
        with self._lock:
            self._confirmed, self._confirmed_since_ns, self._ever = True, now, True
            self._status.update(
                state="confirmed", mode=done.mode, mode_changed=done.mode_changed, pitch_judged=done.pitch_judged,
                pitch_read_deg=done.attitude.pitch_deg, yaw_read_deg=done.attitude.yaw_deg,
                roll_read_deg=done.attitude.roll_deg, error=None)
        self.health.count("gimbal-pointed")
        self.health.recover("starting:gimbal")
        self.health.recover("gimbal")
        log(LOG, logging.INFO, "gimbal-confirmed", mode=done.mode, mode_changed=done.mode_changed,
            pitch_wanted_deg=cfg.pitch_deg, pitch_read_deg=done.attitude.pitch_deg, pitch_judged=done.pitch_judged)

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
        off = self._angle_off()
        if off is not None and (self.cfg.angle_check == "enforce" or self._repoints < WARN_REPOINTS):
            self._repoints += 1
            self.health.count("gimbal-angle-repointed")
            self._unconfirm(f"{off}: pointing the gimbal again")
            self._due_ns = self.now_ns()
            return
        self.health.count("gimbal-rechecks")
        self._due_ns = self._next_recheck(self.now_ns())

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
    was not confirmed is dropped and counted, never published."""

    def __init__(self, inner: SightingSink, guard: GimbalGuard, health: Health) -> None:
        self.inner, self.guard, self.health = inner, guard, health

    def offer(self, s: Sighting) -> None:
        if not self.guard.confirmed_at(s.capture_mono_ns):
            self.health.count("dropped:gimbal-unconfirmed")
            return
        self.inner.offer(s)
