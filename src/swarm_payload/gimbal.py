"""The service's keeper of the SIYI gimbal's mode and pitch.

- `GimbalKeeper`: a worker. At start, and again whenever the gimbal can no longer be vouched for, it runs
  the measured procedure (`siyi_pointing.point`: mode, read-back, wait until still, angle) with bounded
  waits, and retries with backoff; in between it reads the mode back every `recheck_s`.
- `SightingGate`: drops (and counts) every sighting captured while the gimbal was not confirmed. The node
  turns image angles into a ray with the declared mount, so a camera at another angle would give wrong
  bearings without any error.

In fpv the angle is sent but its read-back cannot be judged (siyi_pointing.py): the status then says
`pitch_judged: false` and carries the reading as it came.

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
from .siyi_pointing import GimbalNotConfirmed, Sleep, point

LOG = logging.getLogger("swarm_payload.gimbal")
NS = 1_000_000_000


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
                 sleep: Sleep | None = None) -> None:
        self.cfg, self.health, self.stop, self.now_ns = cfg, health, stop, now_ns
        self._connect = connect if connect is not None else self._open
        self._disturbed = disturbed
        self._sleep_inner = sleep if sleep is not None else self._stop_wait
        self._client: SiyiClient | None = None
        self._retry = Retry(1.0, now_ns)
        self._due_ns = 0
        self._generation = disturbed()
        self._lock = threading.Lock()  # guards what other threads read: the two fields below and _status
        self._confirmed = False
        self._confirmed_since_ns = 0
        self._ever = False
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
        now = self.now_ns()
        self._retry.reset()
        self._due_ns = now + int(cfg.recheck_s * NS) if cfg.recheck_s else 2**62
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

    def _recheck(self) -> None:
        """Read-only: the mode. The angle is not re-read for a verdict (in fpv it cannot be judged, above)
        and not re-sent (whether a repeated identical angle command disturbs the gimbal is not measured)."""
        assert self._client is not None
        mode = self._client.gimbal_mode().name
        if mode != self.cfg.mode:
            self.health.count("gimbal-mode-lost")
            self._unconfirm(f"gimbal mode is {mode}, not {self.cfg.mode}: pointing the gimbal again")
            self._due_ns = self.now_ns()
            return
        self.health.count("gimbal-rechecks")
        self._due_ns = self.now_ns() + int(self.cfg.recheck_s * NS)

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
