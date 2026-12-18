"""The gimbal's pitch follows what the node asks for (`gimbal.tilt.dynamic`; off by default).

The node works the tilt out from the drone's height and serves it with its camera declaration
(GET /api/v2/self/cameras, `mount.tilt.wanted_pitch_deg`; swarm-orchestrator docs/design/camera-dynamic-tilt.md).
`TiltFollower` reads it every `gimbal.tilt.poll_s` and hands it to the gimbal's keeper (gimbal.py), which alone
moves the camera and vouches for where it points. This module sends nothing to the camera and nothing to the node
but that GET.

Whenever there is nothing usable to follow, the pitch last accepted is kept (at start: `gimbal.pitch_deg`) and the
status says why (`held`):

- `node-unreachable`, `node:<code>`: the node did not answer;
- `node-static`: the node lists no such camera or declares its tilt fixed (an older node, or one configured
  so). The gimbal is then taken back to `gimbal.pitch_deg`, which is the pitch that node turns bearings with,
  and no pitch is stated: the service behaves as with the switch off, with no file edited;
- `invalid`: what the node asks for is not a number;
- `out-of-range`: it is outside `gimbal.tilt.min_pitch_deg..max_pitch_deg`, this drone's own bounds. Readiness
  reason `tilt:out-of-range`: the node and this configuration disagree on what the gimbal may do.

The hysteresis is the node's (it asks for whole degrees and changes them seldom); this side adds none, so that the
tilt the node checked a mission with is the tilt the camera ends at.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable
from typing import Any, Protocol

from .config import GimbalTiltConfig
from .health import Health
from .logs import log
from .node import NodeApi, NodeError, code_key

LOG = logging.getLogger("swarm_payload.tilt")
NS = 1_000_000_000
OUT_OF_RANGE = "tilt:out-of-range"
NODE_STATES = frozenset({"start", "tracking", "hold"})
NODE_REASONS = frozenset({"standoff", "height-unknown", "low", "max_sight", "min_deg", "max_deg"})


class PitchTaker(Protocol):
    """What the follower asks of the gimbal's keeper."""

    def request_pitch(self, pitch_deg: float, stated: bool = True) -> bool: ...


def wanted_pitch(cameras: list[dict[str, Any]], camera_id: str) -> tuple[float | None, dict[str, Any] | None]:
    """(the pitch the node asks for, its `mount.tilt`) for a camera. (None, None): the node declares no dynamic
    tilt for it; (None, tilt): it does, but what it asks for is not a finite number."""
    declared = next((c for c in cameras if c.get("id") == camera_id), None)
    mount = declared.get("mount") if declared is not None else None
    tilt = mount.get("tilt") if isinstance(mount, dict) else None
    if not isinstance(tilt, dict) or tilt.get("dynamic") is not True:
        return None, None
    pitch = tilt.get("wanted_pitch_deg")
    if isinstance(pitch, bool) or not isinstance(pitch, int | float) or not math.isfinite(pitch):
        return None, tilt
    return float(pitch), tilt


class TiltFollower:
    """`step()` is one bounded unit of work for the app's worker loop: at most one GET to the node."""

    def __init__(self, cfg: GimbalTiltConfig, camera_id: str, api: NodeApi, keeper: PitchTaker, health: Health,
                 stop: threading.Event, now_ns: Callable[[], int], start_pitch_deg: float) -> None:
        self.cfg, self.camera_id, self.api, self.keeper, self.health = cfg, camera_id, api, keeper, health
        self.stop, self.now_ns, self.start_pitch_deg = stop, now_ns, start_pitch_deg
        self._due_ns = 0
        self._lock = threading.Lock()
        self._status: dict[str, Any] = {"following": False, "held": "starting", "pitch_deg": start_pitch_deg,
                                        "node_state": None, "node_reason": None, "height_m": None, "asked_at_ns": None}

    def status(self) -> dict[str, Any]:
        with self._lock:
            out = dict(self._status)
        asked = out.pop("asked_at_ns")
        # How old what the gimbal follows is: it grows while the node is not heard.
        out["age_s"] = None if asked is None else round((self.now_ns() - asked) / NS, 1)
        return out

    def step(self) -> bool:
        now = self.now_ns()
        if now < self._due_ns:
            return False
        self._due_ns = now + int(self.cfg.poll_s * NS)
        try:
            cameras = self.api.cameras()
        except NodeError as error:
            problem = error.problem
            if problem.status == 401:
                self.api.refresh_token()
            self._hold("node-unreachable" if problem.code == "no-answer" else f"node:{code_key(problem.code)}")
            return True
        pitch, tilt = wanted_pitch(cameras, self.camera_id)
        if tilt is None:
            # Back to the one pitch a node with a fixed tilt knows, stating none (it would refuse the field).
            self.keeper.request_pitch(self.start_pitch_deg, stated=False)
            with self._lock:
                self._status.update(pitch_deg=self.start_pitch_deg)
            self._hold("node-static")
        elif pitch is None:
            self._hold("invalid")
        elif not self.keeper.request_pitch(pitch):
            self.health.degrade(OUT_OF_RANGE, f"the node asks for pitch {pitch:g} deg, outside gimbal.tilt "
                                f"{self.cfg.min_pitch_deg:g}..{self.cfg.max_pitch_deg:g}")
            self._hold("out-of-range")
        else:
            self.health.recover(OUT_OF_RANGE)
            self.health.count("tilt:followed")
            state, reason, height = tilt.get("state"), tilt.get("reason"), tilt.get("height_m")
            with self._lock:
                changed = self._status["pitch_deg"] != pitch or not self._status["following"]
                self._status.update(
                    following=True, held=None, pitch_deg=pitch, asked_at_ns=now,
                    # The node is outside this process: only its known words reach the status file.
                    node_state=state if state in NODE_STATES else "other",
                    node_reason=reason if reason in NODE_REASONS else None if reason is None else "other",
                    height_m=float(height) if isinstance(height, int | float) and not isinstance(height, bool)
                    and math.isfinite(height) else None)
            if changed:
                log(LOG, logging.INFO, "tilt-follow", pitch_deg=pitch, node_state=state, node_reason=reason,
                    height_m=height)
        return True

    def _hold(self, why: str) -> None:
        self.health.count(f"tilt:held:{why}")
        with self._lock:
            changed = self._status["held"] != why
            self._status.update(following=False, held=why)
        if changed:
            log(LOG, logging.WARNING, "tilt-held", why=why, pitch_deg=self._status["pitch_deg"])
