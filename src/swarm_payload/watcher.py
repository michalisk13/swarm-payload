"""Follows the node: the picture (mission subjects), the declared camera, and the event stream.

Runs on its own thread with its own client (the generated client is one-per-thread). The event stream
is resumed from the last id after every end (each 10 minutes, a node restart); `stream.reset`,
`stream.gap`, `clock.changed` and `subjects.changed` re-read the picture and the cameras (API v2 §7.2,
the procedure's §3). `report.done` states are counted, so the status file shows what became of reports.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from ._vendor import swarm_apps_v2 as v2
from .config import CameraConfig, GimbalTiltConfig
from .health import Health
from .logs import log
from .node import REPORT_STATES, NodeApi, NodeError, backoff, code_key, mission_subjects, to_problem
from .publisher import NodeContext
from .reports import CameraModel, MappingError

LOG = logging.getLogger("swarm_payload.watcher")
REFRESH_EVENTS = ("stream.reset", "stream.gap", "clock.changed", "subjects.changed", "mission.phase")
STREAM_READ_TIMEOUT_S = 15.0  # the node sends a heartbeat every 10 s
MAX_EVENT_BYTES = 64 * 1024


class Watcher:
    def __init__(self, api: NodeApi, camera: CameraConfig, context: NodeContext, health: Health,
                 stop: threading.Event, stabilised: str = "none", tilt: GimbalTiltConfig | None = None) -> None:
        self.api, self.cfg, self.context, self.health, self.stop = api, camera, context, health, stop
        # What the gimbal, as this service keeps it, holds against the horizon (config.gimbal_stabilisation): the
        # node's declaration of the camera must say the same, or it turns every bearing in the wrong frame.
        self.stabilised = stabilised
        # gimbal.tilt when the gimbal's pitch follows the node (None: one fixed pitch). The node must declare the
        # same (`mount.tilt`), with a range this drone's own bounds allow: see _tilt_problem.
        self.tilt = tilt if tilt is not None and tilt.dynamic else None
        self.camera_id = camera.camera_id
        self._wait = 0.0
        self._failure = ""  # the readiness reason of the last failed refresh

    def refresh(self) -> bool:
        try:
            picture = self.api.picture()
            cameras = self.api.cameras()
        except NodeError as error:
            p = error.problem
            if p.status == 401 and self.api.refresh_token():
                self.health.count("token-reloaded")
            reason = self._reason(p.code)
            if self._failure and self._failure != reason:
                self.health.recover(self._failure)  # one reason for the current failure, not every past one
            self._failure = reason
            self.health.degrade(reason, p.detail)
            return False
        if self._failure:
            self.health.recover(self._failure)
            self._failure = ""
        self.health.recover("starting:node")
        camera = None
        declared = next((c for c in cameras if c.get("id") == self.camera_id), None)
        if declared is None:
            self.health.degrade("camera-not-declared", f"{self.camera_id} not in GET /api/v2/self/cameras")
        else:
            self.health.recover("camera-not-declared")
            try:
                camera = self._camera_model(declared)
            except (KeyError, TypeError, ValueError, MappingError) as error:
                self.health.degrade("camera-declaration-invalid", str(error))
            else:
                self.health.recover("camera-declaration-invalid")
        mount = declared.get("mount") if isinstance(declared, dict) else None
        self.context.camera_attitude_ok = isinstance(mount, dict) and mount.get("yaw_source") == "measured"
        self.context.set(camera, mission_subjects(picture))
        self.context.refresh.clear()
        return True

    @staticmethod
    def _reason(code: str) -> str:
        return "node-unreachable" if code == "no-answer" else f"node:{code_key(code)}"

    def _camera_model(self, declared: dict[str, Any]) -> CameraModel | None:
        """The pixel -> angle model, or None while the node's declared mount disagrees with the fitted
        one: the node turns our image angles into a ray with *its* mount (an app cannot assert one), so
        a front camera declared as looking down would put every bearing in the wrong direction."""
        mount = declared["mount"]
        m = self.cfg.mount
        off = max(abs((float(mount[k]) - getattr(m, k) + 180.0) % 360.0 - 180.0)
                  for k in ("roll_deg", "pitch_deg", "yaw_deg"))
        if off > m.tolerance_deg:
            self.health.degrade("camera-mount-mismatch", f"node declares {self.camera_id} as roll/pitch/yaw "
                                f"{mount['roll_deg']}/{mount['pitch_deg']}/{mount['yaw_deg']} deg, config says "
                                f"{m.roll_deg}/{m.pitch_deg}/{m.yaw_deg}")
            return None
        self.health.recover("camera-mount-mismatch")
        # The node turns the angles with the airframe's whole attitude for a fixed camera and with its heading alone
        # for one it declares `stabilised: pitch_roll` (absent: fixed, also on a node that does not know the field).
        # In the other frame the pad's ground point moves by metres per degree of the drone's pitch (flight of
        # 2026-12-17: a camera in follow declared fixed, the standoff froze 33 times). So no bearing then.
        told = mount.get("stabilised", "none")
        if told != self.stabilised:
            self.health.degrade("camera-stabilisation-mismatch", f"node declares {self.camera_id} as stabilised "
                                f"{told!r}, the gimbal as kept here gives {self.stabilised!r} (fpv: none, follow: "
                                "pitch_roll, lock: never matches)")
            return None
        self.health.recover("camera-stabilisation-mismatch")
        problem = self._tilt_problem(mount.get("tilt"))
        if problem is not None:
            self.health.degrade("camera-tilt-mismatch", f"{self.camera_id}: {problem}")
            return None
        self.health.recover("camera-tilt-mismatch")
        if self.cfg.intrinsics.source == "config":
            return CameraModel.from_config(self.camera_id, self.cfg.intrinsics)
        return CameraModel.from_api(declared)

    def _tilt_problem(self, told: Any) -> str | None:
        """Why no bearing may be published: the node and this service disagree on whether the camera tilts with
        the height, or on how far. One side tilting a camera the other believes fixed is a wrong bearing without
        an error (a node that does not know `mount.tilt` declares none: fixed)."""
        dynamic = isinstance(told, dict) and told.get("dynamic") is True
        if self.tilt is None:
            return ("the node declares its tilt dynamic (mount.tilt), gimbal.tilt.dynamic is off here"
                    if dynamic else None)
        if not dynamic:
            return None  # the node keeps one tilt: tilt.py takes the gimbal to gimbal.pitch_deg and states nothing
        low, high = told.get("max_deg"), told.get("min_deg")  # the node's are below the horizon, positive
        if not all(isinstance(v, int | float) and not isinstance(v, bool) for v in (low, high)):
            return "the node's mount.tilt states no min_deg and max_deg"
        if -float(low) < self.tilt.min_pitch_deg or -float(high) > self.tilt.max_pitch_deg:
            return (f"the node may ask for pitch {-float(low):g}..{-float(high):g} deg, gimbal.tilt allows "
                    f"{self.tilt.min_pitch_deg:g}..{self.tilt.max_pitch_deg:g}")
        return None

    def run_once(self) -> None:
        """Refresh if needed, then follow the stream until it ends; the worker loop calls this again."""
        if self.context.refresh.is_set() and not self.refresh():
            self._sleep(backoff(self._wait, 1.0))
            return
        try:
            for event in self.api.client.stream_events(last_event_id=self.api.client.last_event_id,
                                                       read_timeout_s=STREAM_READ_TIMEOUT_S):
                self._wait = 0.0
                self._handle(event)
                if self.stop.is_set():
                    return
                if self.context.refresh.is_set():
                    self.refresh()
        except v2.ApiError as error:
            p = to_problem(error, self.api.client.last_headers)
            log(LOG, logging.WARNING, "stream-refused", status=p.status, code=p.code)
            if p.status == 401 and self.api.refresh_token():
                self.health.count("token-reloaded")
            self._sleep(backoff(self._wait, p.retry_after_s or 2.0))
            return
        except (OSError, ValueError) as error:  # a dropped connection or a malformed event line
            log(LOG, logging.INFO, "stream-ended", error=str(error))
        self._sleep(backoff(self._wait, 1.0))

    def _handle(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind in REFRESH_EVENTS:
            self.context.refresh.set()
        if kind == "report.done":
            data = event.get("data") or {}
            self.health.count(f"done:{code_key(str(data.get('state', 'unknown')), REPORT_STATES)}")
        elif kind == "report.delivered":
            self.health.count("delivered")

    def _sleep(self, seconds: float) -> None:
        self._wait = seconds
        self.stop.wait(seconds)
