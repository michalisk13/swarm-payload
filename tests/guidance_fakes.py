"""The contract's schema and the node's messages, for the guidance tests.

`guidance-v1.schema.json` is a byte-for-byte copy of swarm-orchestrator's swarm/guidance/guidance-v1.schema.json
at release/2026-12-14, commit 83ed5b730be39bd311047d1be8d145aecf413d31 (stream 1.1, contract draft 0.6). Do not
edit it: copy it again when the contract changes.

One addition since (2026-12-18, the node's branch george/dynamic-camera-tilt-2026-12-18): `measurement.camera_pitch_deg`
and its definition, put in by hand so that the rest stays the 1.1 copy the constants here are pinned to. Copy the
node's file whole when the app moves to its stream version.
"""

from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import jsonschema

from swarm_payload.model import Detection, Frame

SCHEMA_PATH = Path(__file__).with_name("guidance-v1.schema.json")
LIMITS = {"min_rate_hz": 10, "max_rate_hz": 30, "stale_after_ms": 500, "lost_after_ms": 3000,
          "max_frame_age_ms": 100, "max_capture_sigma_us": 2000}
SUBJECTS = {"red": "red", "blue": "blue"}


@lru_cache(maxsize=1)
def _validator() -> Any:
    return jsonschema.Draft202012Validator(json.loads(SCHEMA_PATH.read_text()))


def contract() -> dict[str, Any]:
    block: dict[str, Any] = json.loads(SCHEMA_PATH.read_text())["x-swarm-contract"]
    return block


def valid(message: dict[str, Any], sender: str) -> dict[str, Any]:
    """The message, checked against the contract: its schema and that `sender` ("app", "node") may send it."""
    errors = [f"{list(e.absolute_path)}: {e.message}" for e in _validator().iter_errors(message)]
    assert not errors, f"{message}: {errors}"
    assert message["type"] in contract()["app_to_node" if sender == "app" else "node_to_app"]
    assert len(json.dumps(message).encode()) <= contract()["max_message_bytes"]
    return message


def welcome(**extra: Any) -> dict[str, Any]:
    return {"type": "welcome", "session_id": "s1", "client_id": "payload", "sysid": 1, "state": "idle",
            "version": "1.1", "api_version": "2.0.0-beta.2",
            "camera": {"id": "front", "mount": {"pitch_deg": -40}, "intrinsics": {"hfov_deg": 90.0, "vfov_deg": 60.0}},
            "limits": dict(LIMITS), **extra}


def acquire(request_id: str = "req-1", labels: tuple[str, ...] = ("red",), expires_ms: int = 5000,
            **extra: Any) -> dict[str, Any]:
    return {"type": "acquire", "request_id": request_id, "task": "target_servo", "labels": list(labels),
            "subject": {"kind": "landing_pad.v1", "id": labels[0]}, "expires_ms": expires_ms, **extra}


def granted(track_id: str, lock_id: str = "L1", **extra: Any) -> dict[str, Any]:
    return {"type": "lock_granted", "lock_id": lock_id, "track_id": track_id, "task": "target_servo",
            "subject": {"kind": "landing_pad.v1", "id": "red"}, "params": {}, **extra}


def released(lock_id: str = "L1", reason: str = "task-ended") -> dict[str, Any]:
    return {"type": "lock_released", "lock_id": lock_id, "reason": reason}


def state(lock_id: str | None, name: str, reason: str | None = None, **extra: Any) -> dict[str, Any]:
    return {"type": "guidance_state", "lock_id": lock_id, "state": name, "task": "target_servo" if lock_id else None,
            "gate": "open" if name == "tracking" else "closed", "offset_m": None, "height_m": None, "rate_hz": 25.0,
            "accepted": 3, "dropped": {}, "reason": reason, **extra}


def pad(label: str = "red", x: float = 640, y: float = 360, confidence: float = 0.9, size: float = 80) -> Detection:
    """A detected target pad, centred on (x, y) of a 1280x720 frame."""
    return Detection(label, confidence, x - size / 2, y - size / 2, x + size / 2, y + size / 2)


def frame(seq: int = 1, age_ms: float = 20.0, now_ns: int | None = None, sigma_us: int | None = 500) -> Frame:
    now = time.monotonic_ns() if now_ns is None else now_ns
    return Frame(seq, now - int(age_ms * 1e6), now, "arrival", 1280, 720, None, 0, sigma_us)
