"""`gimbal.confirm_yaw` (2026-12-21): in follow a new pitch is confirmed on its pitch alone.

Flight r000275 (drone 1, 2026-12-21): the node asked for -33.9 instead of -35 while the drone turned at about 28 deg/s;
the keeper closed the gate and waited until pitch AND yaw read back within 2 deg, and in follow the A8's yaw trails
the drone's turn, so the target stream was silent for about 4.5 s under a lock. The gimbal here is test_siyi.py's
scripted A8 mini (a real UDP socket, the real codec) with a yaw that trails each command; the clock is the test's.

What the trailing yaw stands for: a 15 deg lag closing at 3 deg/s comes within 2 deg after 4.3 s, the order of the
~5 s seen in r000275 (log timestamps, not a measured yaw rate: ASSUMED shape). The A8's pitch response is not measured
either: the runs use a pitch that starts 0.1 s after the command (ASSUMED) and then jumps, or slews at 30 deg/s
(ASSUMED); a response slower than one read-back interval (POLL_S, 0.2 s) is not modelled.
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from typing import Any

import pytest
from conftest import make_config
from test_gimbal import Rig, Sink, sighting
from test_siyi import FakeCamera, Gimbal, Handler, camera_factory, reply  # noqa: F401  (camera_factory: a fixture)
from test_tilt import DYNAMIC, MOUNT, rig_for

from swarm_payload import siyi
from swarm_payload.config import ConfigError
from swarm_payload.gimbal import SightingGate
from swarm_payload.siyi import Frame

FPS = 25
PERIOD_NS = 1_000_000_000 // FPS


class TrailingYaw(Gimbal):
    """After each angle command the reported yaw starts `lag_deg` off the commanded one and closes at `rate_dps` on
    the test's clock (in follow the gimbal's yaw follows the airframe's heading with a lag). The reported pitch stays
    the old one for `pitch_delay_s`, then moves to the commanded one at `slew_dps` (0: at once), its rate reported."""

    def __init__(self, lag_deg: float = 15.0, rate_dps: float = 3.0, pitch_delay_s: float = 0.1,
                 slew_dps: float = 0.0) -> None:
        super().__init__()
        self.mode = 1  # follow already: no recentring
        self.lag_deg, self.rate_dps, self.pitch_delay_s, self.slew_dps = lag_deg, rate_dps, pitch_delay_s, slew_dps
        self.clock: Callable[[], int] | None = None
        self.since_ns: int | None = None
        self.old_pitch = self.new_pitch = 0.0
        self.pitch_rate = 0.0

    def __call__(self, frame: Frame, index: int) -> list[bytes]:
        if frame.cmd == siyi.CMD_SET_ANGLES and self.clock is not None:
            self.old_pitch = self.pitch
            out = super().__call__(frame, index)
            self.new_pitch, self.since_ns = self.pitch, self.clock()
            self.pitch = self.old_pitch
            return out
        if frame.cmd == siyi.CMD_ATTITUDE and self.clock is not None and self.since_ns is not None:
            elapsed = (self.clock() - self.since_ns) / 1e9
            self.yaw = max(0.0, self.lag_deg - self.rate_dps * elapsed)
            moving_s = elapsed - self.pitch_delay_s
            step = self.new_pitch - self.old_pitch
            if moving_s < 0:
                self.pitch, self.pitch_rate = self.old_pitch, 0.0
            elif self.slew_dps <= 0 or moving_s * self.slew_dps >= abs(step):
                self.pitch, self.pitch_rate = self.new_pitch, 0.0
            else:
                direction = 1.0 if step > 0 else -1.0
                self.pitch = self.old_pitch + direction * self.slew_dps * moving_s
                self.pitch_rate = direction * self.slew_dps
            reading = struct.pack("<6h", round(self.yaw * 10), round((self.pitch + self.tilt) * 10), 0, 0,
                                  round(self.pitch_rate * 10), 0)
            return [reply(frame.cmd, reading)]
        return super().__call__(frame, index)


def started(make: Callable[[Handler], FakeCamera], **gimbal: Any) -> tuple[Rig, TrailingYaw, SightingGate, Sink]:
    """A dynamic-tilt keeper in follow, confirmed at its start pitch (-35), with its sighting gate."""
    yaw = TrailingYaw(**{k: gimbal.pop(k) for k in ("lag_deg", "rate_dps", "pitch_delay_s", "slew_dps")
                         if k in gimbal})
    camera = make(yaw)
    rig = rig_for(camera, **gimbal)
    yaw.clock = rig.clock
    sink = Sink()
    gate = SightingGate(sink, rig.keeper, rig.health, rig.keeper.stamp)
    rig.keeper.request_pitch(-35.0)  # the node declares a dynamic tilt (pitches stated)
    rig.keeper.step()
    assert rig.keeper.status()["state"] == "confirmed"
    rig.clock.advance(1.0)
    return rig, yaw, gate, sink


def frames_through(rig: Rig, gate: SightingGate, from_ns: int, seconds: float) -> int:
    """Sightings captured every camera period from `from_ns` for `seconds`, offered once the clock is past them:
    the number the gate dropped as captured while the gimbal was not confirmed."""
    before = rig.health.counters.get("dropped:gimbal-unconfirmed", 0)
    end = from_ns + int(seconds * 1e9)
    if rig.clock() < end:
        rig.clock.advance((end - rig.clock()) / 1e9)
    for k in range(int(seconds * FPS)):
        gate.offer(sighting(from_ns + k * PERIOD_NS))
    return int(rig.health.counters.get("dropped:gimbal-unconfirmed", 0) - before)


# --- configuration -------------------------------------------------------------------------------------------------


def test_follow_ignores_the_yaw_by_default_and_every_other_mode_judges_it() -> None:
    follow = make_config(camera=MOUNT, gimbal=DYNAMIC).gimbal
    lock = make_config(camera=MOUNT, gimbal={"mode": "lock", "pitch_deg": -35}).gimbal
    fpv = make_config(camera=MOUNT, gimbal={"mode": "fpv", "pitch_deg": -35}).gimbal
    judged = make_config(camera=MOUNT, gimbal={**DYNAMIC, "confirm_yaw": "judge"}).gimbal
    assert follow is not None and follow.confirm_yaw == "ignore"
    assert lock is not None and lock.confirm_yaw == "judge"
    assert fpv is not None and fpv.confirm_yaw == "judge"
    assert judged is not None and judged.confirm_yaw == "judge"  # the old behaviour stays one line away


@pytest.mark.parametrize(("gimbal", "match"), [
    ({"mode": "lock", "pitch_deg": -35, "confirm_yaw": "ignore"}, "ignore needs mode follow, not lock"),
    ({"mode": "fpv", "pitch_deg": -35, "confirm_yaw": "ignore"}, "ignore needs mode follow, not fpv"),
    ({**DYNAMIC, "confirm_yaw": "pitch"}, "must be one of judge, ignore"),
])
def test_ignoring_the_yaw_outside_follow_is_refused_at_start(gimbal: dict[str, Any], match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        make_config(camera=MOUNT, gimbal=gimbal)


# --- the keeper --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("step_to", "slew_dps"), [(-33.9, 0.0), (-50.0, 30.0)])
def test_in_follow_a_new_pitch_is_confirmed_on_its_pitch_while_the_yaw_still_trails_the_turn(
        camera_factory: Callable[[Handler], FakeCamera], step_to: float, slew_dps: float) -> None:  # noqa: F811
    """-33.9: r000275's step (1.1 deg, under the 2 deg tolerance: the old pitch would already pass, so the reading
    must be one taken after the gimbal has moved). -50: a 15 deg step that slews for 0.5 s (ASSUMED rate)."""
    rig, _, gate, sink = started(camera_factory, slew_dps=slew_dps)
    asked = rig.clock()
    assert rig.keeper.request_pitch(step_to) is True
    rig.keeper.step()
    status = rig.keeper.status()
    assert status["state"] == "confirmed" and status["yaw_judged"] is False and rig.reasons() == {}
    assert status["retarget_confirm_s"] < 1.5
    assert status["yaw_read_deg"] > 2.0  # still trailing when the pitch was confirmed: read and kept, not waited for
    assert status["pitch_measured_deg"] == pytest.approx(step_to)  # the new pitch, read back after the move
    dropped = frames_through(rig, gate, asked, 2.0)
    assert 0 < dropped <= int(1.5 * FPS)  # bounded by the pitch's own arrival, not by the turn
    published = [s.camera_pitch_deg for s in sink.offered[-(2 * FPS - dropped):]]
    assert len(published) == 2 * FPS - dropped and published == [pytest.approx(step_to)] * len(published)


def test_judge_still_waits_for_the_yaw(camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    """The behaviour before 2026-12-21, kept for `confirm_yaw: judge`: the hold lasts until the yaw comes in."""
    rig, _, gate, _ = started(camera_factory, confirm_yaw="judge")
    asked = rig.clock()
    rig.keeper.request_pitch(-33.9)
    rig.keeper.step()
    status = rig.keeper.status()
    assert status["state"] == "confirmed" and status["yaw_judged"] is True
    assert 4.0 <= status["retarget_confirm_s"] <= 5.0  # 15 deg closing at 3 deg/s: within 2 deg after 4.3 s
    assert abs(status["yaw_read_deg"]) <= 2.0
    assert frames_through(rig, gate, asked, 5.0) >= 4 * FPS


@pytest.mark.parametrize("confirm_yaw", ["ignore", "judge"])
def test_a_pitch_that_never_arrives_is_still_not_confirmed(
        camera_factory: Callable[[Handler], FakeCamera], confirm_yaw: str) -> None:  # noqa: F811
    rig, yaw, gate, sink = started(camera_factory, confirm_yaw=confirm_yaw, lag_deg=0.0)
    yaw.tilt = 8.0  # from now on the gimbal reads 8 deg off whatever pitch is commanded
    asked = rig.clock()
    rig.keeper.request_pitch(-33.9)
    rig.keeper.step()
    status = rig.keeper.status()
    assert status["state"] == "unconfirmed" and not rig.keeper.confirmed_at(rig.clock())
    assert rig.health.counters["gimbal-failed"] == 1
    assert "gimbal not within 2 deg of" in rig.reasons()["gimbal"] and "pitch -33.9" in rig.reasons()["gimbal"]
    assert rig.keeper.stamp(rig.clock()) == (False, None)
    offered = len(sink.offered)
    assert frames_through(rig, gate, asked, 2.0) == 2 * FPS and len(sink.offered) == offered  # nothing published


def test_the_start_in_follow_does_not_wait_for_the_yaw_either(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    yaw = TrailingYaw()
    camera = camera_factory(yaw)
    rig = rig_for(camera)
    yaw.clock = rig.clock
    t0 = rig.clock()
    rig.keeper.step()
    status = rig.keeper.status()
    assert status["state"] == "confirmed" and status["yaw_judged"] is False
    assert status["retarget_confirm_s"] is None  # the start is no retarget
    assert (rig.clock() - t0) / 1e9 < 1.0


def test_a_reading_in_tolerance_while_the_pitch_still_turns_does_not_confirm() -> None:
    """set_pitch with the yaw ignored, on scripted read-backs: the first is taken one read-back interval after the
    command, and one within the tolerance but turning faster than PITCH_MOVING_DPS is passed over."""
    from swarm_payload.siyi import Attitude, GimbalAngles  # noqa: PLC0415
    from swarm_payload.siyi_pointing import PITCH_MOVING_DPS, POLL_S, set_pitch  # noqa: PLC0415

    now = [0.0]
    readings = iter([Attitude(9.0, -35.0, 0.0, 28.0, 0.0, 0.0),  # "before": the old pitch
                     Attitude(9.0, -34.5, 0.0, 28.0, PITCH_MOVING_DPS + 5, 0.0),  # in tolerance, still turning
                     Attitude(9.0, -33.9, 0.0, 28.0, 0.0, 0.0)])
    reads: list[float] = []

    class Client:
        def attitude(self) -> Attitude:
            reads.append(now[0])
            return next(readings)

        def set_angles(self, yaw: float, pitch: float) -> GimbalAngles:
            return GimbalAngles(0.0, -35.0, 0.0)

    def sleep(seconds: float) -> None:
        now[0] += seconds

    after = set_pitch(Client(), 0.0, -33.9, tolerance_deg=2.0, settle_s=5.0, clock=lambda: now[0], sleep=sleep,
                      judge_yaw=False)  # type: ignore[arg-type]
    assert after.pitch_deg == -33.9 and after.yaw_deg == 9.0
    assert reads == [0.0, pytest.approx(POLL_S), pytest.approx(2 * POLL_S)]


def test_how_long_each_hold_lasts_is_reported(camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    """Not an assertion of a target: prints the holds of this model for the report (pytest -s)."""
    for confirm_yaw in ("ignore", "judge"):
        rig, _, gate, _ = started(camera_factory, confirm_yaw=confirm_yaw)
        asked = rig.clock()
        rig.keeper.request_pitch(-33.9)
        rig.keeper.step()
        print(f"HOLD confirm_yaw={confirm_yaw} retarget_confirm_s={rig.keeper.status()['retarget_confirm_s']} "
              f"dropped={frames_through(rig, gate, asked, 6.0)}")
