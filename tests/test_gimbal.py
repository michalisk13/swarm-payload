"""The service's gimbal keeper against the scripted A8 mini of test_siyi.py (a real UDP socket and the real
frame codec), on a controlled clock: start-up, an unreachable camera, the recentring after a mode change,
the periodic re-check, a reopened camera stream, and the gate that keeps unconfirmed sightings from the
node."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import pytest
from conftest import FakeClock, make_config
from test_siyi import FakeCamera, Gimbal, Handler, camera_factory  # noqa: F401  (camera_factory is a fixture)

from swarm_payload import siyi
from swarm_payload.gimbal import GimbalKeeper, SightingGate
from swarm_payload.health import Health
from swarm_payload.model import Detection, Sighting
from swarm_payload.siyi import Frame
from swarm_payload.siyi_pointing import expected_pitch_deg

FOLLOW, FPV = 1, 2


class Rig:
    """A keeper stepped by hand. The keeper's waits advance the controlled clock; each request to the fake
    camera is a real datagram with a short real timeout."""

    def __init__(self, camera: FakeCamera, **gimbal: Any) -> None:
        self.clock = FakeClock()
        self.cfg = make_config(camera={"mount": {"pitch_deg": -40}}, gimbal={
            "mode": "fpv", "pitch_deg": -40, "host": "127.0.0.1", "port": camera.port, "bind": "127.0.0.1",
            "timeout_s": 0.1, "retries": 1, **gimbal}).gimbal
        assert self.cfg is not None
        self.health = Health(self.clock.seconds)
        self.stop = threading.Event()
        self.generation = 0
        self.airframe: tuple[float, float] | None = (0.0, 0.0)  # what the node answers: roll, pitch
        self.asked: list[float] = []  # how old the instant was when the node was asked for it
        self.keeper = GimbalKeeper(self.cfg, self.health, self.stop, self.clock, sleep=self.clock.advance,
                                   disturbed=lambda: self.generation, airframe=self._airframe)

    def _airframe(self, mono_ns: int) -> tuple[float, float] | None:
        self.asked.append((self.clock() - mono_ns) / 1e9)
        return self.airframe

    def reasons(self) -> dict[str, str]:
        reasons: dict[str, str] = self.health.snapshot()["reasons"]
        return reasons


def test_start_up_sets_the_mode_confirms_it_and_points_the_gimbal(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()  # as the unit was first read: follow mode, level
    camera = camera_factory(gimbal)
    rig = Rig(camera)
    assert rig.reasons() == {"starting:gimbal": ""}  # not ready before the first confirmation
    assert not rig.keeper.confirmed_at(rig.clock())
    assert rig.keeper.step() is True
    assert (gimbal.mode, gimbal.pitch, gimbal.yaw) == (FPV, -40.0, 0.0)
    assert rig.reasons() == {}
    status = rig.keeper.status()
    assert status["state"] == "confirmed" and status["mode"] == "fpv" and status["mode_changed"] is True
    assert status["pitch_wanted_deg"] == -40 and status["pitch_read_deg"] == -40.0 and status["error"] is None
    # One mode command (it gets no reply, so it is not resent) and its read-back; one angle command.
    assert len(camera.sent(siyi.CMD_FUNCTION)) == 1 and len(camera.sent(siyi.CMD_SET_ANGLES)) == 1
    assert camera.sent(siyi.CMD_GIMBAL_MODE)
    assert rig.keeper.confirmed_at(rig.clock())


def test_the_read_back_carries_the_time_it_was_read_and_the_audit_its_age(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    from swarm_payload.app import gimbal_audit  # noqa: PLC0415

    camera = camera_factory(Gimbal())
    rig = Rig(camera)
    assert gimbal_audit(rig.keeper.status(), -40.0, rig.clock())["read_age_ms"] is None  # nothing read yet
    rig.keeper.step()
    read_ns = rig.keeper.status()["read_mono_ns"]
    assert read_ns <= rig.clock() and rig.clock() - read_ns < 5 * 10**9
    rig.clock.advance(2.5)
    audit = gimbal_audit(rig.keeper.status(), -40.0, rig.clock())
    assert audit["read_mono_ns"] == read_ns and audit["configured_pitch_deg"] == -40.0
    assert audit["read_age_ms"] == round((rig.clock() - read_ns) / 1e6, 1) and audit["read_age_ms"] >= 2500.0


def test_the_angle_is_sent_only_after_the_gimbal_has_stopped_recentring(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    """Measured on the A8 mini: a mode change recentres the gimbal, and an angle sent meanwhile is overridden
    (the scripted gimbal ignores it, as the real one did). A keeper that did not wait would end at 0."""
    gimbal = Gimbal()
    gimbal.pitch = -40.0  # it was pointed, in another mode
    camera = camera_factory(gimbal)
    rig = Rig(camera)
    rig.keeper.step()
    assert (gimbal.mode, gimbal.pitch) == (FPV, -40.0)
    angles = [i for i, f in enumerate(camera.requests) if f.cmd == siyi.CMD_SET_ANGLES]
    attitude_reads_before = [f for f in camera.requests[:angles[0]] if f.cmd == siyi.CMD_ATTITUDE]
    assert len(angles) == 1 and len(attitude_reads_before) >= 4 + 3  # the recentring, then three still reads
    assert rig.keeper.status()["state"] == "confirmed"


def test_in_fpv_a_tilted_airframe_does_not_fail_the_start_and_the_reading_is_recorded_unjudged(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    gimbal.tilt = -4.5  # the drone on its gear, nose-down: the camera reports the command plus that
    camera = camera_factory(gimbal)
    rig = Rig(camera)
    rig.keeper.step()
    status = rig.keeper.status()
    assert status["state"] == "confirmed" and status["pitch_judged"] is False
    assert status["pitch_read_deg"] == -44.5 and rig.reasons() == {}


def test_in_follow_the_read_back_is_judged_and_a_gimbal_that_does_not_move_is_not_confirmed(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    gimbal.tilt = 10.0  # reads 10 degrees off whatever is commanded: in follow that is a fault
    camera = camera_factory(gimbal)
    rig = Rig(camera, mode="follow")
    rig.keeper.step()
    assert rig.keeper.status()["state"] == "starting" and not rig.keeper.confirmed_at(rig.clock())
    assert "gimbal not within 2 deg" in rig.reasons()["gimbal"]


def test_an_unreachable_gimbal_keeps_the_service_not_ready_and_is_retried_with_backoff(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    reachable = False

    def handler(frame: Frame, index: int) -> list[bytes]:
        return gimbal(frame, index) if reachable else []

    camera = camera_factory(handler)
    rig = Rig(camera)
    assert rig.keeper.step() is True
    reasons = rig.reasons()
    assert set(reasons) == {"starting:gimbal", "gimbal"} and "SiyiNoReply" in reasons["gimbal"]
    assert rig.health.counters["gimbal-failed"] == 1 and rig.keeper.status()["state"] == "starting"
    sent = len(camera.requests)
    assert sent == 2  # one request, tried twice (retries: 1): bounded
    # Before the backoff has passed nothing is sent; then 1 s, then 2 s.
    assert rig.keeper.step() is False and len(camera.requests) == sent
    rig.clock.advance(1.01)
    assert rig.keeper.step() is True and rig.health.counters["gimbal-failed"] == 2
    rig.clock.advance(1.5)
    assert rig.keeper.step() is False
    # The camera comes up: the next attempt confirms and readiness recovers, without a restart.
    reachable = True
    rig.clock.advance(0.6)
    assert rig.keeper.step() is True
    assert rig.reasons() == {} and (gimbal.mode, gimbal.pitch) == (FPV, -40.0)
    assert rig.keeper.status()["state"] == "confirmed"


def test_a_mode_that_does_not_read_back_is_not_confirmed(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    gimbal.mode_works = False
    camera = camera_factory(gimbal)
    rig = Rig(camera, settle_s=2)
    started = rig.clock.seconds()
    rig.keeper.step()
    assert "gimbal mode is follow, not fpv" in rig.reasons()["gimbal"]
    assert camera.sent(siyi.CMD_SET_ANGLES) == []  # no angle into a gimbal in the wrong mode
    assert 2.0 <= rig.clock.seconds() - started <= 2.5  # the wait is the configured bound, on the keeper's clock


def test_the_recheck_only_reads_and_a_lost_mode_is_set_again(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    camera = camera_factory(gimbal)
    rig = Rig(camera, recheck_s=30)
    rig.keeper.step()
    writes = len(camera.sent(siyi.CMD_FUNCTION)) + len(camera.sent(siyi.CMD_SET_ANGLES))
    assert rig.keeper.step() is False  # nothing due
    rig.clock.advance(30.1)
    assert rig.keeper.step() is True
    assert rig.health.counters["gimbal-rechecks"] == 1 and rig.reasons() == {}
    assert len(camera.sent(siyi.CMD_FUNCTION)) + len(camera.sent(siyi.CMD_SET_ANGLES)) == writes
    # Someone (SIYI's app, a power cycle) put the gimbal back in follow, level.
    gimbal.mode, gimbal.pitch = FOLLOW, 0.0
    rig.clock.advance(30.1)
    rig.keeper.step()
    assert "gimbal mode is follow, not fpv" in rig.reasons()["gimbal"]
    assert rig.keeper.status()["state"] == "unconfirmed" and not rig.keeper.confirmed_at(rig.clock())
    rig.keeper.step()  # due at once
    assert rig.reasons() == {} and (gimbal.mode, gimbal.pitch) == (FPV, -40.0)
    assert rig.health.counters["gimbal-mode-lost"] == 1 and rig.health.counters["gimbal-pointed"] == 2


def test_a_gimbal_that_stops_answering_the_recheck_closes_the_gate(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    reachable = True
    camera = camera_factory(lambda frame, index: gimbal(frame, index) if reachable else [])
    rig = Rig(camera)
    rig.keeper.step()
    reachable = False
    rig.clock.advance(30.1)
    rig.keeper.step()
    assert set(rig.reasons()) == {"gimbal"} and rig.keeper.status()["state"] == "unconfirmed"
    assert not rig.keeper.confirmed_at(rig.clock())


def test_recheck_zero_never_rechecks(camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    camera = camera_factory(Gimbal())
    rig = Rig(camera, recheck_s=0)
    rig.keeper.step()
    requests = len(camera.requests)
    rig.clock.advance(86400)
    assert rig.keeper.step() is False and len(camera.requests) == requests


def test_a_reopened_camera_stream_has_the_gimbal_pointed_again(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    """A stream that had to be reopened may be a camera that lost power, and whether it keeps its mode and
    angle over that is not known: the keeper stops vouching and points it again."""
    gimbal = Gimbal()
    camera = camera_factory(gimbal)
    rig = Rig(camera)
    rig.keeper.step()
    gimbal.pitch = 0.0  # the camera came back level, still in fpv
    rig.generation += 1
    rig.keeper.step()
    assert gimbal.pitch == -40.0 and rig.reasons() == {}
    assert len(camera.sent(siyi.CMD_FUNCTION)) == 1  # already in fpv: no second mode command
    assert len(camera.sent(siyi.CMD_SET_ANGLES)) == 2


def test_a_stop_during_the_procedure_abandons_it_at_the_next_wait(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    gimbal.mode_works = False  # the read-back never matches: the keeper would wait out settle_s
    camera = camera_factory(gimbal)
    rig = Rig(camera, settle_s=15)
    rig.stop.set()
    assert rig.keeper.step() is False
    assert rig.clock.seconds() - 1000.0 < 1.0 and rig.health.counters["gimbal-failed"] == 0
    rig.keeper.close()


# -- the angle against the airframe's own tilt ------------------------------------------------------------


@pytest.mark.parametrize(("camera", "roll", "pitch", "expected"), [
    (-40, 0, 0, -40.0), (-40, 0, -4.5, -44.5), (-40, 0, 10, -30.0),  # nose down: the camera reads further down
    (-40, 10, 0, -39.3), (-40, -10, 0, -39.3), (0, 30, 0, 0.0), (-90, 0, 10, -80.0)])
def test_the_expected_reading_follows_the_airframe(camera: float, roll: float, pitch: float, expected: float) -> None:
    assert expected_pitch_deg(camera, roll, pitch) == pytest.approx(expected, abs=0.05)


def test_a_tilting_drone_is_no_angle_fault(camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    rig = Rig(camera_factory(gimbal), angle_check="enforce")
    gimbal.tilt, rig.airframe = -4.5, (0.0, -4.5)  # as on its gear
    rig.keeper.step()
    for tilt in (-15.0, 12.0, 0.0):
        gimbal.tilt, rig.airframe = tilt, (0.0, tilt)
        rig.clock.advance(30.1)
        rig.keeper.step()
        status = rig.keeper.status()
        assert (status["angle"], status["angle_expected_deg"]) == ("ok", -40 + tilt)
    assert rig.reasons() == {} and rig.health.counters["gimbal-rechecks"] == 3
    assert min(rig.asked) >= 0.4  # the node interpolates between samples: it is asked about the past only


def test_a_camera_moved_without_a_mode_change_is_not_vouched_for_and_is_pointed_again(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    camera = camera_factory(gimbal)
    rig = Rig(camera, angle_check="enforce")
    rig.keeper.step()
    gimbal.pitch = -20.0  # the flight controller's mount driver or the pilot's RC: still fpv
    rig.clock.advance(30.1)
    rig.keeper.step()
    assert "reads pitch -20.0 deg, -40.0 expected" in rig.reasons()["gimbal"]
    assert not rig.keeper.confirmed_at(rig.clock())
    rig.keeper.step()
    assert gimbal.pitch == -40.0 and rig.reasons() == {} and rig.keeper.status()["angle"] == "ok"


def test_a_camera_held_away_by_another_controller_stays_unconfirmed(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    rig = Rig(camera_factory(gimbal), angle_check="enforce")
    gimbal.tilt = 20.0  # whatever is commanded, it ends 20 degrees away, with a level airframe
    rig.keeper.step()
    assert set(rig.reasons()) == {"starting:gimbal", "gimbal"} and not rig.keeper.confirmed_at(rig.clock())


def test_a_camera_pushed_level_after_power_up_is_pointed_again_within_seconds(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    """Drone 1, 2026-12-16: the angle was taken and read back, then the camera stood near level (it had been
    pushed by hand) and `warn` only reported it. With the shipped settings (`warn`, 30 s)."""
    gimbal = Gimbal()
    rig = Rig(camera_factory(gimbal), recheck_s=30)
    rig.keeper.step()
    assert rig.keeper.status()["state"] == "confirmed"
    gimbal.pitch = 0.0
    rig.clock.advance(5.1)
    rig.keeper.step()
    assert "reads pitch +0.0 deg, -40.0 expected" in rig.reasons()["gimbal"]
    assert not rig.keeper.confirmed_at(rig.clock())  # no bearings from a camera at another angle
    rig.keeper.step()
    assert gimbal.pitch == -40.0 and rig.reasons() == {} and rig.keeper.status()["angle"] == "ok"
    assert rig.health.counters["gimbal-angle-repointed"] == 1


def test_the_rechecks_slow_down_once_the_angle_has_held(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    rig = Rig(camera_factory(Gimbal()), recheck_s=30)
    rig.keeper.step()
    for _ in range(12):
        rig.clock.advance(5.1)
        assert rig.keeper.step() is True
    rig.clock.advance(5.1)
    assert rig.keeper.step() is False
    rig.clock.advance(25)
    assert rig.keeper.step() is True


def test_warn_points_again_a_bounded_number_of_times_then_only_reports(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    camera = camera_factory(gimbal)
    rig = Rig(camera)  # the default
    rig.keeper.step()
    gimbal.tilt = 20.0  # it reads 20 degrees off whatever is commanded: a wrong airframe angle, say
    for _ in range(20):
        rig.clock.advance(30.1)
        rig.keeper.step()
    status = rig.keeper.status()
    assert (status["angle"], status["angle_read_deg"], status["angle_expected_deg"]) == ("off", -20.0, -40.0)
    assert status["state"] == "confirmed" and rig.reasons() == {} and rig.keeper.confirmed_at(rig.clock())
    assert rig.health.counters["gimbal-angle-repointed"] == 3 and len(camera.sent(siyi.CMD_SET_ANGLES)) == 4


def test_one_odd_reading_is_no_verdict(camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    rig = Rig(camera_factory(gimbal), angle_check="enforce")
    rig.keeper.step()
    gimbal.tilt = 20.0
    answers = iter([(0.0, 0.0)])

    def airframe(_: int) -> tuple[float, float]:
        answer = next(answers, (0.0, 20.0))  # the second reading agrees with the airframe again
        return answer

    rig.keeper._airframe = airframe
    rig.clock.advance(30.1)
    rig.keeper.step()
    assert rig.keeper.status()["angle"] == "ok" and rig.reasons() == {}


@pytest.mark.parametrize("airframe", [None, (25.0, 0.0)])
def test_an_angle_that_cannot_be_judged_does_not_stop_the_detection(
        airframe: tuple[float, float] | None,
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    rig = Rig(camera_factory(gimbal), angle_check="enforce")
    rig.airframe = airframe  # no attitude from the node, or banked further than is judged
    rig.keeper.step()
    assert rig.keeper.status()["angle"] == "unjudged" and rig.reasons() == {}
    assert rig.keeper.confirmed_at(rig.clock())


# -- the gate ------------------------------------------------------------------------------------------


class Sink:
    def __init__(self) -> None:
        self.offered: list[Sighting] = []

    def offer(self, s: Sighting) -> None:
        self.offered.append(s)


def sighting(capture_ns: int) -> Sighting:
    return Sighting("red", Detection("red", 0.9, 10, 10, 50, 50), capture_ns, capture_ns + 1, "arrival", 640, 480)


def test_sightings_captured_before_the_gimbal_was_confirmed_never_reach_the_publisher(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    camera = camera_factory(gimbal)
    rig = Rig(camera)
    sink = Sink()
    gate = SightingGate(sink, rig.keeper, rig.health)
    before = rig.clock()
    gate.offer(sighting(before))
    assert sink.offered == [] and rig.health.counters["dropped:gimbal-unconfirmed"] == 1
    rig.keeper.step()
    # A frame captured while the gimbal was still moving arrives after the confirmation: still dropped.
    gate.offer(sighting(before))
    assert sink.offered == [] and rig.health.counters["dropped:gimbal-unconfirmed"] == 2
    rig.clock.advance(0.5)
    gate.offer(sighting(rig.clock()))
    assert len(sink.offered) == 1
    # The mode is lost: the gate closes until the gimbal is pointed again.
    gimbal.mode = FOLLOW
    rig.clock.advance(30.1)
    rig.keeper.step()
    gate.offer(sighting(rig.clock()))
    assert len(sink.offered) == 1 and rig.health.counters["dropped:gimbal-unconfirmed"] == 3
