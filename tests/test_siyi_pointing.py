"""siyi_pointing.py called directly (the operator tool's use of it is tests/test_siyi.py, the service's is
tests/test_gimbal.py): what the procedure returns, and that nothing is read or sent for a bad request."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from test_siyi import FakeCamera, Gimbal, Handler, camera_factory, connect  # noqa: F401  (camera_factory: a fixture)

from swarm_payload import siyi
from swarm_payload.siyi_pointing import STILL_READS, GimbalNotConfirmed, point, set_pitch, wait_still


class Ticks:
    """A clock that the procedure's own waits advance."""

    def __init__(self) -> None:
        self.now = 100.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_point_returns_what_it_did_and_what_the_camera_read_back(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    gimbal.tilt = -4.5
    camera = camera_factory(gimbal)
    ticks, lines = Ticks(), []
    with connect(camera) as client:
        done = point(client, "fpv", -40.0, tolerance_deg=2.0, settle_s=5.0, clock=ticks.clock, sleep=ticks.sleep,
                     report=lines.append)
        assert (done.mode, done.mode_changed, done.pitch_deg) == ("fpv", True, -40.0)
        assert done.pitch_judged is False and done.settled is True and done.attitude.pitch_deg == -44.5
        assert [line.split()[0] for line in lines] == ["before", "sent", "before", "sent", "after", "note"]
        again = point(client, "fpv", -40.0, tolerance_deg=2.0, settle_s=5.0, clock=ticks.clock, sleep=ticks.sleep)
        assert again.mode_changed is False and len(camera.sent(siyi.CMD_FUNCTION)) == 1
        only_mode = point(client, "fpv", None, tolerance_deg=2.0, settle_s=5.0, clock=ticks.clock, sleep=ticks.sleep)
        assert only_mode.pitch_deg is None and len(camera.sent(siyi.CMD_SET_ANGLES)) == 2


def test_follow_and_lock_are_judged_against_the_tolerance(camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    camera = camera_factory(gimbal)
    ticks = Ticks()
    with connect(camera) as client:
        done = point(client, "lock", -30.0, tolerance_deg=2.0, settle_s=5.0, clock=ticks.clock, sleep=ticks.sleep)
        assert done.pitch_judged is True and gimbal.pitch == -30.0
        gimbal.tilt = 3.0
        with pytest.raises(GimbalNotConfirmed, match="not within 2 deg"):
            set_pitch(client, 0.0, -30.0, tolerance_deg=2.0, settle_s=1.0, clock=ticks.clock, sleep=ticks.sleep)


def test_a_gimbal_that_never_stops_moving_is_reported_as_not_settled_within_the_bound(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    gimbal = Gimbal()
    gimbal.recentring = 10_000
    camera = camera_factory(gimbal)
    ticks = Ticks()
    with connect(camera) as client:
        assert wait_still(client, ticks.clock() + 2.0, ticks.clock, ticks.sleep) is False
        assert 2.0 <= ticks.now - 100.0 <= 2.3
        gimbal.recentring = 0
        requests = len(camera.requests)
        assert wait_still(client, ticks.clock() + 2.0, ticks.clock, ticks.sleep) is True
        assert len(camera.requests) - requests == STILL_READS


def test_a_mode_or_angle_that_is_not_valid_reads_nothing_and_sends_nothing(
        camera_factory: Callable[[Handler], FakeCamera]) -> None:  # noqa: F811
    camera = camera_factory(Gimbal())
    ticks = Ticks()
    with connect(camera) as client:
        for mode, pitch in (("spin", -40.0), ("fpv", -120.0), ("fpv", float("nan"))):
            with pytest.raises(siyi.SiyiValueError):
                point(client, mode, pitch, tolerance_deg=2.0, settle_s=5.0, clock=ticks.clock, sleep=ticks.sleep)
    assert camera.requests == []
