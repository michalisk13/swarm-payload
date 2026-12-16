"""Setting the SIYI gimbal's mode and pitch: the one procedure, measured on the A8 mini.

Used by the operator tool (`siyi_cli set-mode`, `set-pitch`) and by the service (`gimbal.GimbalKeeper`),
so the two cannot drift apart. Standard library and `siyi.py` only, like the tool.

Select the mode (0x0C gets no reply), read it back (0x19), wait until the gimbal has stopped moving (a
mode change recentres it, and an angle sent meanwhile is overridden: it ends at 0), then send the angle.

What cannot be confirmed: in fpv the commanded pitch is against the airframe while the attitude the camera
reports is against the horizon, so the read-back equals the command only with the drone level. There the
angle is sent and the reading is returned, not judged (`Pointing.pitch_judged` is False).

Every wait is bounded by `settle_s` on the caller's monotonic clock; `report` receives the tool's progress
lines (the service passes none).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from . import siyi
from .siyi import Attitude, SiyiClient, SiyiError

STILL_RATE_DPS = 2.0  # below this on yaw and pitch, for STILL_READS reads in a row, the gimbal has stopped
STILL_READS = 3
POLL_S = 0.2

Clock = Callable[[], float]
Sleep = Callable[[float], None]
Report = Callable[[str], None]


class GimbalNotConfirmed(SiyiError):
    """The camera answered, but what it reads back is not what was asked for within the bounded wait."""


def attitude_line(att: Attitude) -> str:
    return (f"yaw {att.yaw_deg:+.1f} pitch {att.pitch_deg:+.1f} roll {att.roll_deg:+.1f} deg | "
            f"rates yaw {att.yaw_rate_dps:+.1f} pitch {att.pitch_rate_dps:+.1f} roll {att.roll_rate_dps:+.1f} deg/s")


def _quiet(_: str) -> None:
    return None


@dataclass(frozen=True)
class Pointing:
    """What `point()` did and what the camera read back afterwards."""

    mode: str
    mode_changed: bool
    pitch_deg: float | None  # the commanded pitch, or None when only the mode was asked for
    attitude: Attitude  # the last read-back
    pitch_judged: bool  # False in fpv: the reading is against the horizon, the command against the airframe
    settled: bool  # the gimbal was seen still (STILL_READS reads in a row) before the last read-back


def expected_pitch_deg(camera_pitch_deg: float, roll_deg: float, pitch_deg: float) -> float:
    """What a camera fixed to the airframe (fpv, yaw 0) at `camera_pitch_deg` should read against the horizon
    with the airframe at this roll and pitch (Z-Y-X, nose up positive): the elevation of its optical axis."""
    camera, roll, pitch = (math.radians(a) for a in (camera_pitch_deg, roll_deg, pitch_deg))
    up = math.sin(pitch) * math.cos(camera) + math.cos(roll) * math.cos(pitch) * math.sin(camera)
    return math.degrees(math.asin(max(-1.0, min(1.0, up))))


def wait_still(client: SiyiClient, deadline: float, clock: Clock, sleep: Sleep) -> bool:
    """Read the attitude until yaw and pitch rates stay under STILL_RATE_DPS for STILL_READS reads, or the
    deadline. True when the gimbal was seen still."""
    still = 0
    while still < STILL_READS and clock() < deadline:
        att = client.attitude()
        moving = max(abs(att.yaw_rate_dps), abs(att.pitch_rate_dps)) > STILL_RATE_DPS
        still = 0 if moving else still + 1
        sleep(POLL_S)
    return still >= STILL_READS


def set_pitch(client: SiyiClient, yaw_deg: float, pitch_deg: float, *, tolerance_deg: float, settle_s: float,
              clock: Clock, sleep: Sleep, report: Report = _quiet) -> Attitude:
    """Command absolute yaw and pitch and judge the read-back (lock and follow: against the horizon).
    Raises GimbalNotConfirmed when it is not within the tolerance inside `settle_s`."""
    # Validated here so a refused angle reads nothing and sends nothing.
    siyi.encode_set_angles(yaw_deg, pitch_deg)
    report(f"before  {attitude_line(client.attitude())}")
    reply = client.set_angles(yaw_deg, pitch_deg)
    report(f"sent    yaw {yaw_deg:+.1f} pitch {pitch_deg:+.1f} deg "
           f"(camera replied yaw {reply.yaw_deg:+.1f} pitch {reply.pitch_deg:+.1f} roll {reply.roll_deg:+.1f})")
    deadline = clock() + settle_s
    while True:
        after = client.attitude()
        reached = (abs(after.pitch_deg - pitch_deg) <= tolerance_deg
                   and abs(after.yaw_deg - yaw_deg) <= tolerance_deg)
        if reached or clock() >= deadline:
            break
        sleep(POLL_S)
    report(f"after   {attitude_line(after)}")
    if not reached:
        raise GimbalNotConfirmed(
            f"gimbal not within {tolerance_deg:g} deg of yaw {yaw_deg:+.1f} pitch {pitch_deg:+.1f} "
            f"after {settle_s:g} s (at yaw {after.yaw_deg:+.1f} pitch {after.pitch_deg:+.1f})")
    report(f"ok      within {tolerance_deg:g} deg of the requested angles")
    return after


def point(client: SiyiClient, mode: str, pitch_deg: float | None, *, tolerance_deg: float, settle_s: float,
          clock: Clock, sleep: Sleep, report: Report = _quiet) -> Pointing:
    """Select `mode`, confirm it, then (with `pitch_deg`) point the gimbal at yaw 0 and that pitch.

    Already in the mode: nothing is sent for it. Raises SiyiValueError before anything is read or sent for
    a mode or angle that is not valid, GimbalNotConfirmed when a read-back differs after `settle_s`, and
    the client's other SiyiErrors when the camera does not answer."""
    siyi.encode_set_mode(mode)
    if pitch_deg is not None:
        siyi.encode_set_angles(0.0, pitch_deg)
    before = client.gimbal_mode().name
    report(f"before  mode {before} | {attitude_line(client.attitude())}")
    changed = before != mode
    settled = True
    if changed:
        client.set_mode(mode)
        deadline = clock() + settle_s
        while (now := client.gimbal_mode().name) != mode and clock() < deadline:
            sleep(POLL_S)
        if now != mode:
            raise GimbalNotConfirmed(f"gimbal mode is {now}, not {mode}, {settle_s:g} s after the command")
        report(f"sent    mode {mode} (read back: {now}); the camera recentres on a mode change")
        # Measured on the A8 mini: an angle sent while the gimbal is still recentring is overridden (it
        # ends at 0). So wait until it has stopped moving before pointing it.
        settled = wait_still(client, deadline, clock, sleep)
    else:
        report(f"kept    mode {mode} (already set, nothing sent)")
    if pitch_deg is None:
        after = client.attitude()
        report(f"after   {attitude_line(after)}")
        return Pointing(mode, changed, None, after, pitch_judged=False, settled=settled)
    if mode != "fpv":
        after = set_pitch(client, 0.0, pitch_deg, tolerance_deg=tolerance_deg, settle_s=settle_s, clock=clock,
                          sleep=sleep, report=report)
        return Pointing(mode, changed, pitch_deg, after, pitch_judged=True, settled=True)
    # FPV holds the camera against the airframe, while the attitude the camera reports is against the
    # horizon (measured: -40 commanded, -44.5 read with the drone 4 degrees nose-down on its gear, and the
    # reading follows the drone when it is tilted by hand). The read-back therefore cannot confirm the
    # angle unless the drone is level: it is reported with that said, and not judged.
    report(f"before  {attitude_line(client.attitude())}")
    client.set_angles(0.0, pitch_deg)
    settled = wait_still(client, clock() + settle_s, clock, sleep)
    report(f"sent    pitch {pitch_deg:+.1f} deg against the airframe (fpv)")
    after = client.attitude()
    report(f"after   {attitude_line(after)}")
    report("note    in fpv the reading is against the horizon: it equals the commanded angle only with the "
           "drone level")
    return Pointing(mode, changed, pitch_deg, after, pitch_judged=False, settled=settled)
