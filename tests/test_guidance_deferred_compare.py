"""The template comparison on demand (2026-12-21) and the frame-age warning, on the session's controlled clock.

Flight r000275 (drone 1, 2026-12-21): under the lock the guidance hand-off grew to 25..31 ms mean with two red boxes
per frame (14 before), and frames were dropped `stale` at the node's 200 ms. The comparison now runs only when the
session asks for a similarity (a re-acquisition or relock, or several boxes inside the gate). These tests drive the
same scripted frames through two sessions, one given every similarity up front (the behaviour before) and one asked
on demand, and assert that every message sent is the same, and that the on-demand one compared fewer frames.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest

pytest.importorskip("jsonschema", reason="the contract's schema needs jsonschema (pyproject extra dev)")
from guidance_fakes import acquire, frame, granted, pad, released
from test_guidance import MODEL, PERIOD_S, SUBJECTS, Rig

from swarm_payload.guidance import Observation, Target, observe
from swarm_payload.model import Detection


def similarity_of(t: Target) -> float | None:
    """The scripted template: the target pad near x 700 looks like it, anything else red does not."""
    if t.subject != "red" or t.box_px is None:
        return None
    return 0.9 if abs((t.box_px[0] + t.box_px[2]) / 2 - 700) < 120 else 0.1


def compared(targets: tuple[Target, ...]) -> tuple[Target, ...]:
    return tuple(replace(t, similarity=similarity_of(t)) for t in targets)


class Pair:
    """Two sessions fed the same frames: `eager` with the similarities in the targets, `lazy` with them on demand."""

    def __init__(self, **rig: Any) -> None:
        self.eager, self.lazy = Rig(**rig), Rig(**rig)
        self.asked = 0  # frames whose comparison the lazy session asked for
        self.frames = 0

    def node(self, message: dict[str, Any]) -> None:
        self.eager.node(message)
        self.lazy.node(message)

    def see(self, *detections: Detection, compare_ms: float = 0.0) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """One frame; `compare_ms` is what the comparison costs on the lazy session's clock when it runs."""
        self.frames += 1
        out = []
        for rig, lazy in ((self.eager, False), (self.lazy, True)):
            rig.clock.advance(PERIOD_S)
            obs = observe(frame(age_ms=rig.age_ms, now_ns=rig.clock(), sigma_us=rig.sigma_us), detections, MODEL,
                          SUBJECTS)
            if lazy:
                obs = replace(obs, appearance=self._on_demand(obs, rig, compare_ms))
            else:
                obs = replace(obs, targets=compared(obs.targets))
            out.append(rig._keep(rig.s.on_frame(obs, rig.clock(), rig.clock)))
        return out[0], out[1]

    def _on_demand(self, obs: Observation, rig: Rig, compare_ms: float) -> Callable[[], tuple[Target, ...]]:
        memo: list[tuple[Target, ...]] = []

        def appearance() -> tuple[Target, ...]:
            if not memo:
                self.asked += 1
                rig.clock.advance(compare_ms / 1000.0)
                memo.append(compared(obs.targets))
            return memo[0]
        return appearance


IDENTITY = ("identity-refused:size", "identity-refused:uncompared", "identity-refused:appearance",
            "identity-by-appearance", "relock-followed", "relock-refused:outside-gate", "track-lost",
            "track-reattached", "dropped:stale")


def test_the_same_messages_are_sent_and_only_ambiguous_frames_are_compared() -> None:
    p = Pair()
    p.node(acquire())
    [candidate], _ = p.see(pad(x=700))
    p.node(granted(candidate["track_id"]))
    for i in range(10):  # the lock, with a second red box (a roof, a leg band) far outside the gate
        p.see(pad(x=700 + i), pad(x=200, y=200))
    unambiguous = p.asked
    for _ in range(40):  # 1.6 s without the target pad: past the velocity horizon, inside the node's lost-after
        p.see()
    p.see(pad(x=200, y=200, confidence=0.95), pad(x=712))  # its return is a re-acquisition: identity proven
    for i in range(5):
        p.see(pad(x=712 + i))
    reacquired = p.asked
    for i in range(5):  # a lookalike right beside it, inside the gate (small boxes: not merged as one object)
        p.see(pad(x=717 + i, size=8), pad(x=727 + i, size=8))
    p.node(released(reason="lost"))  # the lock ends lost: the next acquire relocks on the old track
    p.node(acquire(request_id="req-2"))
    for _ in range(4):
        p.see(pad(x=200, y=200), pad(x=716))

    assert p.eager.sent == p.lazy.sent  # every message, field by field, in order
    assert [p.eager.counts[k] for k in IDENTITY] == [p.lazy.counts[k] for k in IDENTITY]
    assert unambiguous == 0  # one red box inside the gate, the other far outside: nothing compared
    assert reacquired > unambiguous and 0 < p.asked < p.frames
    assert p.lazy.counts["identity-by-appearance"] > 0  # the lookalike frames did run the comparison
    assert sum(1 for m in p.lazy.sent if m["type"] == "measurement" and m["visible"]) > 20


def test_a_comparison_that_runs_late_is_judged_at_the_time_of_sending() -> None:
    """The comparison now runs inside the session's step, after the link read the time: the age is judged again
    after it, so a frame that it made too old is dropped (`stale`) as it was when the comparison ran first."""
    p = Pair()
    for rig in (p.eager, p.lazy):
        rig.age_ms = 50.0  # the contract fakes' max_frame_age is 100 ms
    p.node(acquire())
    [candidate], _ = p.see(pad(x=700))
    p.node(granted(candidate["track_id"]))
    eager, lazy = p.see(pad(x=700), pad(x=725, size=60), compare_ms=60.0)  # 50 + 60 > 100 - 2
    assert len(eager) == 1 and lazy == []
    assert p.lazy.counts["dropped:stale"] == 1 and p.asked == 1


@pytest.mark.parametrize(("age_ms", "sent", "warned"), [(50.0, True, False), (85.0, True, True),
                                                       (99.0, False, False)])
def test_a_frame_sent_close_to_the_age_limit_is_counted(age_ms: float, sent: bool, warned: bool) -> None:
    """Within 20 ms of the node's max_frame_age (the fakes': 100 ms) a frame is still sent, and counted."""
    from swarm_payload.guidance import Session  # noqa: PLC0415

    r = Rig()
    r.s.age_warn_ms = 20.0  # guidance.frame_age_warn_ms, the default
    assert isinstance(r.s, Session)
    lock_id = r.lock()
    assert lock_id
    r.age_ms = age_ms
    r.clock.advance(0.1)  # the older frame is still captured after the last one (else: out of order)
    out = r.see(pad())
    assert bool(out) is sent
    assert (r.counts["sent-near-age-limit"] == 1) is warned
    assert r.counts["dropped:stale"] == (0 if sent else 1)
