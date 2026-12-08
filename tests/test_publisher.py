"""The publisher against a scripted node over a real socket, with a controlled clock."""

from __future__ import annotations

from conftest import CAMERA, SUBJECT, FakeClock, ScriptedNode, make_config, problem

from swarm_payload.health import Health
from swarm_payload.model import Detection, Sighting
from swarm_payload.node import NodeApi
from swarm_payload.publisher import NodeContext, Publisher
from swarm_payload.reports import CameraModel

POSE, REPORTS = "/api/v2/pose", "/api/v2/reports"


def make(node: ScriptedNode, clock: FakeClock, rate: float = 8.0, **reports: object) -> tuple[Publisher, Health]:
    cfg = make_config(reports=dict(reports) if reports else {})
    health = Health(clock.seconds)
    context = NodeContext()
    context.set(CameraModel.from_api(CAMERA), frozenset({SUBJECT, "blue"}))
    api = NodeApi.connect(node.url, "token", 2.0, rate, clock.seconds)
    return Publisher(cfg.reports, None, api, context, health, clock, "run1"), health


def offer(pub: Publisher, clock: FakeClock, subject: str = SUBJECT, confidence: float = 0.9) -> int:
    t = clock()
    pub.offer(Sighting(subject, Detection("target", confidence, 300, 200, 340, 240), t, t, "frame_start", 640, 480))
    return t


def drain(pub: Publisher, clock: FakeClock, seconds: float, dt: float = 0.05) -> None:
    for _ in range(int(seconds / dt)):
        pub.step()
        clock.advance(dt)


def test_publishes_with_the_capture_time_after_the_pose_wait(node: ScriptedNode) -> None:
    clock = FakeClock()
    pub, health = make(node, clock)
    t = offer(pub, clock)
    pub.step()
    assert not node.calls("GET", POSE)  # the node needs the next pose sample after the capture time
    clock.advance(0.2)
    drain(pub, clock, 0.2)
    (pose,) = node.calls("GET", POSE)
    assert pose["query"]["at_mono_ns"] == [str(t)]
    (post,) = node.calls("POST", REPORTS)
    assert post["body"]["captured_at"] == {"mono_ns": t, "basis": "frame_start"}
    assert post["body"]["subject"] == SUBJECT and post["headers"]["Idempotency-Key"] == "run1.1"
    assert post["headers"]["Authorization"] == "Bearer token"
    assert health.counters["accepted"] == 1


def test_latest_wins_and_the_interval_paces_a_subject(node: ScriptedNode) -> None:
    clock = FakeClock()
    pub, health = make(node, clock)
    for _ in range(50):  # a flood of sightings of one subject for 5 s
        offer(pub, clock)
        pub.step()
        clock.advance(0.1)
    posts = node.calls("POST", REPORTS)
    assert 2 <= len(posts) <= 3  # every min_interval_s (2 s), never per frame
    waiting = sum(len(q) for q in pub.pending.values())
    assert health.counters["superseded-locally"] + len(posts) + waiting == 50  # every sighting accounted for


def test_subjects_take_turns(node: ScriptedNode) -> None:
    clock = FakeClock()
    pub, _ = make(node, clock)
    offer(pub, clock, "red")
    offer(pub, clock, "blue")
    clock.advance(0.2)
    drain(pub, clock, 0.5)
    assert sorted(p["body"]["subject"] for p in node.calls("POST", REPORTS)) == ["blue", "red"]


def test_pose_unavailable_skips_and_counts(node: ScriptedNode) -> None:
    clock = FakeClock()
    pub, health = make(node, clock)
    node.script("GET", POSE, problem(422, "pose-unavailable", reason="after-history", covered={}))
    offer(pub, clock)
    clock.advance(0.2)
    drain(pub, clock, 0.5)
    assert not node.calls("POST", REPORTS)
    assert health.counters["skipped:pose-unavailable:after-history"] == 1


def test_no_lease_503_is_retried_after_retry_after_with_the_same_key(node: ScriptedNode) -> None:
    clock = FakeClock()
    pub, health = make(node, clock)
    node.script("POST", REPORTS, *[problem(503, "no-lease", retry_after_ms=1000)] * 2)
    offer(pub, clock)
    clock.advance(0.2)
    drain(pub, clock, 0.9)
    assert len(node.calls("POST", REPORTS)) == 1 and health.has("node:no-lease")
    drain(pub, clock, 3.5)
    posts = node.calls("POST", REPORTS)
    assert len(posts) == 3
    assert len({p["headers"]["Idempotency-Key"] for p in posts}) == 1
    assert all(p["body"] == posts[0]["body"] for p in posts)
    assert health.counters["accepted"] == 1 and not health.has("node:no-lease")


def test_429_honours_the_retry_after_header(node: ScriptedNode) -> None:
    clock = FakeClock()
    pub, health = make(node, clock)
    status, body, _ = problem(429, "too-many-open")
    del body["transient"]
    node.script("POST", REPORTS, (status, body, {"Retry-After": "3"}))
    offer(pub, clock)
    clock.advance(0.2)
    drain(pub, clock, 2.5)
    assert len(node.calls("POST", REPORTS)) == 1
    drain(pub, clock, 1.0)
    assert len(node.calls("POST", REPORTS)) == 2 and health.counters["retry:too-many-open"] == 1


def test_a_lost_response_is_retried_with_the_same_key_and_body(node: ScriptedNode) -> None:
    clock = FakeClock()
    pub, health = make(node, clock)
    node.script("POST", REPORTS, "drop", (200, {"report_id": "run1.1", "state": "pending", "replayed": True}, {}))
    offer(pub, clock)
    clock.advance(0.2)
    drain(pub, clock, 1.5)
    first, second = node.calls("POST", REPORTS)
    assert first["headers"]["Idempotency-Key"] == second["headers"]["Idempotency-Key"]
    assert first["body"] == second["body"]
    assert health.counters["retry:no-answer"] == 1 and health.counters["replayed"] == 1


def test_401_degrades_and_pauses_publishing(node: ScriptedNode) -> None:
    clock = FakeClock()
    pub, health = make(node, clock)
    node.script("POST", REPORTS, problem(401, "unauthenticated"))
    offer(pub, clock)
    clock.advance(0.2)
    drain(pub, clock, 0.3)
    assert health.has("not-permitted:unauthenticated")
    before = len(node.requests)
    for _ in range(20):
        offer(pub, clock)
        drain(pub, clock, 1.0)
    assert len(node.requests) - before <= 2  # paused 30 s: nothing for 20 s, then one probe
    for _ in range(12):  # the pause ends after 30 s: a fresh sighting then goes through
        offer(pub, clock)
        drain(pub, clock, 1.0)
    assert health.counters["accepted"] >= 1 and not health.has("not-permitted:unauthenticated")


def test_403_publish_not_granted_pauses_a_minute(node: ScriptedNode) -> None:
    clock = FakeClock()
    pub, health = make(node, clock)
    node.script("POST", REPORTS, problem(403, "publish-not-granted"))
    offer(pub, clock)
    clock.advance(0.2)
    drain(pub, clock, 0.3)
    offer(pub, clock)
    drain(pub, clock, 30.0)
    assert len(node.calls("POST", REPORTS)) == 1 and health.has("not-permitted:publish-not-granted")


def test_permanent_refusals_are_dropped_not_retried(node: ScriptedNode) -> None:
    clock = FakeClock()
    pub, health = make(node, clock)
    node.script("POST", REPORTS, problem(422, "expired"), problem(400, "invalid-field", errors=[]))
    for _ in range(2):
        offer(pub, clock)
        clock.advance(0.2)
        drain(pub, clock, 2.5)
    assert len(node.calls("POST", REPORTS)) == 2
    assert health.counters["refused:expired"] == 1 and health.counters["refused:invalid-field"] == 1
    assert health.snapshot()["ready"]


def test_a_retried_report_gives_up_at_its_deadline(node: ScriptedNode) -> None:
    clock = FakeClock()
    pub, health = make(node, clock, max_retry_s=5)
    node.script("POST", REPORTS, *[problem(503, "clock-unsynced", retry_after_ms=1000)] * 20)
    offer(pub, clock)
    clock.advance(0.2)
    drain(pub, clock, 8.0)
    assert health.counters["gave-up"] == 1
    assert 3 <= len(node.calls("POST", REPORTS)) <= 5  # backoff doubles: 1, 2, (4) s


def test_sightings_of_subjects_outside_the_mission_are_dropped(node: ScriptedNode) -> None:
    clock = FakeClock()
    pub, health = make(node, clock)
    offer(pub, clock, "green")
    clock.advance(0.2)
    drain(pub, clock, 0.5)
    assert not node.requests and health.counters["dropped:not-a-mission-subject"] == 1


def test_stale_sightings_are_never_published(node: ScriptedNode) -> None:
    clock = FakeClock()
    pub, health = make(node, clock)
    node.script("GET", POSE, problem(503, "no-pose-yet", retry_after_ms=100))
    offer(pub, clock)
    clock.advance(6.0)  # older than max_age_s (5) before its turn
    drain(pub, clock, 0.5)
    assert not node.calls("POST", REPORTS) and health.counters["dropped:stale-sighting"] == 1


def test_the_request_budget_holds_under_a_flood(node: ScriptedNode) -> None:
    clock = FakeClock()
    pub, _ = make(node, clock, rate=2.0, min_interval_s=0.5)
    subjects = [SUBJECT, "blue"]
    for i in range(200):  # 10 s of two subjects at 20 Hz
        offer(pub, clock, subjects[i % 2])
        pub.step()
        clock.advance(0.05)
    assert len(node.requests) <= 2.0 * 10 + 2  # rate x duration + burst
