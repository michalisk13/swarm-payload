"""The publisher against a scripted node over a real socket, with a controlled clock."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import CAMERA, SUBJECT, FakeClock, ScriptedNode, make_config, problem

from swarm_payload.health import Health
from swarm_payload.model import Detection, Sighting
from swarm_payload.node import NodeApi, TokenSource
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


def test_every_report_leaves_an_audit_line_with_its_angles_and_the_gimbal(node: ScriptedNode) -> None:
    clock = FakeClock()
    pub, _ = make(node, clock)
    lines: list[dict[str, object]] = []
    pub.audit = lines.append
    pub.gimbal_attitude = lambda: {"pitch_read_deg": -44.8, "configured_pitch_deg": -45.0}
    t = offer(pub, clock)
    clock.advance(0.4)
    drain(pub, clock, 0.2)
    (post,) = node.calls("POST", REPORTS)
    (line,) = lines
    body = post["body"]["body"]
    assert (line["angle_x_rad"], line["angle_y_rad"]) == (body["angle_x_rad"], body["angle_y_rad"])
    assert line["capture_mono_ns"] == t and line["key"] == post["headers"]["Idempotency-Key"]
    assert line["box_px"] == [300.0, 200.0, 340.0, 240.0] and line["centre_px"] == [320.0, 220.0]
    assert line["camera_pitch_deg"] is None and line["gimbal"] == {"pitch_read_deg": -44.8,
                                                                    "configured_pitch_deg": -45.0}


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


def pose_at_height(height: object) -> tuple[int, dict[str, object], dict[str, str]]:
    return 200, {"position": {"valid": True, "lat": -35.0, "lon": 149.0, "alt_rel_home_m": height},
                 "attitude": {"valid": True}}, {}


def test_nothing_is_published_from_below_the_minimum_height_and_publishing_starts_above_it(
        node: ScriptedNode) -> None:
    """2026-12-18: the home mat's red disc was published at 84-92 % with the drone standing on it, 29 s and 69 s
    before take-off, and opened the mission's decision window."""
    clock = FakeClock()
    pub, health = make(node, clock, min_height_m=5.0)
    node.script("GET", POSE, *[pose_at_height(0.4)] * 3, pose_at_height(4.99))
    for _ in range(80):  # 8 s on the mat, a sighting in every picture
        offer(pub, clock)
        pub.step()
        clock.advance(0.1)
    assert not node.calls("POST", REPORTS)
    assert health.counters["skipped:below-min-height"] == 4  # one lookup per min_interval_s (2 s), not per picture
    assert len(node.calls("GET", POSE)) == 4
    node.defaults[("GET", POSE)] = pose_at_height(5.0)  # the bound itself is high enough
    clock.advance(2.0)
    offer(pub, clock)
    clock.advance(0.3)
    drain(pub, clock, 0.3)
    assert len(node.calls("POST", REPORTS)) == 1 and health.counters["accepted"] == 1


@pytest.mark.parametrize("height", [None, "12", True, float("nan")])
def test_a_pose_without_a_usable_height_is_not_high_enough(node: ScriptedNode, height: object) -> None:
    clock = FakeClock()
    pub, health = make(node, clock, min_height_m=5.0)
    answer = pose_at_height(height)
    if height is None:
        del answer[1]["position"]["alt_rel_home_m"]  # type: ignore[attr-defined]
    node.defaults[("GET", POSE)] = answer
    offer(pub, clock)
    clock.advance(0.3)
    drain(pub, clock, 0.5)
    assert not node.calls("POST", REPORTS) and health.counters["skipped:height-unknown"] == 1


def test_without_a_minimum_height_the_pose_needs_no_height(node: ScriptedNode) -> None:
    clock = FakeClock()
    pub, health = make(node, clock)  # the default: off; the fixture's pose carries no height at all
    offer(pub, clock)
    clock.advance(0.3)
    drain(pub, clock, 0.3)
    assert len(node.calls("POST", REPORTS)) == 1 and health.counters["skipped:below-min-height"] == 0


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


def test_401_degrades_and_backs_off_while_the_token_is_unchanged(node: ScriptedNode) -> None:
    clock = FakeClock()
    pub, health = make(node, clock)
    node.script("POST", REPORTS, *[problem(401, "unauthenticated")] * 100)
    offer(pub, clock)
    clock.advance(0.4)
    drain(pub, clock, 0.3)
    assert health.has("not-permitted:unauthenticated")
    for _ in range(60):  # a minute of fresh sightings against a node that keeps refusing the token
        offer(pub, clock)
        drain(pub, clock, 1.0)
    posts = node.calls("POST", REPORTS)
    assert 4 <= len(posts) <= 7  # paused 2, 4, 8, 16, 30, 30 s: bounded, never a request per sighting
    assert pub._auth_wait_s == 30.0
    # main's recovery: once the node accepts the same token again, publishing resumes after the current
    # pause (at most the 30 s cap) and the degrade clears; the back-off starts again from its floor.
    node.scripts[("POST", REPORTS)].clear()
    for _ in range(40):
        offer(pub, clock)
        drain(pub, clock, 1.0)
    assert health.counters["accepted"] >= 1 and not health.has("not-permitted:unauthenticated")
    assert pub._auth_wait_s == 0.0
    assert all(p["headers"]["Authorization"] == "Bearer token" for p in node.calls("POST", REPORTS))


def test_401_rereads_the_token_file_and_resumes_with_the_new_token(node: ScriptedNode, tmp_path: Path) -> None:
    clock = FakeClock()
    token_file = tmp_path / "token"
    token_file.write_text("old-token\n")
    token_file.chmod(0o640)
    tokens = TokenSource("old-token", token_file, clock.seconds)
    cfg = make_config()
    health, context = Health(clock.seconds), NodeContext()
    context.set(CameraModel.from_api(CAMERA), frozenset({SUBJECT}))
    pub = Publisher(cfg.reports, None, NodeApi.connect(node.url, tokens, 2.0, 8.0, clock.seconds), context, health,
                    clock, "run1")
    # The node refuses the old token (revoked) for as long as it is sent.
    node.script("POST", REPORTS, problem(401, "unauthenticated"), problem(401, "unauthenticated"))
    offer(pub, clock)
    clock.advance(0.4)
    drain(pub, clock, 0.2)
    assert health.has("not-permitted:unauthenticated")
    token_file.write_text("new-token\n")  # the operator rotates the token
    offer(pub, clock)
    drain(pub, clock, 2.5)  # the 2 s pause ends: a second 401, the file is re-read
    refused_at = clock.seconds()
    offer(pub, clock)
    while health.counters["accepted"] == 0 and clock.seconds() - refused_at < 5:
        drain(pub, clock, 0.05)
    sent = [p["headers"]["Authorization"] for p in node.calls("POST", REPORTS)]
    assert sent == ["Bearer old-token", "Bearer old-token", "Bearer new-token"]
    # With a new token the next sighting goes as soon as the subject's own 2 s interval allows, not after
    # an auth pause (the old code paused 30 s).
    assert clock.seconds() - refused_at < 3.0
    assert health.counters["token-reloaded"] == 1 and not health.has("not-permitted:unauthenticated")


@pytest.mark.parametrize("content", [None, "", "two tokens\n", "x" * 600])
def test_a_deleted_or_garbage_token_file_keeps_the_current_token(tmp_path: Path, content: str | None) -> None:
    path = tmp_path / "token"
    if content is not None:
        path.write_text(content)
        path.chmod(0o640)
    tokens = TokenSource("good", path, lambda: 0.0)
    assert not tokens.reload() and tokens.current() == "good"


def test_a_world_readable_rotated_token_is_not_taken(tmp_path: Path) -> None:
    path = tmp_path / "token"
    path.write_text("new")
    path.chmod(0o644)
    tokens = TokenSource("good", path, lambda: 0.0)
    assert not tokens.reload() and tokens.current() == "good"


def test_codes_from_the_node_are_clamped_before_they_become_counters(node: ScriptedNode) -> None:
    clock = FakeClock()
    pub, health = make(node, clock)
    weird = [problem(422, f"made-up-{i}-" + "x" * 100) for i in range(30)]
    node.script("POST", REPORTS, *weird)
    node.script("GET", POSE, *[problem(422, "pose-unavailable", reason=f"r{i}") for i in range(5)])
    for _ in range(40):
        offer(pub, clock)
        clock.advance(0.4)
        drain(pub, clock, 2.5)
    keys = set(health.counters)
    assert "refused:other" in keys and "skipped:pose-unavailable:other" in keys
    assert not [k for k in keys if "made-up" in k or k.endswith(":r1")]
    assert len(keys) < 12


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


def test_a_sighting_captured_after_its_frame_arrived_does_not_silence_the_subject(node: ScriptedNode) -> None:
    """With a capture stamp in the future (e.g. readout_us longer than the real readout), the sighting was
    kept as the subject's newest: every later, correct sighting then looked out of order and was dropped."""
    clock = FakeClock()
    pub, health = make(node, clock)
    t = clock()
    pub.offer(Sighting(SUBJECT, Detection("target", 0.9, 300, 200, 340, 240), t + 10**10, t, "frame_start", 640, 480))
    assert health.counters["dropped:future-capture"] == 1
    clock.advance(0.1)
    offer(pub, clock)
    clock.advance(0.4)
    drain(pub, clock, 0.5)
    assert health.counters["accepted"] == 1


def test_at_60_fps_with_the_default_pose_wait_sightings_ripen_and_are_published(node: ScriptedNode) -> None:
    """A fixed 16-sighting buffer covers 267 ms at 60 fps: with a 300 ms pose wait every sighting was pushed
    out before it ripened and nothing was ever published (found by the benchmark at 60 fps)."""
    clock = FakeClock()
    cfg = make_config(camera={"fps": 60})
    health, context = Health(clock.seconds), NodeContext()
    context.set(CameraModel.from_api(CAMERA), frozenset({SUBJECT}))
    pub = Publisher(cfg.reports, None, NodeApi.connect(node.url, "token", 2.0, 8.0, clock.seconds), context, health,
                    clock, "run1", fps=cfg.camera.fps)
    assert cfg.reports.pose_wait_ms == 300
    for _ in range(120):  # two seconds at 60 fps
        offer(pub, clock)
        clock.advance(1 / 60)
        pub.step()
    assert health.counters["accepted"] >= 1
    assert pub.recent_max >= 18 + 1
