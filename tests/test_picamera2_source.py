"""Picamera2Source against a faithful fake of picamera2 0.3.39's job and request machinery
(tests/fake_picamera2.py), and the capture-time maths against the documented formula."""

from __future__ import annotations

import itertools
import threading
import time
from typing import Any

import numpy as np
import pytest
from conftest import make_config
from fake_picamera2 import FakePicamera2

from swarm_payload.cameras import (
    FRAME_START_SIGMA_US,
    CameraSelectionError,
    Picamera2Source,
    capture_time,
)

INFOS = [{"Model": "ov9281", "Id": "/base/ov9281@60", "Num": 0}, {"Model": "imx477", "Id": "/base/imx477@1a", "Num": 1}]


def source(cam: FakePicamera2 | None = None, **camera: Any) -> tuple[Picamera2Source, list[FakePicamera2]]:
    cfg = make_config(camera={"backend": "picamera2", "width": 96, "height": 64, "fps": 50, **camera}).camera
    made: list[FakePicamera2] = []

    def factory(num: int) -> FakePicamera2:
        c = cam if cam is not None else FakePicamera2(num)
        c.num = num
        made.append(c)
        return c

    return Picamera2Source(cfg, factory=factory, infos=lambda: [dict(i) for i in INFOS]), made


def read_frames(src: Picamera2Source, n: int, timeout_s: float = 1.0) -> list[Any]:
    out = []
    deadline = time.monotonic() + 10
    while len(out) < n and time.monotonic() < deadline:
        f = src.read(timeout_s)
        if f is not None:
            out.append(f)
    return out


def test_reads_frames_and_releases_every_request() -> None:
    src, made = source()
    src.open()
    frames = read_frames(src, 20)
    cam = made[0]
    assert len(frames) == 20 and cam.num == 1  # the IMX477 by model, not index 0 (the OV9281)
    assert all(f.image.shape == (64, 96, 3) for f in frames)
    assert [f.seq for f in frames] == list(range(1, 21))
    assert all(b.capture_mono_ns > a.capture_mono_ns for a, b in itertools.pairwise(frames))
    src.close()
    assert src.requests_taken == src.requests_released and cam.live_requests() == 0
    assert cam.stop_calls >= 1 and cam.close_calls == 1 and not cam.started


def test_timeouts_neither_leak_buffers_nor_stop_the_camera() -> None:
    """The review's HIGH bug: capture_request(wait=False) + wait(job, timeout) left one job per timeout in
    picamera2's job list, each later taking a request nobody released. With 4 buffers the camera then
    starves. Here the camera stalls through 20 read timeouts, resumes, and must keep delivering."""
    cam = FakePicamera2(fps=100)
    src, _ = source(cam)
    src.open()
    assert len(read_frames(src, 5)) == 5
    cam.stalled.set()
    time.sleep(0.05)
    nones = sum(src.read(0.01) is None for _ in range(20))
    assert nones >= 18
    assert cam.queued_jobs() <= 1  # one outstanding job, carried across reads
    cam.stalled.clear()
    frames = read_frames(src, 50)
    assert len(frames) == 50  # 50 frames > 4 buffers: nothing was starved
    assert cam.live_requests() <= 1  # only picamera2's own queued request, none held by us
    src.close()
    assert cam.live_requests() == 0 and src.requests_taken == src.requests_released


def test_low_frame_rate_reads_wait_on_the_same_job() -> None:
    cam = FakePicamera2(fps=4)  # one frame per 250 ms, read in 50 ms slices
    src, _ = source(cam, fps=4)
    src.open()
    got = []
    deadline = time.monotonic() + 3
    while len(got) < 5 and time.monotonic() < deadline:
        f = src.read(0.05)
        if f is not None:
            got.append(f)
        assert cam.queued_jobs() <= 1
    assert len(got) == 5
    src.close()
    assert cam.live_requests() == 0


def test_close_on_a_stalled_camera_does_not_hang_and_releases_everything() -> None:
    """picamera2's stop() is a job queued behind ours; on a stalled camera our job never completes, so
    stop() would wait for ever unless the pending job is cancelled first."""
    cam = FakePicamera2(fps=100)
    src, _ = source(cam)
    src.open()
    read_frames(src, 3)
    cam.stalled.set()
    time.sleep(0.05)
    assert src.read(0.05) is None  # a job is now outstanding
    closer = threading.Thread(target=src.close)
    closer.start()
    closer.join(5.0)
    assert not closer.is_alive(), "close() hung behind the pending capture job"
    assert cam.live_requests() == 0 and not cam.started


def test_close_collects_a_request_the_carried_job_already_took() -> None:
    cam = FakePicamera2(fps=200)
    src, _ = source(cam)
    src.open()
    read_frames(src, 2)
    src._job = cam.capture_request(wait=False)  # a job the next read would have waited on
    time.sleep(0.1)  # the event loop runs it: the job now holds a request
    src.close()
    assert cam.live_requests() == 0 and src.requests_taken == src.requests_released


@pytest.mark.parametrize("props, why", [
    ({"Model": "ov9281", "Id": "/base/imx477@1a", "ColorFilterArrangement": 5}, "opened ov9281"),
    ({"Model": "imx477", "Id": "/base/imx477@1a", "ColorFilterArrangement": 5}, "monochrome"),
    ({"Model": "imx219", "Id": "/base/imx219@10"}, "opened imx219"),
])
def test_the_opened_camera_is_checked_against_the_selection(props: dict[str, Any], why: str) -> None:
    cam = FakePicamera2(props=props)
    src, _ = source(cam)
    with pytest.raises(CameraSelectionError, match=why):
        src.open()
    assert cam.close_calls == 1  # a half-opened camera is released, or the next open fails "busy"


def test_a_four_channel_frame_is_refused_not_guessed() -> None:
    cam = FakePicamera2(channels=4)  # the format was not honoured: X,B,G,R or B,G,R,X cannot be told apart
    src, _ = source(cam)
    src.open()
    with pytest.raises(ValueError, match="channel order"):
        for _ in range(50):
            src.read(0.5)
    src.close()
    assert cam.live_requests() == 0


def test_a_held_frame_is_not_a_new_frame() -> None:
    stamp = time.monotonic_ns() - 5_000_000
    cam = FakePicamera2(fps=100, metadata=lambda seq: {"SensorTimestamp": stamp, "ExposureTime": 1000})
    src, _ = source(cam)
    src.open()
    frames = [src.read(0.2) for _ in range(10)]
    assert sum(f is not None for f in frames) == 1 and src.repeated >= 8
    src.close()


def test_frames_carry_the_mid_exposure_time_from_their_own_request() -> None:
    def metadata(seq: int) -> dict[str, Any]:
        return {"SensorTimestamp": time.monotonic_ns() - 1_000_000 - seq, "ExposureTime": 8000 + seq}

    cam = FakePicamera2(fps=100, metadata=metadata, image=lambda seq, w, h: np.full((h, w, 3), seq % 256, np.uint8))
    src, _ = source(cam, readout_us=12_000)
    src.open()
    for f in read_frames(src, 10):
        seq = int(f.image[0, 0, 0])  # the frame's own sequence, from its pixels
        md_exposure = 8000 + seq
        assert f.basis == "mid_exposure_row" and f.readout_ns == 12_000_000 and f.sigma_us is None
        # Same request: capture = its SensorTimestamp - its ExposureTime / 2.
        assert (f.received_mono_ns - f.capture_mono_ns) >= md_exposure * 500
    src.close()


# --- the capture-time formula ---------------------------------------------------------------------------

ST = 5_000_000_000_000


def test_capture_time_is_sensor_timestamp_minus_half_the_exposure() -> None:
    t, basis, readout, sigma = capture_time({"SensorTimestamp": ST, "ExposureTime": 10_000}, ST + 30_000_000, None)
    assert t == ST - 5_000_000 and basis == "mid_exposure_row" and readout == 0 and sigma == FRAME_START_SIGMA_US


def test_with_a_measured_readout_the_row_term_is_added_per_sighting() -> None:
    from swarm_payload.model import Frame  # noqa: PLC0415

    t, basis, readout, sigma = capture_time({"SensorTimestamp": ST, "ExposureTime": 10_000}, ST + 30_000_000, 20_000)
    assert (t, basis, readout, sigma) == (ST - 5_000_000, "mid_exposure_row", 20_000_000, None)
    f = Frame(1, t, ST + 30_000_000, basis, 1280, 720, None, readout, sigma)
    # t_mid(r) = SensorTimestamp + r/H * readout - E/2 (time-sync-and-timestamps.md §1.1)
    for row, expected in ((0, ST - 5_000_000), (360, ST + 5_000_000), (720, ST + 15_000_000), (1e9, ST + 15_000_000)):
        assert f.capture_at_row(row) == expected


@pytest.mark.parametrize("metadata, arrival, basis", [
    ({"SensorTimestamp": ST}, ST + 1, "frame_start"),  # no exposure: the stamp as it is
    ({"SensorTimestamp": ST, "ExposureTime": 0}, ST + 1, "frame_start"),
    ({"SensorTimestamp": ST, "ExposureTime": True}, ST + 1, "frame_start"),
    ({"SensorTimestamp": ST, "ExposureTime": 5_000_000}, ST + 1, "frame_start"),  # 5 s: not trusted
    ({}, ST, "arrival"),
    ({"SensorTimestamp": ST + 10}, ST, "arrival"),  # in the future of its own arrival: another clock
    ({"SensorTimestamp": ST - 3_000_000_000}, ST, "arrival"),  # 3 s old: CLOCK_BOOTTIME after a suspend
    ({"SensorTimestamp": float(ST)}, ST, "arrival"),
])
def test_capture_time_falls_back_and_says_so(metadata: dict[str, Any], arrival: int, basis: str) -> None:
    t, got, readout, sigma = capture_time(metadata, arrival, 20_000)
    assert got == basis and readout == 0 and sigma is None
    assert t == (arrival if basis == "arrival" else ST)
