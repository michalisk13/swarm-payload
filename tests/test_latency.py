"""The LED delay tool on a simulated camera: a known delay and frame rate must come back out, the LED is
found wherever it sits in the picture, and a measurement that cannot be trusted is refused, not reported."""

from __future__ import annotations

import itertools
import random
import socket
from typing import Any

import pytest

from swarm_payload import latency
from swarm_payload.latency import MeasureError, Meter, Roi
from swarm_payload.model import Frame

np = pytest.importorskip("numpy")
W, H = 320, 180
MS = 1_000_000


class Bench:
    """One clock shared by a camera and an LED. A frame is exposed every `interval_ms` and arrives
    `delay_ms` later; it shows the LED state at its exposure. Reading a frame advances the clock to its
    arrival, as a blocking read does."""

    def __init__(self, delay_ms: float, interval_ms: float = 40.0, led_at: tuple[int, int] = (200, 90),
                 brightness: int = 120, jitter_ms: float = 0.0, seed: int = 1,
                 lamp_at: tuple[int, int] | None = None, light_dies_after: int | None = None) -> None:
        self.t = 0
        self.delay, self.interval = round(delay_ms * MS), round(interval_ms * MS)
        self.led_at, self.brightness = led_at, brightness
        self.jitter, self.rng = round(jitter_ms * MS), random.Random(seed)
        self.changes: list[tuple[int, bool]] = [(0, False)]
        self.next_exposure = 0
        self.seq = 0
        self.dead = False
        # A lamp is a bright patch that never changes. A light that dies obeys only its first switches.
        self.lamp_at, self.light_dies_after = lamp_at, light_dies_after
        self.switches = 0

    # -- the clock, the LED and the camera the tool is given -----------------------------------------
    def now_ns(self) -> int:
        self.t += 1000  # reading the clock takes a moment: a loop that only polls it still ends
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += round(seconds * 1e9)

    def set(self, on: bool) -> None:
        self.switches += 1
        if self.light_dies_after is None or self.switches <= self.light_dies_after:
            self.changes.append((self.t, on))

    def open(self) -> None:
        pass

    def close(self) -> None:
        self.set(False)

    def read(self, timeout_s: float) -> Frame | None:
        if self.dead:
            self.t += round(timeout_s * 1e9)
            return None
        exposure = self.next_exposure
        self.next_exposure += self.interval
        arrival = exposure + self.delay + (self.rng.randrange(self.jitter + 1) if self.jitter else 0)
        self.t = max(self.t, arrival)
        on = [state for at, state in self.changes if at <= exposure][-1]
        image: Any = np.full((H, W, 3), 60, dtype=np.uint8)
        if on:
            x, y = self.led_at
            image[y:y + 20, x:x + 20] = 60 + self.brightness
        if self.lamp_at:
            x, y = self.lamp_at
            image[y:y + 30, x:x + 30] = 230
        self.seq += 1
        return Frame(self.seq, arrival, arrival, "arrival", W, H, image)


def meter(bench: Bench) -> Meter:
    return Meter(bench, bench, now_ns=bench.now_ns, sleep=bench.sleep, rng=random.Random(7))  # type: ignore[arg-type]


@pytest.mark.parametrize(("delay_ms", "interval_ms"), [(180.0, 40.0), (95.0, 33.3), (320.0, 40.0)])
def test_a_known_delay_and_frame_rate_come_back_out(delay_ms: float, interval_ms: float) -> None:
    bench = Bench(delay_ms, interval_ms)
    m = meter(bench)
    result = m.measure(m.find_led(), switches=300)
    assert result.valid == 300 and result.missed == 0
    assert result.frame_interval_ms == pytest.approx(interval_ms, abs=0.5)
    # Half a frame interval is removed: the switch falls at a random point between two exposures.
    assert result.latency_ms == pytest.approx(delay_ms, abs=4.0)
    # The spread is at least the quantisation of where the switch fell, and not wildly more.
    assert 5.0 < result.sigma_ms < interval_ms


def test_camera_jitter_widens_the_reported_spread() -> None:
    steady, jittery = Bench(150.0), Bench(150.0, jitter_ms=120.0)
    a, b = meter(steady), meter(jittery)
    assert b.measure(b.find_led(), 200).sigma_ms > a.measure(a.find_led(), 200).sigma_ms + 10


def test_the_led_is_found_where_it_is() -> None:
    bench = Bench(150.0, led_at=(40, 130))
    roi = meter(bench).find_led()
    assert abs(roi.x - 40) <= latency.BLOCK_PX and abs(roi.y - 130) <= latency.BLOCK_PX
    assert roi.contrast > latency.MIN_CONTRAST


def test_an_led_that_is_not_in_view_is_refused() -> None:
    bench = Bench(150.0, brightness=0)
    with pytest.raises(MeasureError, match="LED is not visible"):
        meter(bench).find_led()


def test_switches_the_camera_never_shows_are_missed_and_the_result_refused() -> None:
    bench = Bench(150.0)
    m = meter(bench)
    roi = m.find_led()
    blind = Roi(0, 0, roi.size, roi.off_level, roi.on_level)  # a block the LED does not light
    with pytest.raises(MeasureError, match="switches were seen"):
        m.measure(blind, switches=20)


def test_a_camera_that_stops_is_an_error_not_a_hang() -> None:
    bench = Bench(150.0)
    m = meter(bench)
    roi = m.find_led()
    bench.dead = True
    with pytest.raises(MeasureError, match="no frame"):
        m.measure(roi, switches=20)


def test_bad_arguments_and_a_missing_gpio_exit_with_one_line(tmp_path: Any, capsys: pytest.CaptureFixture[str]) -> None:
    assert latency.main(["--config", str(tmp_path / "none.yaml"), "--gpio", "99"]) == latency.EXIT_CONFIG
    assert "--gpio must be within 2..27" in capsys.readouterr().err
    assert latency.main(["--config", str(tmp_path / "none.yaml"), "--gpio", "17"]) == latency.EXIT_CONFIG
    assert "none.yaml" in capsys.readouterr().err


def test_the_screen_light_sends_one_datagram_per_switch_and_ends_dark() -> None:
    import socket  # noqa: PLC0415

    laptop = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    laptop.bind(("127.0.0.1", 0))
    laptop.settimeout(1.0)
    light = latency.ScreenLed("127.0.0.1", laptop.getsockname()[1])
    light.set(True)
    light.set(False)
    light.close()
    assert [laptop.recv(16) for _ in range(3)] == [b"1", b"0", b"0"]
    laptop.close()


@pytest.mark.parametrize("target", ["192.168.144.30", "192.168.144.30:80", "239.1.1.1:5700", "laptop:5700"])
def test_a_bad_screen_target_is_refused(target: str, tmp_path: Any) -> None:
    with pytest.raises(SystemExit):
        latency.main(["--config", str(tmp_path / "c.yaml"), "--screen", target])


# -- the aim check: the marked frame, the blink proof, --aim-only ------------------------------------

def test_the_marked_frame_has_the_box_where_asked_and_leaves_the_frame_alone() -> None:
    pytest.importorskip("cv2")
    image = np.full((H, W, 3), 60, dtype=np.uint8)
    marked = latency.mark_frame(image, (200, 90, 24, 24), "light found")
    assert marked.shape == image.shape and marked.dtype == image.dtype
    assert (image == 60).all()  # the frame given is not drawn on
    green = (0, 255, 0)
    for x, y in ((200, 100), (223, 100), (210, 90), (210, 113)):  # one point on each side of the box
        assert tuple(marked[y, x]) == green
    assert tuple(marked[101, 211]) == (60, 60, 60)  # the inside of the box stays the picture
    assert (marked[:10] != 60).any()  # the caption strip
    plain = latency.mark_frame(image, None, "no light found")
    assert not (plain[30:] != 60).any()  # no box below the caption strip
    grey = latency.mark_frame(image[:, :, 0], (200, 90, 24, 24), "light found")
    assert grey.shape == (H, W) and grey[100, 200] == 255


def test_a_bright_patch_that_does_not_follow_the_light_is_refused_and_named() -> None:
    bench = Bench(150.0, brightness=0, lamp_at=(40, 30))  # a lamp in view, the light itself is not
    with pytest.raises(latency.AimError, match="does not follow the light") as caught:
        meter(bench).find_led()
    patch = caught.value.patch
    assert patch is not None and abs(patch.x - 40) <= latency.BLOCK_PX and abs(patch.y - 30) <= latency.BLOCK_PX
    assert caught.value.contrast < latency.MIN_CONTRAST


def test_a_lamp_in_view_does_not_take_the_place_of_the_light() -> None:
    bench = Bench(150.0, lamp_at=(40, 30))
    roi = meter(bench).find_led()
    assert abs(roi.x - 200) <= latency.BLOCK_PX and abs(roi.y - 90) <= latency.BLOCK_PX


def test_a_block_that_changed_once_but_does_not_follow_every_switch_is_refused() -> None:
    # The light obeys the first on/off pair only. The mean change over three pairs (40 grey levels) passes
    # MIN_CONTRAST, so only the per-pair proof refuses it.
    bench = Bench(150.0, light_dies_after=2)
    with pytest.raises(latency.AimError, match="followed 1 of 3") as caught:
        meter(bench).find_led()
    assert caught.value.patch is not None and "does not follow the light" in str(caught.value)


def run(bench: Bench, monkeypatch: pytest.MonkeyPatch, *args: str) -> int:
    """main() on the simulated camera: the configuration and the camera source are the bench's."""
    from types import SimpleNamespace  # noqa: PLC0415

    monkeypatch.setattr(latency, "load", lambda path: SimpleNamespace(camera=None))
    monkeypatch.setattr(latency, "make_source", lambda camera: bench)
    return latency.main(["--config", "unused.yaml", "--gpio", "17", *args], led_factory=lambda pin: bench,
                        meter_factory=lambda source, led: meter(bench))


def test_aim_only_finds_the_light_writes_the_snapshot_and_does_not_measure(
        tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    cv2 = pytest.importorskip("cv2")
    bench, shot = Bench(150.0), tmp_path / "aim.png"
    assert run(bench, monkeypatch, "--aim-only", "--snapshot", str(shot)) == latency.EXIT_OK
    out = capsys.readouterr()
    assert "light found at 192,84 24x24, contrast 60: good" in out.out
    assert "camera latency" not in out.out
    assert bench.switches == 8  # three on/off pairs, then "off" from each close (the bench is both the
    # light and the camera): no measurement switch
    picture = cv2.imread(str(shot))
    assert picture.shape == (H, W, 3)
    assert tuple(picture[96, 192]) == (0, 255, 0)  # the box's left side, on a frame that shows the light on
    assert tuple(picture[96, 204]) == (180, 180, 180)


def test_aim_only_without_the_light_still_writes_the_frame_and_fails(
        tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    cv2 = pytest.importorskip("cv2")
    shot = tmp_path / "aim.png"
    assert run(Bench(150.0, brightness=0), monkeypatch, "--aim-only", "--snapshot", str(shot)) == latency.EXIT_FAILED
    assert "no light found: the LED is not visible" in capsys.readouterr().err
    picture = cv2.imread(str(shot))
    assert picture.shape == (H, W, 3) and (picture[30:] == 60).all()  # the frame, a caption, no box

    lamp = tmp_path / "lamp.jpg"
    bench = Bench(150.0, brightness=0, lamp_at=(40, 30))
    assert run(bench, monkeypatch, "--aim-only", "--snapshot", str(lamp)) == latency.EXIT_FAILED
    assert "does not follow the light: point the camera at the white window" in capsys.readouterr().err
    picture = cv2.imread(str(lamp))
    assert picture[48, 48, 1] > 200 and picture[48, 48, 0] < 80  # the box around the lamp (48,36 .. 71,59)


def test_a_full_run_prints_the_status_line_first_and_the_json_carries_roi_and_contrast(
        tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import json  # noqa: PLC0415

    assert run(Bench(150.0), monkeypatch, "--switches", "20") == latency.EXIT_OK
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "light found at 192,84 24x24, contrast 60: good" and "camera latency" in "".join(lines[1:])
    assert run(Bench(150.0), monkeypatch, "--switches", "20", "--json") == latency.EXIT_OK
    out = capsys.readouterr()
    data = json.loads(out.out)
    assert data["roi"] == {"x": 192, "y": 84, "w": 24, "h": 24, "contrast": 60.0} and data["contrast"] == 60.0
    assert data["latency_ms"] == pytest.approx(150.0, abs=15.0)
    assert "light found at 192,84" in out.err
    assert run(Bench(150.0), monkeypatch, "--aim-only", "--json") == latency.EXIT_OK
    assert json.loads(capsys.readouterr().out)["light_found"] is True


@pytest.mark.parametrize("name", ["aim.bmp2", "aim", "missing-dir/aim.jpg"])
def test_a_bad_snapshot_path_is_refused_before_the_light_is_switched(
        name: str, tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    bench = Bench(150.0)
    assert run(bench, monkeypatch, "--aim-only", "--snapshot", str(tmp_path / name)) == latency.EXIT_CONFIG
    assert "--snapshot" in capsys.readouterr().err
    assert bench.switches == 0 and bench.seq == 0  # no light switch, no frame read


def test_a_snapshot_directory_that_cannot_be_written_is_refused(tmp_path: Any) -> None:
    import os  # noqa: PLC0415

    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        if os.access(locked, os.W_OK):
            pytest.skip("running as a user the permission bits do not stop")
        assert "cannot be written" in (latency.snapshot_problem(locked / "aim.jpg") or "")
    finally:
        locked.chmod(0o700)
    assert latency.snapshot_problem(tmp_path / "aim.JPG") is None


def test_the_aim_view_shows_live_pictures_and_ends_when_the_light_is_seen() -> None:
    bench, shown = Bench(150.0), []
    assert meter(bench).aim(lambda image, box, text: shown.append((bench.t, box, text)), 60.0)
    texts = [text for _, _, text in shown]
    assert texts[0].startswith("looking for") and texts[-1].startswith("AIM GOOD")
    assert any(text.startswith("SEEN 2/3") for text in texts)
    assert shown[-1][1] == (192, 84, 24, 24)
    gaps = [b[0] - a[0] for a, b in itertools.pairwise(shown[:-1])]
    assert min(gaps) > 100 * MS
    assert max(gaps) < 400 * MS  # live, but never faster than the radio needs


def test_the_aim_view_says_when_the_light_is_not_seen_and_gives_up_in_time() -> None:
    bench, shown = Bench(150.0, brightness=3, lamp_at=(20, 20)), []
    assert not meter(bench).aim(lambda image, box, text: shown.append((box, text)), 10.0)
    assert bench.t < 13_000 * MS
    assert shown[-1] == (None, "NOT SEEN: turn the camera to the flashing screen")


def test_a_person_moving_in_the_picture_does_not_pass_the_aim() -> None:
    class Crowd(Bench):
        def read(self, timeout_s: float) -> Frame | None:
            frame = super().read(timeout_s)
            if frame is not None:  # a bright patch somewhere else every 1.5 s, whatever the light does
                spot = random.Random(frame.received_mono_ns // (1500 * MS))
                x, y = spot.randrange(W - 60), spot.randrange(H - 60)
                frame.image[y:y + 60, x:x + 60] = 220
            return frame

    assert not any(meter(Crowd(150.0, brightness=0, seed=n)).aim(lambda *_: None, 60.0) for n in range(3))


def test_a_weak_light_does_not_pass_the_aim() -> None:
    bench, shown = Bench(150.0, brightness=25), []
    assert not meter(bench).aim(lambda image, box, text: shown.append(text), 15.0)
    assert "WEAK" in shown[-1]


def test_the_aim_picture_is_one_small_datagram() -> None:
    cv2 = pytest.importorskip("cv2")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as laptop:
        laptop.bind(("127.0.0.1", 0))
        laptop.settimeout(2.0)
        led = latency.ScreenLed("127.0.0.1", laptop.getsockname()[1])
        led.show(np.random.default_rng(1).integers(0, 255, (720, 1280, 3), dtype=np.uint8), (10, 10, 24, 24), "x")
        data = laptop.recv(65535)
        led.close()
    assert data[:1] == b"J"
    assert cv2.imdecode(np.frombuffer(data[1:], np.uint8), 1).shape == (360, 640, 3)


@pytest.mark.parametrize("args", [["--gpio", "17", "--aim-view", "60"],
                                  ["--screen", "127.0.0.1:5700", "--aim-view", "2"]])
def test_aim_view_needs_a_screen_and_a_sane_time(args: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert latency.main(["--config", "unused.yaml", *args]) == latency.EXIT_CONFIG
    assert "--aim-view needs" in capsys.readouterr().err
