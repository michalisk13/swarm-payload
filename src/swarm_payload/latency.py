"""Measure the camera's delay with an LED: bench step W4 of the camera plan.

An LED on one of this Pi's GPIO pins sits in the camera's view. The tool switches it at random moments and
times, for each switch, the arrival of the first frame that shows it. Both instants are read from this Pi's
monotonic clock, so no clock has to be synchronised. Frames come through the configured camera source, so
the delay measured is the one the service sees (camera, stream, network, decoder).

What one switch gives is "switch -> arrival of the first frame that shows it". The switch falls at a random
point between two captures, so that first frame was captured on average half a frame interval after it:

    latency (capture -> arrival) = median(switch -> arrival) - frame interval / 2

The spread reported is a robust 1-sigma of the same readings. It includes the +-half-frame uncertainty of
where the switch fell, so it overstates the camera's own jitter a little, never understates it.

    python -m swarm_payload.latency --config deploy/config.siyi_a8.yaml --gpio 17

Without an LED: `--screen <laptop address>:5700` with `tools/latency_screen.py` running on a laptop whose
screen fills part of the camera's view (reads 10..40 ms high: see ScreenLed).

Aim check first: `--aim-only --snapshot /tmp/aim.jpg` finds the light, proves that the block found follows
every switch, writes one frame with that block boxed, and exits without measuring. With `--screen`,
`--aim-view 120` first shows the camera's live picture in the laptop's window, with the light boxed and a
line saying whether the camera sees it, until it is seen three times in a row: turn the camera meanwhile.

Wiring: GPIO pin -> resistor (220..1000 ohm) -> LED -> ground. Stop the service or preview first: it holds
the camera stream. Publishes nothing and changes nothing but the LED pin.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import random
import socket
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .cameras import make_source
from .config import ConfigError, load
from .model import Frame, FrameSource

EXIT_OK, EXIT_FAILED, EXIT_CONFIG = 0, 1, 2
NS = 1_000_000_000
BLOCK_PX = 24  # the LED is looked for in blocks of this size
MIN_CONTRAST = 12.0  # grey levels (0..255) between LED on and off in its block; below it the LED is not seen
SETTLE_S = 0.6  # after a switch, frames this old show the new state for sure (bounds: a 600 ms camera delay)
MAX_WAIT_S = 1.5  # a switch no frame shows within this is counted as missed
MIN_VALID_FRACTION = 0.8
RP1_LABEL = "pinctrl-rp1"  # the Pi 5's header pins
BRIGHT_PATCH = 40.0  # grey levels above the picture's median: a block this bright is named when no light is found
GOOD_CONTRAST = 3 * MIN_CONTRAST  # below it the light is found, but reported as weak
AIM_WIDTH_PX = 640  # the live aim picture sent to the laptop, small enough for one datagram
AIM_MAX_BYTES = 60_000
AIM_PERIOD_NS = NS // 7  # at most this often: aiming by eye needs no more, and Wi-Fi carries it easily
AIM_PAIRS = 3  # on/off pairs in a row that must find the light in one place before the aim is called good
SNAPSHOT_SUFFIXES = (".jpg", ".jpeg", ".png")
NOT_FOLLOWING = ("the camera sees a bright patch, but it does not follow the light: point the camera at the "
                 "white window (or the LED)")


class Led(Protocol):
    def set(self, on: bool) -> None: ...

    def close(self) -> None: ...


class GpioLed:
    """A header pin of the Pi 5 through libgpiod (python3-libgpiod 2.x, in Raspberry Pi OS)."""

    def __init__(self, line: int) -> None:
        import gpiod  # type: ignore[import-not-found]  # noqa: PLC0415  (only on the Pi)
        from gpiod.line import Direction, Value  # type: ignore[import-not-found]  # noqa: PLC0415

        self._on, self._off = Value.ACTIVE, Value.INACTIVE
        self._line = line
        chips = sorted(Path("/dev").glob("gpiochip*"))
        path = next((str(p) for p in chips if self._label(gpiod, p) == RP1_LABEL), None)
        if path is None:
            raise OSError(f"no GPIO chip labelled {RP1_LABEL} (is this a Raspberry Pi 5?)")
        settings = gpiod.LineSettings(direction=Direction.OUTPUT, output_value=Value.INACTIVE)
        self._request = gpiod.request_lines(path, consumer="swarm-payload-latency", config={line: settings})

    @staticmethod
    def _label(gpiod: Any, path: Path) -> str | None:
        try:
            with gpiod.Chip(str(path)) as chip:
                return str(chip.get_info().label)
        except OSError:
            return None

    def set(self, on: bool) -> None:
        self._request.set_value(self._line, self._on if on else self._off)

    def close(self) -> None:
        self.set(False)
        self._request.release()


class ScreenLed:
    """No LED at hand: a laptop screen in the camera's view is the light. Each switch is one UDP datagram
    to `tools/latency_screen.py` on the laptop, which turns its window white or black.

    Less exact than a GPIO LED: the datagram's travel, the laptop drawing the window and the panel showing
    it all happen after the switch is timed, and are counted as camera delay. That is typically 10..40 ms,
    always in the same direction (the camera looks slower than it is), and it is not measured here."""

    def __init__(self, host: str, port: int) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._peer = (host, port)

    def set(self, on: bool) -> None:
        self._sock.sendto(b"1" if on else b"0", self._peer)

    def show(self, image: Any, box: tuple[int, int, int, int] | None, text: str) -> None:
        """One aim picture to the laptop: "J" and a small JPEG. Best effort: a lost picture is only a skipped one."""
        import cv2  # noqa: PLC0415  (with the camera path's dependencies)

        height, width = image.shape[:2]
        k = AIM_WIDTH_PX / width
        small = cv2.resize(image, (AIM_WIDTH_PX, max(1, round(height * k))), interpolation=cv2.INTER_AREA)
        near = None if box is None else (round(box[0] * k), round(box[1] * k), round(box[2] * k), round(box[3] * k))
        marked = mark_frame(small, near, text, text_size=1.5)  # readable from where the camera is being turned
        for quality in (60, 30, 10):  # a busy picture is sent coarser rather than not at all
            done, jpeg = cv2.imencode(".jpg", marked, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if done and len(jpeg) <= AIM_MAX_BYTES:
                self._sock.sendto(b"J" + jpeg.tobytes(), self._peer)
                return

    def close(self) -> None:
        try:
            self.set(False)
        finally:
            self._sock.close()


def _screen_target(text: str) -> tuple[str, int]:
    host, _, port = text.rpartition(":")
    try:
        address = ipaddress.IPv4Address(host)
        number = int(port)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not <IPv4 address>:<port>") from None
    if not 1024 <= number <= 65535 or address.is_multicast or address.is_unspecified:
        raise argparse.ArgumentTypeError(f"{text!r}: a unicast address and a port within 1024..65535")
    return str(address), number


@dataclass(frozen=True)
class Roi:
    x: int
    y: int
    size: int
    off_level: float
    on_level: float

    @property
    def contrast(self) -> float:
        return self.on_level - self.off_level

    def level(self, image: Any) -> float:
        return float(image[self.y:self.y + self.size, self.x:self.x + self.size].mean())

    def shows_on(self, image: Any) -> bool:
        return self.level(image) > (self.on_level + self.off_level) / 2


@dataclass(frozen=True)
class Result:
    switches: int
    missed: int
    frame_interval_ms: float
    switch_to_arrival_ms: tuple[float, ...]

    @property
    def valid(self) -> int:
        return len(self.switch_to_arrival_ms)

    @property
    def median_ms(self) -> float:
        return statistics.median(self.switch_to_arrival_ms)

    @property
    def latency_ms(self) -> float:
        return self.median_ms - self.frame_interval_ms / 2

    @property
    def sigma_ms(self) -> float:
        """1.4826 x the median absolute deviation: a 1-sigma that a few late frames do not inflate."""
        median = self.median_ms
        return 1.4826 * statistics.median(abs(v - median) for v in self.switch_to_arrival_ms)

    def percentile(self, p: float) -> float:
        ordered = sorted(self.switch_to_arrival_ms)
        return ordered[min(len(ordered) - 1, max(0, round(p / 100 * (len(ordered) - 1))))]

    def as_json(self) -> dict[str, Any]:
        return {"switches": self.switches, "valid": self.valid, "missed": self.missed,
                "frame_interval_ms": round(self.frame_interval_ms, 2),
                "switch_to_arrival_ms": {"median": round(self.median_ms, 1), "p5": round(self.percentile(5), 1),
                                         "p95": round(self.percentile(95), 1)},
                "latency_ms": round(self.latency_ms, 1), "latency_sigma_ms": round(self.sigma_ms, 1)}


class MeasureError(RuntimeError):
    """The measurement cannot be trusted (LED not seen, too many switches missed, no frames)."""


class AimError(MeasureError):
    """The light was not found. `contrast` is the largest change seen between on and off; `patch` is the
    block the search ended on when there is one worth showing (a bright block that does not follow)."""

    def __init__(self, message: str, contrast: float, patch: Roi | None = None) -> None:
        super().__init__(message)
        self.contrast, self.patch = contrast, patch


class Meter:
    def __init__(self, source: FrameSource, led: Led, *, now_ns: Callable[[], int] = time.monotonic_ns,
                 sleep: Callable[[float], None] = time.sleep, rng: random.Random | None = None) -> None:
        self.source, self.led, self.now_ns, self.sleep = source, led, now_ns, sleep
        self.rng = rng or random.Random()
        self.arrivals: list[int] = []
        self._shown_ns = 0  # arrival of the last picture the aim view showed
        self.picture: Any = None  # the latest frame taken with the light on and settled: the aim snapshot

    def _frame(self, timeout_s: float = 1.0) -> Frame:
        deadline = self.now_ns() + round(timeout_s * NS)
        while self.now_ns() < deadline:
            frame = self.source.read(0.2)
            if frame is not None:
                self.arrivals.append(frame.received_mono_ns)
                return frame
        raise MeasureError(f"no frame from the camera for {timeout_s:g} s")

    def _interval_s(self) -> float:
        gaps = [b - a for a, b in zip(self.arrivals, self.arrivals[1:], strict=False) if b > a]
        return statistics.median(gaps) / NS if gaps else 0.04

    def _steady(self, on: bool, frames: int) -> Any:
        """The mean grey picture of `frames` frames taken once the LED state has reached the camera."""
        self.led.set(on)
        switched = self.now_ns()
        total: Any = None
        count = 0
        while count < frames:
            frame = self._frame()
            if frame.received_mono_ns - switched < SETTLE_S * NS:
                continue
            if on:
                self.picture = frame.image
            grey = _grey(frame.image)
            total = grey if total is None else total + grey
            count += 1
        return total / count

    def find_led(self, rounds: int = 3, frames: int = 5) -> Roi:
        """The block of the picture that follows the LED, from `rounds` on/off pairs.

        The block is the one whose mean change over the pairs is largest, and it must also be on the right
        side of its own threshold in every single pair: a mean alone is passed by one large change that
        had nothing to do with the light (a lamp switched once, a hand through the picture)."""
        pairs = [(self._steady(True, frames), self._steady(False, frames)) for _ in range(rounds)]
        on_mean = sum(on for on, _ in pairs) / rounds
        off_mean = sum(off for _, off in pairs) / rounds
        best = _best_block(on_mean - off_mean)
        if best is None or best[0] < MIN_CONTRAST:
            seen = 0.0 if best is None else best[0]
            bright = _best_block(on_mean - float(_median(on_mean)))
            if bright is not None and bright[0] >= BRIGHT_PATCH:
                raise AimError(f"{NOT_FOLLOWING}. The picture changes by at most {seen:.1f} grey levels between "
                               f"on and off (need {MIN_CONTRAST:g})", seen, _roi(bright, off_mean, on_mean))
            raise AimError(f"the LED is not visible: the picture changes by at most {seen:.1f} grey levels "
                           f"between on and off (need {MIN_CONTRAST:g}). Move it closer to the lens, check "
                           "the wiring and the pin, or dim the room", seen)
        roi = _roi(best, off_mean, on_mean)
        followed = sum(roi.shows_on(on) and not roi.shows_on(off) for on, off in pairs)
        if followed < rounds:
            raise AimError(f"{NOT_FOLLOWING}. The block at {roi.x},{roi.y} followed {followed} of {rounds} "
                           "on/off switches", roi.contrast, roi)
        return roi

    def _shown_phase(self, on: bool, roi: Roi | None, text: str,
                     show: Callable[[Any, tuple[int, int, int, int] | None, str], None], frames: int = 4) -> Any:
        """`_steady`, with the live picture handed to `show` meanwhile."""
        self.led.set(on)
        switched = self.now_ns()
        settled: list[Any] = []
        while len(settled) < frames:
            frame = self._frame()
            if frame.received_mono_ns - self._shown_ns >= AIM_PERIOD_NS:
                self._shown_ns = frame.received_mono_ns
                show(frame.image, None if roi is None else (roi.x, roi.y, roi.size, roi.size), text)
            if frame.received_mono_ns - switched >= SETTLE_S * NS:
                settled.append(_grey(frame.image))
                if on:
                    self.picture = frame.image
        return sum(settled) / frames

    def aim(self, show: Callable[[Any, tuple[int, int, int, int] | None, str], None], timeout_s: float) -> bool:
        """Blinks the light and hands the live picture to `show`, until the light is found in one place in
        AIM_PAIRS pairs in a row (True) or `timeout_s` is over (False). Judges with find_led's own limits."""
        deadline = self.now_ns() + round(timeout_s * NS)
        roi: Roi | None = None
        streak = 0
        text = "looking for the flashing screen"
        while self.now_ns() < deadline:
            on_mean, off_mean = (self._shown_phase(on, roi, text, show) for on in (True, False))
            change = on_mean - off_mean
            # The place found before must follow this pair too. A person moving in the picture changes it as much
            # as the light does, but not bright with "on" and dark with "off" in one place, pair after pair.
            if roi is not None:
                area = (slice(roi.y, roi.y + roi.size), slice(roi.x, roi.x + roi.size))
                if float(change[area].mean()) < MIN_CONTRAST:
                    roi, streak = None, 0
            if roi is None:
                best = _best_block(change)
                if best is None or best[0] < MIN_CONTRAST:
                    text = "NOT SEEN: turn the camera to the flashing screen"
                    continue
                roi = _roi(best, off_mean, on_mean)
            else:
                roi = _roi((0.0, roi.x, roi.y), off_mean, on_mean)
            streak += 1
            good = roi.contrast >= GOOD_CONTRAST
            share = 100.0 * float((change >= MIN_CONTRAST).mean())
            text = (f"SEEN {min(streak, AIM_PAIRS)}/{AIM_PAIRS}, contrast {roi.contrast:.0f} "
                    f"{'good' if good else 'WEAK: move closer'}, fills {share:.0f} %")
            if streak >= AIM_PAIRS and good:
                show(self.picture, (roi.x, roi.y, roi.size, roi.size), "AIM GOOD: keep the camera and the screen still")
                return True
        return False

    def measure(self, roi: Roi, switches: int, gap_s: tuple[float, float] = (0.7, 1.3)) -> Result:
        delays: list[float] = []
        missed = 0
        state = False
        self.arrivals.clear()
        for _ in range(switches):
            wait_until = self.now_ns() + round(self.rng.uniform(*gap_s) * NS)
            while self.now_ns() < wait_until:
                self._frame()  # keeps the source drained, so the next frame read is a fresh one
            # That loop ends on a frame's arrival, so a switch made here would always fall at the same point
            # between two exposures and every reading would carry the same error (up to a frame interval).
            # A further wait, uniform over two frame intervals, puts the switch anywhere between exposures.
            self.sleep(self.rng.uniform(0.0, 2 * self._interval_s()))
            state = not state
            self.led.set(state)
            switched = self.now_ns()
            while True:
                frame = self._frame()
                if frame.received_mono_ns < switched:
                    continue
                if roi.shows_on(_grey(frame.image)) == state:
                    delays.append((frame.received_mono_ns - switched) / 1e6)
                    break
                if frame.received_mono_ns - switched > MAX_WAIT_S * NS:
                    missed += 1
                    break
        if len(delays) < 2 or len(delays) < MIN_VALID_FRACTION * switches:
            raise MeasureError(f"only {len(delays)} of {switches} switches were seen within {MAX_WAIT_S:g} s")
        return Result(switches, missed, self._interval_s() * 1e3, tuple(delays))


def _best_block(picture: Any) -> tuple[float, int, int] | None:
    """(mean, x, y) of the BLOCK_PX block with the largest mean; None for a picture smaller than a block."""
    height, width = picture.shape
    best: tuple[float, int, int] | None = None
    step = BLOCK_PX // 2
    for y in range(0, height - BLOCK_PX + 1, step):
        for x in range(0, width - BLOCK_PX + 1, step):
            value = float(picture[y:y + BLOCK_PX, x:x + BLOCK_PX].mean())
            if best is None or value > best[0]:
                best = (value, x, y)
    return best


def _roi(block: tuple[float, int, int], off_mean: Any, on_mean: Any) -> Roi:
    _, x, y = block
    area = (slice(y, y + BLOCK_PX), slice(x, x + BLOCK_PX))
    return Roi(x, y, BLOCK_PX, float(off_mean[area].mean()), float(on_mean[area].mean()))


def _median(picture: Any) -> float:
    import numpy as np  # noqa: PLC0415  (with the camera path's dependencies, as cv2)

    return float(np.median(picture))


def mark_frame(image: Any, box: tuple[int, int, int, int] | None, text: str, text_size: float = 0.7) -> Any:
    """A copy of `image` (BGR or grey, same shape) with `box` (x, y, width, height) outlined and `text`
    on a dark strip along the top. Pure: the frame given is not changed."""
    import cv2  # noqa: PLC0415  (only with the camera path's dependencies)

    marked = image.copy()
    height, width = marked.shape[:2]
    colour = (0, 255, 0) if marked.ndim == 3 else (255, 255, 255)
    white, black = (255, 255, 255), (0, 0, 0)  # OpenCV takes the first value for a grey picture
    if box is not None:
        x, y, w, h = box
        cv2.rectangle(marked, (x, y), (x + w - 1, y + h - 1), colour, 2)
    scale = max(0.35, width / 1280 * text_size)
    strip = min(height, round(34 * scale) + 6)
    cv2.rectangle(marked, (0, 0), (width - 1, strip - 1), black, -1)
    cv2.putText(marked, text, (4, strip - 6), cv2.FONT_HERSHEY_SIMPLEX, scale, white, 1, cv2.LINE_AA)
    return marked


def write_snapshot(path: Path, image: Any, box: tuple[int, int, int, int] | None, text: str) -> None:
    import cv2  # noqa: PLC0415

    if not cv2.imwrite(str(path), mark_frame(image, box, text)):
        raise OSError(f"could not write the snapshot {path}")


def snapshot_problem(path: Path) -> str | None:
    """Why `path` cannot be written as a snapshot, or None. Checked before the light is touched."""
    if path.suffix.lower() not in SNAPSHOT_SUFFIXES:
        return f"--snapshot {path}: the name must end in one of {', '.join(SNAPSHOT_SUFFIXES)}"
    folder = path.parent
    if not folder.is_dir():
        return f"--snapshot {path}: the directory {folder} does not exist"
    if path.is_dir() or not os.access(folder, os.W_OK | os.X_OK) or (path.exists() and not os.access(path, os.W_OK)):
        return f"--snapshot {path}: cannot be written there"
    return None


def aim_line(roi: Roi) -> str:
    quality = "good" if roi.contrast >= GOOD_CONTRAST else f"weak (good from {GOOD_CONTRAST:g})"
    return f"light found at {roi.x},{roi.y} {roi.size}x{roi.size}, contrast {roi.contrast:.0f}: {quality}"


def _grey(image: Any) -> Any:
    """A float grey picture from a BGR or grey frame (the mean of the channels: any LED colour counts)."""
    array = image.astype("float32")
    return array.mean(axis=2) if array.ndim == 3 else array


def report(result: Result, roi: Roi) -> str:
    r = result
    return "\n".join((
        f"LED found at x {roi.x} y {roi.y} ({roi.size} px block), {roi.contrast:.0f} grey levels between on and off",
        f"switches          {r.valid} seen of {r.switches} ({r.missed} missed)",
        f"frame interval    {r.frame_interval_ms:.1f} ms ({1000 / r.frame_interval_ms:.1f} fps)",
        f"switch -> arrival median {r.median_ms:.0f} ms (5 % {r.percentile(5):.0f}, 95 % {r.percentile(95):.0f})",
        f"camera latency    {r.latency_ms:.0f} ms  (median minus half a frame interval)",
        f"its 1-sigma       {r.sigma_ms:.0f} ms",
        "for the config    camera.rtsp.latency_ms: "
        f"{round(r.latency_ms)}   latency_sigma_ms: {max(1, round(r.sigma_ms))}",
    ))


def _roi_json(roi: Roi) -> dict[str, Any]:
    return {"x": roi.x, "y": roi.y, "w": roi.size, "h": roi.size, "contrast": round(roi.contrast, 1)}


def _snapshot(path: Path | None, picture: Any, roi: Roi | None, text: str) -> None:
    """Writes the marked frame when one was asked for; says so on stderr either way it ends."""
    if path is None:
        return
    if picture is None:
        print("swarm-payload latency: no snapshot: the camera gave no frame", file=sys.stderr)
        return
    try:
        write_snapshot(path, picture, None if roi is None else (roi.x, roi.y, roi.size, roi.size), text)
    except (OSError, ImportError) as error:
        print(f"swarm-payload latency: no snapshot: {error}", file=sys.stderr)
        return
    print(f"snapshot written: {path}", file=sys.stderr, flush=True)


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="swarm-payload-latency", description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    light = parser.add_mutually_exclusive_group(required=True)
    light.add_argument("--gpio", type=int, metavar="N", help="the LED's GPIO number (BCM), e.g. 17")
    light.add_argument("--screen", type=_screen_target, metavar="IP:PORT",
                       help="no LED: a laptop running tools/latency_screen.py (reads 10..40 ms high)")
    parser.add_argument("--switches", type=int, default=200, help="LED switches to time (default %(default)s)")
    parser.add_argument("--json", action="store_true", help="print one JSON object")
    parser.add_argument("--snapshot", type=Path, metavar="PATH",
                        help="write one frame (.jpg or .png) with the light found boxed: what the camera sees")
    parser.add_argument("--aim-only", action="store_true",
                        help="find the light, prove it follows the switches, then exit without measuring")
    parser.add_argument("--aim-view", type=float, metavar="SECONDS", default=None,
                        help="with --screen: first show the camera's live picture in the laptop's window until it "
                             "sees the light, at most this long")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, *, led_factory: Callable[[int], Led] = GpioLed,  # noqa: PLR0915
         meter_factory: Callable[[FrameSource, Led], Meter] = Meter) -> int:
    args = _arguments(argv)
    if (args.gpio is not None and not 2 <= args.gpio <= 27) or not 10 <= args.switches <= 5000:
        print("swarm-payload latency: --gpio must be within 2..27 and --switches within 10..5000", file=sys.stderr)
        return EXIT_CONFIG
    if args.aim_view is not None and (not args.screen or not 5 <= args.aim_view <= 900):
        print("swarm-payload latency: --aim-view needs --screen and 5..900 seconds", file=sys.stderr)
        return EXIT_CONFIG
    problem = None if args.snapshot is None else snapshot_problem(args.snapshot)
    if problem is not None:
        print(f"swarm-payload latency: {problem}", file=sys.stderr)
        return EXIT_CONFIG
    try:
        cfg = load(args.config)
    except ConfigError as error:
        print(f"swarm-payload latency: {error}", file=sys.stderr)
        return EXIT_CONFIG
    try:
        led: Led = ScreenLed(*args.screen) if args.screen else led_factory(args.gpio)
    except (ImportError, OSError, ValueError) as error:
        print(f"swarm-payload latency: cannot drive the light: {type(error).__name__}: {error}", file=sys.stderr)
        return EXIT_CONFIG
    source = make_source(cfg.camera)
    meter: Meter | None = None
    try:
        source.open()
        meter = meter_factory(source, led)
        if args.aim_view is not None and isinstance(led, ScreenLed):
            if not meter.aim(led.show, args.aim_view):
                raise MeasureError(f"the camera did not see the flashing screen within {args.aim_view:g} s")
            time.sleep(2.0)  # the laptop drops the picture and gives the whole window to the light
        # find_led is also the blink proof: three on/off pairs, and the block must follow each one.
        roi = meter.find_led()
        _snapshot(args.snapshot, meter.picture, roi, aim_line(roi))
        print(aim_line(roi), file=sys.stderr if args.json else sys.stdout, flush=True)
        if args.aim_only:
            if args.json:
                print(json.dumps({"light_found": True, "contrast": round(roi.contrast, 1), "roi": _roi_json(roi)},
                                 sort_keys=True))
            return EXIT_OK
        print(f"timing {args.switches} switches (about {args.switches} s)", file=sys.stderr, flush=True)
        result = meter.measure(roi, args.switches)
    except AimError as error:
        caption = f"no light found: contrast {error.contrast:.0f}, need {MIN_CONTRAST:g}"
        if error.patch is not None:
            caption += "; the boxed patch does not follow the light"
        _snapshot(args.snapshot, meter.picture if meter else None, error.patch, caption)
        print(f"swarm-payload latency: no light found: {error}", file=sys.stderr)
        return EXIT_FAILED
    except (MeasureError, OSError, TimeoutError) as error:
        print(f"swarm-payload latency: {error}", file=sys.stderr)
        return EXIT_FAILED
    except KeyboardInterrupt:
        print("swarm-payload latency: interrupted", file=sys.stderr)
        return EXIT_FAILED
    finally:
        led.close()
        source.close()
    print(json.dumps({**result.as_json(), "contrast": round(roi.contrast, 1), "roi": _roi_json(roi)},
                     sort_keys=True) if args.json else report(result, roi))
    if args.screen:
        print("note: measured with a laptop screen, not an LED: the figure includes the laptop's own drawing "
              "and display delay (typically 10..40 ms), so the camera's latency is that much lower",
              file=sys.stderr if args.json else sys.stdout)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
