"""Detector backends: a scripted mock and the factory. The Hailo backend lives in `hailo.py`."""

from __future__ import annotations

from collections.abc import Callable

from .config import DetectorConfig
from .model import Detection, Detector, Frame


class MockDetector:
    """One centred box every `every_n` frames, or whatever `script` returns (tests inject faults here)."""

    name = "mock"

    def __init__(self, cfg: DetectorConfig, script: Callable[[Frame], list[Detection]] | None = None) -> None:
        self.cfg = cfg.mock
        self.script = script
        self.opened = 0
        self.closed = 0
        self._is_open = False

    def open(self) -> None:
        self.opened += 1
        self._is_open = True

    def detect(self, frame: Frame) -> list[Detection]:
        if not self._is_open:
            raise RuntimeError("mock detector is closed")
        if self.script is not None:
            return self.script(frame)
        if frame.seq % self.cfg.every_n:
            return []
        w, h = frame.width, frame.height
        return [Detection(self.cfg.label, self.cfg.confidence, 0.45 * w, 0.45 * h, 0.55 * w, 0.55 * h)]

    def close(self) -> None:
        self.closed += 1
        self._is_open = False


def make_detector(cfg: DetectorConfig) -> Detector:
    if cfg.backend == "hailo":
        from .hailo import HailoDetector  # noqa: PLC0415  (imports numpy; only on the Pi)

        return HailoDetector(cfg.hailo)
    return MockDetector(cfg)
