"""A bounded frame queue that drops the oldest frame when full, and counts every drop.

The camera must never block on a slow detector (it would age every later frame), and a detector
working through a backlog reports stale scenes. Dropping the oldest keeps the newest frames moving.
"""

from __future__ import annotations

import threading
from collections import deque

from .model import Frame


class FrameQueue:
    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._frames: deque[Frame] = deque()
        self._capacity = capacity
        self._cond = threading.Condition()
        self.put_count = 0
        self.dropped_oldest = 0

    def put(self, frame: Frame) -> None:
        with self._cond:
            if len(self._frames) >= self._capacity:
                self._frames.popleft()
                self.dropped_oldest += 1
            self._frames.append(frame)
            self.put_count += 1
            self._cond.notify()

    def get(self, timeout_s: float) -> Frame | None:
        with self._cond:
            if not self._frames:
                self._cond.wait(timeout_s)
            return self._frames.popleft() if self._frames else None

    def depth(self) -> int:
        with self._cond:
            return len(self._frames)

    def clear(self) -> int:
        with self._cond:
            n = len(self._frames)
            self._frames.clear()
            return n
