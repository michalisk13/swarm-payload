from __future__ import annotations

import threading

from swarm_payload.framequeue import FrameQueue
from swarm_payload.model import Frame


def frame(seq: int) -> Frame:
    return Frame(seq, seq, seq, "frame_start", 10, 10, None)


def test_overflow_drops_the_oldest_and_counts() -> None:
    q = FrameQueue(3)
    for i in range(1, 8):
        q.put(frame(i))
    assert q.dropped_oldest == 4 and q.put_count == 7 and q.depth() == 3
    assert [f.seq for f in (q.get(0), q.get(0), q.get(0))] == [5, 6, 7]  # type: ignore[union-attr]
    assert q.get(0.01) is None


def test_get_wakes_on_put() -> None:
    q = FrameQueue(1)
    threading.Timer(0.05, q.put, args=(frame(1),)).start()
    got = q.get(2.0)
    assert got is not None and got.seq == 1
