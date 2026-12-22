"""Bench test of video out's UDP path on a Pi (sink udp: VideoOut, the ffmpeg child, udpsend.UdpSender), as a
separate process beside the service: synthetic 1280x720 frames at 15 fps with a noisy patch (so x264 reaches
its 2000 kbit/s cap) and the real overlay header, sent to `--target` for `--seconds`. It never touches the
service, its configuration or the flight controller.

    PYTHONPATH=src nice -n 19 python3 tools/udp_sender_bench.py --target 192.168.144.30:5699 --seconds 60

Prints a JSON line of video out's counters every 5 s and a final one with the CPU of the sender thread, of
this process and of the encoder, the receiver-state log lines and any encoder restart (docs/bench-pi.md)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from typing import Any

import numpy as np

from swarm_payload import logs, overlay
from swarm_payload.config import parse
from swarm_payload.videoout import VideoOut

W, H = 1280, 720
TICK = os.sysconf("SC_CLK_TCK")


def cpu_s(path: str) -> float:
    with open(path) as f:
        fields = f.read().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / TICK


class Keep(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[tuple[str, dict[str, Any]]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.events.append((record.getMessage(), getattr(record, "fields", {})))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--target", required=True, help="<IPv4>:<port>")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--fps", type=float, default=15.0)
    a = ap.parse_args()
    logs.setup("INFO")
    keep = Keep()
    logging.getLogger().addHandler(keep)
    cfg = parse({"node": {"url": "http://127.0.0.1:5000", "token_file": "/nonexistent/token"},
                 "reports": {"subjects": {"red": "red"}}, "status": {"path": None},
                 "video_out": {"enabled": True, "sink": "udp", "udp_target": a.target}}).video_out
    rng = np.random.default_rng(1)
    noise = [rng.integers(0, 255, (H // 3, W // 3, 3), dtype=np.uint8) for _ in range(8)]
    out = VideoOut(cfg, W, H)
    out.start()
    t0 = time.monotonic()
    n, next_print, proc0 = 0, t0 + 5, cpu_s("/proc/self/stat")
    sender_tid: int | None = None
    sender0 = 0.0
    while time.monotonic() - t0 < a.seconds:
        captured = time.monotonic_ns()
        img = np.full((H, W, 3), 60, dtype=np.uint8)
        img[H // 3:H // 3 + H // 3, W // 3:W // 3 + W // 3] = noise[n % 8]
        img[:, (n * 12) % W:(n * 12) % W + 24] = (0, 0, 255)
        age_ns = time.monotonic_ns() - captured
        header = overlay.Header(n, age_ns / 1e6, "live", 1000.0, "SENDER BENCH", time.time_ns() - age_ns)
        out.submit(overlay.draw(img, [], header, in_place=True))
        n += 1
        thread = out.sender._thread if out.sender is not None else None
        if thread is not None and thread.native_id is not None and thread.native_id != sender_tid:
            sender_tid = thread.native_id
            sender0 = cpu_s(f"/proc/self/task/{sender_tid}/stat")
        if time.monotonic() >= next_print:
            stats = out.stats()
            stats.pop("stderr_tail", None)
            print(json.dumps({"t": round(time.monotonic() - t0, 1), **stats}), flush=True)
            next_print += 5
        time.sleep(max(0.0, t0 + n / a.fps - time.monotonic()))
    elapsed = time.monotonic() - t0
    sender_cpu = cpu_s(f"/proc/self/task/{sender_tid}/stat") - sender0 if sender_tid is not None else None
    child = out._child
    encoder_cpu = cpu_s(f"/proc/{child._proc.pid}/stat") if child is not None and hasattr(child, "_proc") else None
    proc_cpu = cpu_s("/proc/self/stat") - proc0
    closed = out.close()
    print(json.dumps({
        "final": True, "elapsed_s": round(elapsed, 1), "frames": n, "close_ok": closed,
        "sender_thread_cpu_pct": None if sender_cpu is None else round(100 * sender_cpu / elapsed, 2),
        "process_cpu_pct": round(100 * proc_cpu / elapsed, 1),
        "encoder_cpu_pct": None if encoder_cpu is None else round(100 * encoder_cpu / elapsed, 1),
        "stats": out.stats(),
        "receiver_events": [f for m, f in keep.events if m == "video-receiver"],
        "encoder_ended": [f for m, f in keep.events if m == "encoder-ended"]}), flush=True)


if __name__ == "__main__":
    main()
