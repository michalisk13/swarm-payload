"""Run this app's guidance stream client against the swarm repo's conformance harness.

The harness (swarm-orchestrator `python -m swarm.vision_harness`, docs/api/guidance-harness.md) plays the node.
This program plays the camera and the detector: a simulated target pad at 25 fps whose frames are 20 ms old
with a capture sigma of 500 us, NOT the timing of any real camera. Everything behind it is the service's own
code: GuidanceLink, Session, the mapping and the WebSocket client.

    python -m swarm.vision_harness --token-file tokens.txt --camera-id front --scenario all --report report.json
    PYTHONPATH=src python tools/guidance_harness_app.py --url http://127.0.0.1:PORT --token-file tokens.txt

As the service runs it, the app declares `target_servo` alone and proposes nothing unasked. Most scenarios
grant a `follow` lock on a candidate the app proposed by itself, which such an app never does: they cannot
pass. `--all-tasks` declares `follow` too and proposes unasked, only to take the same client code through
those scenarios; the service cannot be configured to do it. It ends when the harness says `harness-complete`
or goes away. A 128 ms / 25 ms camera can be played with `--age-ms` and `--sigma-us`.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from swarm_payload.config import parse
from swarm_payload.guidance import TASK, Hello
from swarm_payload.guidance_link import GuidanceLink
from swarm_payload.health import Health
from swarm_payload.metrics import Metrics
from swarm_payload.model import Detection, Frame
from swarm_payload.node import TokenSource
from swarm_payload.publisher import NodeContext
from swarm_payload.reports import CameraModel

WIDTH, HEIGHT, FPS = 1280, 720, 25.0
GONE_S = 20.0  # the harness has ended


def declared_camera(url: str, token: str) -> dict[str, Any]:
    request = urllib.request.Request(f"{url}/api/v2/self/cameras", headers={"Authorization": f"Bearer {token}"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=5) as answer:
        camera: dict[str, Any] = json.loads(answer.read())["cameras"][0]
    camera["intrinsics"] = {"width_px": WIDTH, "height_px": HEIGHT, **camera["intrinsics"]}
    return camera


def scene_frame(link: GuidanceLink, args: argparse.Namespace, seq: int, now: int) -> tuple[Frame, list[Detection]]:
    """The simulated frame, shaped by the running scenario's scene (times from lock_granted)."""
    session = link.session
    scene: dict[str, Any] = (session.welcome.get("harness") or {}).get("scene") or {} if session is not None else {}
    lock = session.lock if session is not None else None
    since_ms = (now - lock.granted_ns) / 1e6 if lock is not None else -1.0

    def due(key: str) -> bool:
        return key in scene and lock is not None and since_ms >= scene[key]

    sigma = args.sigma_us
    if due("degrade_sigma_after_ms") and not due("recover_sigma_after_ms"):
        sigma = int(scene["degraded_sigma_us"])
    # Re-identified: the target jumps further than the association gate, so the client sees another object.
    x = 1000.0 if due("reidentify_after_ms") else 560.0 + 40.0 * ((seq % 50) / 50)
    seen = not due("lose_target_after_ms")
    frame = Frame(seq, now - int(args.age_ms * 1e6), now, "frame_start", WIDTH, HEIGHT, None, 0, sigma)
    return frame, [Detection("red", 0.9, x - 40, 320, x + 40, 400)] if seen else []


def main() -> int:
    parser = argparse.ArgumentParser(description="This app's guidance client against the conformance harness")
    parser.add_argument("--url", required=True, help="http://127.0.0.1:PORT of the harness")
    parser.add_argument("--token-file", type=Path, required=True, help="the harness's; its first token is used")
    parser.add_argument("--all-tasks", action="store_true", help="also declare follow and propose unasked")
    parser.add_argument("--age-ms", type=float, default=20.0)
    parser.add_argument("--sigma-us", type=int, default=500)
    args = parser.parse_args()
    token = args.token_file.read_text().split()[0]
    camera = declared_camera(args.url, token)
    cfg = parse({"node": {"url": args.url}, "camera": {"camera_id": camera["id"], "fps": FPS},
                 "reports": {"subjects": {"red": "red"}}, "guidance": {"enabled": True}})
    health = Health(time.monotonic)
    context = NodeContext()
    context.set(CameraModel.from_api(camera), None)
    hello = Hello("harness-driver", camera["id"], FPS, ("red",), (TASK, "follow") if args.all_tasks else (TASK,))
    link = GuidanceLink(cfg, TokenSource(token), context, health, Metrics(), time.monotonic_ns, hello=hello,
                        propose=args.all_tasks)
    stop = threading.Event()

    def worker() -> None:
        while not stop.is_set():
            link.step()
            session = link.session
            if session is not None and session.lock is not None:
                after = ((session.welcome.get("harness") or {}).get("scene") or {}).get("release_after_ms")
                if after is not None and time.monotonic_ns() - session.lock.granted_ns >= after * 1e6:
                    link.release("user-cancel")
        link.close()

    thread = threading.Thread(target=worker)
    thread.start()
    seq, last_open = 0, time.monotonic()
    try:
        while time.monotonic() - last_open < GONE_S:
            time.sleep(1 / FPS)
            status = link.status()
            if status["connected"]:
                last_open = time.monotonic()
            elif "harness-complete" in str(status["last_failure"]):
                break
            seq += 1
            now = time.monotonic_ns()
            frame, detections = scene_frame(link, args, seq, now)
            link.show(frame, detections, True, now, now)
    finally:
        stop.set()
        thread.join()
    json.dump(health.snapshot(), sys.stdout, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
