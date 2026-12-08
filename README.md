# swarm-payload

Onboard payload software for the swarm drones (Raspberry Pi 5, Raspberry Pi OS trixie, Python 3.13,
Hailo-8). Phase 1 is a target detector: it finds targets in the front camera's frames and reports them
to the swarm through the node's local **API v2 for onboard apps** (2.0.0-beta.2) as
`bearing_sighting.v1` reports.

**The app measures and reports; the swarm decides; the drone's own gateway flies.** It talks only to
the node's loopback API with an `app`-scope token. It never opens the flight controller's port or any
serial device, never sends a command, and opens no listening socket.

## How the pieces fit

```
 front camera ─> FrameQueue ─> detector ─> Publisher ──────────────> node API v2 (127.0.0.1)
 (picamera2 |   (bounded,     (hailo |    latest-wins per subject,   GET  /pose?at_mono_ns=  (skip if none)
  video |        drop-oldest,  mock)      paced, rate-budgeted,      POST /reports           (bearing_sighting.v1)
  synthetic)     counted)                 retried with one key
                                          Watcher ─ picture, cameras, event stream ─────────┘
 supervisor (main thread): readiness, status file, systemd notify + watchdog, clean shutdown
```

| Module | Role |
|---|---|
| `model.py` | `Frame`, `Detection`, `Sighting`; the `FrameSource` and `Detector` Protocols |
| `config.py` | the one YAML file, validated whole into frozen dataclasses (unknown keys, repeated keys and out-of-range values refused) |
| `cameras.py` | picamera2 (capture time = `SensorTimestamp`, CLOCK_MONOTONIC), video file, synthetic; camera selection by libcamera Id or sensor model |
| `framequeue.py` | bounded drop-oldest queue: the camera never waits for the detector |
| `detectors.py`, `hailo.py` | mock detector; YOLOv8 `.hef` on the Hailo-8 (NMS on chip, letterbox, class-count cross-check) |
| `reports.py` | **the report mapping**: pixels to API angles with the declared intrinsics, the `bearing_sighting.v1` body |
| `node.py` | the API v2 boundary: the vendored client, problem+json as one `Problem`, a token bucket |
| `publisher.py` | pose check at the capture time, pacing, retries (same `Idempotency-Key` and body), refusal handling |
| `watcher.py` | mission subjects, the declared camera and its mount check, the event stream (resumed after every end) |
| `pipeline.py` | camera and detector stages: each owns, reopens and releases its device; failures degrade, never crash |
| `app.py`, `health.py` | supervision, readiness reasons and counters, status file, sd_notify |
| `_vendor/swarm_apps_v2.py` | the generated API v2 client, byte for byte from the swarm repo (`VENDORED.md`) |

### Times

- **Capture time** (source): the camera's `SensorTimestamp` (frame start, CLOCK_MONOTONIC), sent as
  `captured_at.mono_ns` with `basis: frame_start`. Sources without a sensor stamp say `arrival`, and
  the node widens its timing sigma accordingly.
- **Receipt time**: when this process got the frame; frame freshness (`max_frame_age_s`) is judged on it.
- **Pose**: `GET /api/v2/pose?at_mono_ns=<capture>` after `pose_wait_ms` (the node needs the next pose
  sample after the capture to interpolate). The node never extrapolates; a frame with no pose is
  skipped and counted (`skipped:pose-unavailable:<reason>`). The node pairs the bearing with its own
  pose and the camera mount it declares.
- All local deadlines (pacing, back-off, report deadlines) are on the monotonic clock.

### Reports and the radio

Per subject only the newest sighting is published, at most every `min_interval_s` (2 s), least
recently published subject first: the radio carries about 0.76 fact frames/s per drone and a newer
version replaces a queued one anyway (API v2 §5.4). All requests share `requests_per_s` (4/s), far under
API v2's 20 reads/s and 10 publishes/s. 429/503 and lost answers are retried with the **same key and
body** after `retry_after_ms`/`Retry-After` (doubling, capped at 30 s) until the report's deadline;
other refusals are final and counted (`refused:<code>`); 401/403/409 pause publishing and degrade
readiness until a publish succeeds again.

Detector labels map to the signed mission's subjects in `reports.subjects` (e.g. `person: red`). A
sighting of a subject the mission does not name is dropped before any request.

### Cameras

The drone has two cameras. The detector uses the **front** camera only; the downward OV9281 (mono,
global shutter) belongs to the future visual odometry and is never opened: `forbidden_models: [ov9281]`
refuses it at config load and again at camera selection. The camera is chosen by `sensor_id`
(libcamera's camera Id, from `rpicam-hello --list-cameras`) or `sensor_model` (default `imx477`), never
by enumeration order. An absent, ambiguous or forbidden camera stops the service at start (exit 2).

`camera.mount` is the front camera's mounting as fitted. API v2 lets only the node declare a mount (the
drone profile's `cameras`), so the app compares the two at every refresh and publishes no bearing while
they differ by more than `tolerance_deg` (`camera-mount-mismatch` in the status). `camera.intrinsics.source`
is `node` (the declared intrinsics, as API v2 asks) or `config` (a calibration given in the file).

### Readiness

`/run/swarm-payload/status.json` (rewritten every `interval_s`, only above the `min_free_mb` floor):
`ready`, `reasons` (`starting:*`, `camera`, `camera-stalled`, `detector`, `node-unreachable`,
`node:<code>`, `not-permitted:<code>`, `camera-mount-mismatch`, `hung:<worker>`, ...), counters, queue
depth. systemd gets `READY=1`, a `STATUS=` line, and `WATCHDOG=1` only while the camera, detector and
publisher workers make progress (a call stuck in a driver gets the service restarted).

**Restart behaviour.** Nothing is persisted. A restarted app gets a new run id (so its Idempotency-Keys
never collide with its previous life's), re-reads the picture and cameras, and opens a fresh event
stream; sightings in flight are lost, and the next frames replace them. A node restart is seen as
`stream.reset`; the app re-reads everything and carries on.

## Running on a Pi

1. System packages: `sudo apt install python3-venv python3-setuptools python3-numpy python3-picamera2
   python3-opencv python3-hailort hailo-models` (the Hailo driver as per Raspberry Pi's AI Kit docs).
2. Install from a checkout: `sudo deploy/install.sh` (idempotent; `--enable`, `--start`). It creates
   the `swarm-payload` user (groups `video`, and the Hailo device's group if needed; never `dialout`),
   `/opt/swarm-payload/venv` with hash-pinned dependencies, `/etc/swarm-payload/config.yaml` from the
   example (never overwritten), and the systemd unit.
3. Token: on the node, `python -m swarm.api.clients add --id payload --scope app`; put the token in
   `/etc/swarm-payload/token` (root:swarm-payload, mode 640; a world-readable token is refused).
4. The node's drone profile must declare the front camera (`cameras`: id `front`, the same mount as
   `camera.mount`), and the signed mission must grant the app `bearing_sighting.v1` and name the subjects.
5. The team's model: copy the `targets_rgb_640` folder to `/opt/swarm-payload/models/` (the service
   cannot read home directories), set `detector.hailo.hef` and `labels` (class names in model order).
6. `sudo systemctl start swarm-payload`; `journalctl -u swarm-payload -f` (JSON lines);
   `cat /run/swarm-payload/status.json`. `python -m swarm_payload --config ... --check` validates only.

The unit runs on cores 2-3 (`CPUAffinity`, `CPUQuota=180%`, `MemoryMax=768M`, `Nice=5`) so the node keeps
cores 0-1 and priority; `ProtectSystem=strict`, `NoNewPrivileges`, loopback-only networking,
`DevicePolicy=closed` with only V4L2/media/DMA-heap devices and `/dev/hailo0`.

## Development and tests

Python 3.13 in a container (`dev/Dockerfile`: the pinned tools plus the conformance node's deps):

```
docker build -t swarm-payload-dev:local dev/
git -C ../swarm-orchestrator archive integ/api-v2-next swarm config | tar -x -C /tmp/swarm-export
docker run --rm -v $PWD:/w -w /w -v /tmp/swarm-export:/swarm:ro -e PYTHONPATH=/w/src:/swarm \
    swarm-payload-dev:local sh -c "ruff check . && mypy && python -m pytest"
```

Without the swarm export the two end-to-end tests are skipped. `test_e2e_conformance.py` runs the app
in process against the swarm repo's conformance node (the node's own API v2 code) through no-lease,
clock-unsynced, a pose gap and a node restart; `test_appcheck.py` runs the node's 13-rule app check
on the real entry point as a separate process.

## Status

Built and tested (laptop, container): everything above with the synthetic camera and the mock detector.
**Not yet run on hardware:** the picamera2 source, the Hailo detector (its HailoRT calls follow the 4.x API
the prototype used on the drones), the systemd unit and the installer on a Pi. Phase 2: verify those on
a Pi, a frame recorder (bounded, with the disk floor), and whatever report kind the API v2 owners settle
for target detections (see the API gaps in the commit history and the hand-off report).
