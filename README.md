# swarm-payload

Onboard payload software for the swarm drones (Raspberry Pi 5, Raspberry Pi OS trixie, Python 3.13,
Hailo-8). Phase 1 is a target detector: it finds targets in the front camera's frames and reports them
to the swarm through the node's local **API v2 for onboard apps** (2.0.0-beta.2) as
`bearing_sighting.v1` reports.

**The app measures and reports; the swarm decides; the drone's own gateway flies.** It talks only to
the node's loopback API with an `app`-scope token. It never opens the flight controller's port or any
serial device, never sends a command, and opens no listening socket.

## How the pieces fit

```mermaid
flowchart LR
    subgraph Pipeline["Vision & Publishing Pipeline"]
        direction LR
        CAM["front camera<br/>picamera2 | video | synthetic"]
        FQ["FrameQueue<br/>bounded, drop-oldest, counted"]
        DET["detector<br/>hailo | mock"]
        PUB["Publisher<br/>latest-wins per subject, paced, rate-budgeted, retried with one key"]

        CAM --> FQ --> DET --> PUB
    end

    subgraph WatcherSub["Watcher"]
        W["Watcher<br/>picture, cameras, event stream"]
    end

    subgraph API["node API v2 (127.0.0.1)"]
        POSE["GET /pose?at_mono_ns=<br/>(skip if none)"]
        REP["POST /reports<br/>(bearing_sighting.v1)"]
    end

    PUB --> POSE
    PUB --> REP
    W --> API

    SUP["supervisor (main thread)<br/>readiness · status file · systemd notify + watchdog · clean shutdown"]
    SUP -. "manages & monitors" .-> Pipeline
    SUP -. "manages & monitors" .-> WatcherSub
    SUP -. "monitors / health" .-> API
```

| Module | Role |
|---|---|
| `model.py` | `Frame`, `Detection`, `Sighting`; the `FrameSource` and `Detector` Protocols |
| `config.py` | the one YAML file, validated whole into frozen dataclasses (unknown keys, repeated keys and out-of-range values refused) |
| `cameras.py` | picamera2 (mid-exposure capture time from the request's own `SensorTimestamp` and `ExposureTime`, CLOCK_MONOTONIC; one capture job carried across reads, every request released), video file, synthetic; camera selection by libcamera Id or sensor model, checked again on the opened camera |
| `framequeue.py` | bounded drop-oldest queue: the camera never waits for the detector |
| `detectors.py`, `hailo.py` | mock detector; YOLOv8 `.hef` on the Hailo-8 via HailoRT 4.23 (scheduler, NMS on chip in every output wrapping, letterbox fill 114, labels and threshold from the model's `metadata.yaml`/`nms_config.json`, `.hef` sha256 pin) |
| `reports.py` | **the report mapping**: pixels to API angles with the declared intrinsics, the `bearing_sighting.v1` body |
| `node.py` | the API v2 boundary: the vendored client, problem+json as one `Problem`, a token bucket |
| `publisher.py` | pose check at the capture time, pacing, retries (same `Idempotency-Key` and body), refusal handling |
| `watcher.py` | mission subjects, the declared camera and its mount check, the event stream (resumed after every end) |
| `pipeline.py` | camera and detector stages: each owns, reopens (with backoff) and releases its device; a stalled camera is reopened; failures degrade, never crash |
| `metrics.py` | per-stage latency histograms (fixed buckets) in the status file |
| `bench.py` | `python -m swarm_payload.bench`: the real pipeline measured stage by stage (laptop and Pi) |
| `app.py`, `health.py` | supervision, readiness reasons and counters, status file, sd_notify |
| `_vendor/swarm_apps_v2.py` | the generated API v2 client, byte for byte from the swarm repo (`VENDORED.md`) |

### Times

- **Capture time** (source), from the frame's own request metadata. `SensorTimestamp` is the start of
  readout of the first row on CLOCK_MONOTONIC (the Picamera2 manual: "the first pixel was read out";
  rp1-cfe's frame-start interrupt) and `ExposureTime` is in µs, so the first row's mid-exposure is
  `SensorTimestamp - ExposureTime/2`. With `camera.readout_us` (the rolling-shutter readout, measured
  in bench test T2) each sighting is stamped at its own box row, `+ readout * row/height`, and sent as
  `basis: mid_exposure_row` (the node assumes σ 1 ms). Without it the row is unknown: the same
  `mid_exposure_row` stamp goes with an explicit `sigma_us: 20000`, the frame-start sigma (API v2 has
  no basis for "mid-exposure, row unknown", `frame_start` would name a different instant, and the node
  uses the basis only for its default sigma, which the explicit one replaces). No
  `ExposureTime`: `SensorTimestamp` as `frame_start`. No plausible sensor stamp: `arrival` (σ 50 ms).
  A request whose `SensorTimestamp` does not advance is a held frame, not a new one.
- **Receipt time**: when this process got the frame; frame freshness (`max_frame_age_s`) is judged on it.
- **Pose**: `GET /api/v2/pose?at_mono_ns=<capture>` after `pose_wait_ms` (default 300). The node
  interpolates only between pose samples and waits at most 60 ms for the one after the capture
  (swarm/observations/pose.py), so the wait must cover one attitude period plus the FC link's delivery
  latency, less 60 ms: 200 + ~90 - 60 = 230 ms at the node's default 5 Hz ATTITUDE; 100 ms is enough
  with `mavlink.attitude_hz: 25`. The node never extrapolates; a frame with no pose is skipped and
  counted (`skipped:pose-unavailable:<reason>`; bench test T9 wants < 5 %). The node pairs the bearing
  with its own pose and the camera mount it declares.
- All local deadlines (pacing, back-off, report deadlines) are on the monotonic clock.

### Reports and the radio

Per subject only the newest sighting is published, at most every `min_interval_s` (2 s), least
recently published subject first: the radio carries about 0.76 fact frames/s per drone and a newer
version replaces a queued one anyway (API v2 §5.4). All requests share `requests_per_s` (4/s), far under
API v2's 20 reads/s and 10 publishes/s. 429/503 and lost answers are retried with the **same key and
body** after `retry_after_ms`/`Retry-After` (doubling, capped at 30 s) until the report's deadline;
other refusals are final and counted (`refused:<code>`); 401/403/409 pause publishing and degrade
readiness until a publish succeeds again. A 401 re-reads the token file (a rotated token needs no
restart): with a new token publishing resumes at once, with the same one after 2, 4 ... 30 s. Codes
from the node are clamped to the known API v2 set (else `other`) before they become counter keys or
readiness reasons.

Detector labels map to the signed mission's subjects in `reports.subjects` (e.g. `red: red` for the
targets model). A sighting of a subject the mission does not name is dropped before any request. The
stock COCO model is refused at `--check` and at start (exit 2): a person would be published as a landing
pad. It is recognised by its path or file name (`yolov8s_h8.hef`) or a configured `labels` list that is
COCO's 80 classes; an 80-class model whose names resolve to COCO only at open (no `metadata.yaml`) is
refused by the Hailo backend then (the detector stays degraded). The stock HEF renamed is also refused
at open, by its content: network group `yolov8s` (pyhailort `HEF.get_network_group_names()`) with 80 NMS
classes on a 640x640x3 input, whatever its file name or labels. A team model compiled from the yolov8s
recipe keeps that name but not 80 classes, so it is not refused. Residual risk: `yolov8s` is inferred
from the stock HEF's vstream names measured with `hailortcli parse-hef` (`yolov8s/input_layer1`), not
read from the stock file here, and the stock file's sha256 is not pinned (no copy to verify); a stock
model recompiled under another name is caught only by its COCO labels. A partner's own model with classes named
`person` or `car` is accepted. `detector.hailo.allow_stock_model: true` allows the stock model for a bench
test, never in flight.
`deploy/config.targets_rgb_640.yaml` is the demo configuration for the red/blue/yellow model; it refuses
to load until its `hef_sha256` placeholder is filled in. The installer never enables or starts the
service when the check fails.

### Cameras

The drone has two cameras. The detector uses the **front** camera only; the downward OV9281 (mono,
global shutter) belongs to the future visual odometry and is never opened: `forbidden_models: [ov9281]`
refuses it at config load and again at camera selection. The camera is chosen by `sensor_id`
(libcamera's camera Id, from `rpicam-hello --list-cameras`) or `sensor_model` (default `imx477`), never
by enumeration order. An absent, ambiguous or forbidden camera does not stop the service: it starts
degraded (`camera`, with the reason), the camera worker selects again at every open with backoff (1, 2,
4 ... 30 s) and detection starts when the camera appears, without a restart. Exit 2 (never restarted)
is kept for a bad configuration or token and a missing picamera2.
After each open the camera libcamera actually opened is checked (its own Model and Id, and a colour
sensor), and every frame must be height x width x 3: a 4-channel frame means the format was not
honoured and its channel order cannot be trusted, so it is refused, never guessed.

A camera that stops delivering is degraded (`camera-stalled`) after 2 s (or 3 frame periods at low
rates) and closed and reopened after 5 s (or 6 periods), then again after 1, 2, 4 ... 30 s until frames
come back; the first frame recovers it (bench test T6). Closing the camera is bounded (4 s): an event
loop wedged in a driver call cannot be closed or reopened in-process, so the app logs `camera-close-timeout`
and `camera-wedged`, stops, and exits 1 for systemd to restart it (`Restart=on-failure`); a worker still
stuck at exit (e.g. a Hailo release) does not hold the exit either (`exit-with-stuck-workers`, exit 1). A detector that fails `failure_streak` times
in a row is reopened after 1, 2, 4 ... 30 s, never once per streak.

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
3. Token: on the node, as the node's user, `python -m swarm.api.clients --file <security.api_clients_file>
   add --id payload --scope app` (the file the node's config names, e.g.
   `/opt/swarm-orchestrator/secrets/api-clients.yaml`; `--file` is required), then restart the node (it
   reads the file at start). Put the printed token in `/etc/swarm-payload/token` (root:swarm-payload,
   mode 640; a world-readable token is refused). To rotate it, replace the file: the app re-reads it on
   the next 401.
4. The node's drone profile must declare the front camera, or bearing reports answer 409 and the status
   shows `camera-not-declared`. In the node's config, top-level `cameras` (swarm/config.py CameraConfig):
   `id: front` (= `camera.camera_id`), `roll_deg`/`pitch_deg`/`yaw_deg` as fitted (body FRD, Z-Y-X; the
   node's default `pitch_deg` is -90, looking down: set 0 for the front camera; it must match
   `camera.mount` within `tolerance_deg`), `offset_m`, `hfov_deg`/`vfov_deg` or `fx_px`/`fy_px`/`cx_px`/
   `cy_px` (+ `distortion`), `width_px`/`height_px`, `attitude_sigma_deg`. The example config shows the
   block. The signed mission must grant the app `bearing_sighting.v1` and name the subjects.
5. The team's model: copy the `targets_rgb_640` folder (the `.hef` with its `metadata.yaml` and
   `nms_config.json`) to `/opt/swarm-payload/models/` (the service cannot read home directories) and set
   `detector.hailo.hef`. Class names come from `metadata.yaml` (`labels`, if given, must equal them in
   order), the score threshold from `nms_config.json` (`nms_scores_th`) unless `score_threshold` is set,
   the letterbox fill is 114. Pin the model for flight: `hef_sha256: <sha256sum of the .hef>`. The
   status file's `detector` shows what runs: the `.hef` sha256, the HailoRT version, labels and their
   source, threshold, pad.
6. HailoRT is pinned: the installer refuses any `python3-hailort` but 4.23.0-1 (the version the Hailo
   code was checked against); hold it with `sudo apt-mark hold python3-hailort`.
7. `sudo systemctl start swarm-payload`; `journalctl -u swarm-payload -f` (JSON lines);
   `cat /run/swarm-payload/status.json`. `python -m swarm_payload --config ... --check` validates only.

The unit runs on cores 2-3 (`CPUAffinity`, `CPUQuota=180%`, `MemoryMax=768M`, `Nice=5`) so the node keeps
cores 0-1 and priority; `ProtectSystem=strict`, `NoNewPrivileges`, loopback-only networking,
`DevicePolicy=closed` with only V4L2/media/DMA-heap devices and `/dev/hailo0`.

### CPU budget

Who gets the Pi 5's four cores (`systemctl show -p Slice,CPUQuotaPerSecUSec,CPUWeight,CPUAffinity <unit>`):

| Unit | Slice (weight) | CPUQuota | Pinned | Source |
|---|---|---|---|---|
| `swarm-orchestrator@<sysid>` (the node) | `swarm-node.slice` (1000) | 150 % | no | swarm-orchestrator `deployment/` |
| `swarm-vio-openvins` | `system.slice` (100), unit weight 30 | 150 % | cores 2-3 | swarm-vio `deploy/` |
| `swarm-vio-record` | `system.slice` (100), unit weight 20 | 100 % | cores 2-3 | swarm-vio `deploy/` |
| `swarm-vio-live` | `system.slice` (100), unit weight 10 | 50 % | cores 2-3 | swarm-vio `deploy/` |
| `swarm-payload` (this) | `swarm-apps.slice` (10), unit weight 50 | 180 % | no | `deploy/swarm-payload.service` |

Weights act only under contention: then the node's slice gets 1000 shares to the apps' 10, and
`system.slice` (the VIO, journald, chrony) 100. The payload is not pinned: the VIO pins itself to cores
2-3, and pinning the payload there as well would put it on exactly the VIO's cores. Its quota (1.8
cores) is a hard cap even when the Pi is otherwise idle. `swarm-apps.slice` comes from the node's
installer on integ/apiv2-on-db14b24f; a node from merge/flight-build-vio has none (its node unit runs in
`system.slice`, weight 100) and systemd would then create an empty slice at the default weight 100, level
with the node and the VIO. `install.sh` therefore installs `deploy/swarm-apps.slice`, a byte-for-byte copy
of the node's file, when the Pi has none (`deploy/apps-slice.sh`), and never replaces one the node
installed; the node's installer finds the copy identical. Either way the node and the VIO outweigh the
payload 100 (or 1000) to 10 under contention. Bench test T8 checks the payload stays within its quota at
30 fps and the SoC below 80 °C.

### Temperature and supply

Every status interval the app reads the SoC temperature (`/sys/class/thermal/thermal_zone*/temp` of the
`cpu-thermal` zone) and the firmware's under-voltage flag (hwmon `rpi_volt`, `in0_lcrit_alarm`, which the
kernel's raspberrypi-hwmon driver polls from the firmware every 2 s). Both are in the status file
(`thermal`); readiness is degraded at 80 °C and above (`thermal:hot`: the Pi 5 firmware throttles from
there) and while under-voltage is reported (`power:undervoltage`). The firmware's frequency-capped and
throttled bits (`vcgencmd get_throttled` bits 1-3) are not in sysfs; reading them needs the firmware
mailbox (`/dev/vcio`), which can also change clocks and voltages, so the service is not given it. Bench
test T8 reads `vcgencmd get_throttled` from outside.

The node's unit is a template, `swarm-orchestrator@<sysid>.service`, which systemd cannot order on by
its template name. `install.sh` writes `swarm-payload.service.d/10-after-node.conf` with
`After=swarm-orchestrator@<sysid>.service` for the instance(s) enabled on the Pi (`deploy/node-order.sh`;
re-run the installer if the drone's sysid changes). It is ordering only: the app never requires the
node, runs degraded without it, and recovers when it comes up.

## Development and tests

Python 3.13 in a container (`dev/Dockerfile`: the pinned tools plus the conformance node's deps):

```
docker build -t swarm-payload-dev:local dev/
git -C ../swarm-orchestrator archive integ/apiv2-on-db14b24f swarm config | tar -x -C /tmp/swarm-export
docker run --rm --network none -v $PWD:/w -w /w -v /tmp/swarm-export:/swarm:ro -e PYTHONPATH=/w/src:/swarm \
    swarm-payload-dev:local sh -c "ruff check . && mypy && python -m pytest"
```

The stress, limits and budget suite is marked `stress` and skipped by default (it takes minutes):
`python -m pytest -m stress` (with `PYTHONDEVMODE=1` for the concurrency run). Performance:
`python -m swarm_payload.bench --duration 30` (JSON on stdout, a table on stderr). The same suite and
benchmark run unchanged on a Pi with the real camera and Hailo: see `docs/bench-pi.md` and
`tools/pi-suite.sh`.

Without the swarm export the two end-to-end tests are skipped. `test_e2e_conformance.py` runs the app
in process against the swarm repo's conformance node (the node's own API v2 code) through no-lease,
clock-unsynced, a pose gap and a node restart; `test_appcheck.py` runs the node's 13-rule app check
on the real entry point as a separate process.

## Status

Built and tested (laptop, container): everything above with the synthetic camera and the mock detector.
**Not yet run on hardware:** the picamera2 source (tested against a faithful fake of picamera2 0.3.39's
job and request code), the Hailo detector (tested against HailoRT 4.23's Python source and a stand-in of
its binding), the systemd unit and the installer on a Pi. `docs/bench-pi.md` is the runbook that
verifies them (T1-T13). Phase 2: verify those on
a Pi, a frame recorder (bounded, with the disk floor), and whatever report kind the API v2 owners settle
for target detections (see the API gaps in the commit history and the hand-off report).

### 2026-12-11: next steps toward the 6-drone pad demo

The demo (about 2026-12-18, not confirmed): 6 drones, coloured landing pads, two drones per pad; find, classify
by colour, lock and hover (scenario A), landing on the pads if the owner keeps it in (B); processed video with
boxes and LOCKED to the C2. Plan and order for all three repositories: swarm-orchestrator
`docs/roadmap/demo-landing-pads-plan.md` (branch `docs/status-2026-12-11`), items P1-P7. Nothing below has
run on hardware yet; simulation results count as "not proven".

| # | Next | Depends on | Proof needed | Status |
|---|---|---|---|---|
| P1 | Merge `fix/small-gaps-2026-12-09` (= `feat/landing-stream-client`, 41c93ff: bounded camera close, landing stream client, bench T2 tools) into `main` | review | - | merged (70d59f7, pull request #1) |
| P2 | Run on a drone's Pi: bench-pi T1, T3, T5-T9 beside the node and VIO; the 2-minute `camera_timing.source` check | the node's API v2 on that Pi (orchestrator demo base, backlog B179) | the tests' pass criteria; CPU and temperature in budget | not run |
| P3 | Real pads: `targets_rgb_640` (red, blue, yellow) on real coloured pads from search height and on the glide; per-colour range and false-colour rate; subjects mapped to the mission | P2, real pads | correct colour at the planned search height on recorded real frames, then in flight in shadow | not measured |
| P4 | LOCKED (`GET /api/v2/tasks/me`) and the overlay in a separate video process, file sink first (design: `docs/design/video-output.md` on branch `design/video-output`) | P2 | bench recording with LOCKED on the assigned pad; report rate and latency unchanged with video on vs off | design only |
| P5 | SIYI HM30 sink (RTSP on the SIYI interface only) and the C2 video panel | P4, the HM30 fitted (band not verified) | live at the C2; swarm-radio loss unchanged with video on | not started |
| P6 | (B) Landing stream client on hardware | orchestrator B81 re-port | one landing on a real pad | client built (P1 branch), no hardware |
| P7 | After the demo: bench T2 (LED readout), frame recorder, `target_sighting.v1` (owner decision) | - | - | later |

## Plans and backlog

- [docs/backlog.md](docs/backlog.md): open work for this repository.
- [docs/camera-integration-2026-12-16.md](docs/camera-integration-2026-12-16.md): the front camera plan (Marios's features, the SIYI A8 mini).
- [models/MODELS.md](models/MODELS.md): the models used, with their checksums (the files are not in git).
