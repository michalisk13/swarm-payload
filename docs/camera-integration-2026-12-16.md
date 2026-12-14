# Front camera integration on Wednesday 2026-12-16: SIYI A8 mini + swarm-payload

Owner, 2026-12-14: swarm-payload adopts the useful features of Marios's app before Wednesday. On Wednesday,
when the **SIYI A8 mini** arrives, everything is integrated and measured on the bench. Backlog: [backlog.md](backlog.md) C1-C4 here; in swarm-orchestrator (`docs/backlog.md`): B235 (pointer), B197 (the swarm side), B184 (AI video to the C2).

**Rules for all of it:**
- The app measures and reports; the swarm decides; the gateway flies. Nothing here gives the app any flight
  authority.
- API v2 is unchanged, except where a row says so.
- swarm-payload's own standard applies:
  - config validated whole (unknown keys refused, ranges checked);
  - bounded queues;
  - failures degrade and never crash;
  - tests for each feature;
  - `bench.py` numbers before and after.
- Marios's code is **reference, not a dependency**. Copy his method into swarm-payload's own modules, with
  tests; never import his scripts.
  - His v3 is in `~/Downloads/positioning_v3 10.zip` (checksum prefix 360fdac9abab2a25; the two copies there
    are identical).
  - Treat it as untrusted input: unpack it in its own new folder and read it; do not run it on a drone.

## 1. Before Wednesday (Tuesday 2026-12-15, software, no camera needed)

On swarm-payload, one branch per item from `main`, in this order. Each is tested on the laptop with the
`video` and `synthetic` camera sources.

| # | Feature (from Marios's v3) | What to build in swarm-payload | Accept |
|---|---|---|---|
| T1 | **Colour stability:** his `--lock-awb` / `--lock-exposure` (`yolo_tracking_real_time.py`) | A camera-agnostic `camera.colour` setting: `auto` or `lock_after_s: N` (white balance, and optionally exposure, frozen N s after start). For picamera2: `AwbEnable`/`AeEnable` off with the values read at lock time. For the SIYI: the same intent through its own settings (check the SIYI SDK on Wednesday, §2 W3). The lock and the frozen values go into the status file | The colours of a recorded clip under changing light: red, blue and yellow stay in their classes; unit test of the lock sequence |
| T2 | **Range in metres (PnP)** from each target pad's real size and the camera intrinsics (his `--pad-size`, `--calib`, `src/tracking_common.py`) | Per-class real size in the config (e.g. `red: 2.0` m, `2x3` allowed); range by PnP on the box corners, or the colour outline (T4) when present, using the declared intrinsics; sent as `distance_m` on the `target_servo` stream, which the node already accepts (swarm-orchestrator `swarm/guidance/service.py`); omitted when the intrinsics or the size are missing (never guessed) | Synthetic frames at known ranges 5-40 m: error ≤ 5 % at 10 m; a missing size or calibration sends no range; documented in the README |
| T3 | **Tracking IDs** (his ByteTrack via Ultralytics) | A small tracker in swarm-payload: IoU and motion association, a track ID per target pad, confirmation after N frames, deletion after M missed. Implement it (ByteTrack's method, MIT-licensed original) rather than importing Ultralytics. The track ID rides in the existing report fields (`target_sighting.v1` later, roadmap 6.3) | Two red target pads in one clip keep different IDs; a one-frame false detection is never confirmed; unit tests on scripted box sequences |
| T4 | **Colour outline inside the box** (his `--masks`) | Inside each box, the target pad's pixels by colour (HSV range per class, in the config), giving the pad's outline and centroid; the bearing uses the centroid, PnP uses the outline's corners | At a 45° view the centroid's bearing error is smaller than the box centre's on recorded or synthetic frames; falls back to the box when the outline fails |
| T5 | **The SIYI camera source** (B197 (b)) | A `camera.source: rtsp` reader for the SIYI's RTSP stream, low latency (GStreamer or FFmpeg, no buffering, one frame in flight): **the capture time is the arrival time minus a declared, measured latency** (W4), with its sigma. Gimbal angles from the SIYI SDK (UDP), stamped and matched to each frame, used as the pointing source instead of a fixed mount. A stalled stream is reopened (as `pipeline.py` does) | Works with a recorded RTSP stream on the laptop (e.g. `mediamtx` replaying a file); a dropped stream recovers; the latency and its sigma appear in each report's capture time |
| T6 | **Training data capture** (his `src/yolo_train` is the training side). Required (owner, 2026-12-14): the way to collect images from our own camera for any fine-tune or retraining | `python -m swarm_payload.capture`: saves raw frames from any camera source at a set interval with their capture time and the gimbal angles, ready for labelling. No training on the drone | A 2-minute capture from the video source with the expected frame count and metadata |

The swarm side (swarm-orchestrator, its backlog B197; not in this repository), the same day:
- the camera declaration carries a **timing class** (`exact` for a global-shutter CSI camera; `measured` with
  a latency and sigma for an RTSP camera) and a **pointing source** (`fixed` mount angles, or `gimbal` angles
  reported with each sample);
- the stream accepts a `measured` camera's samples within its declared sigma instead of today's 2 ms
  capture-time bound;
- test the swarm side in SITL: hold a lock through a yaw and a braking manoeuvre with a 150 ms and a 300 ms
  latency model.

## 2. Wednesday 2026-12-16, with the SIYI A8 mini on the bench

In this order; every number goes into swarm-orchestrator's `docs/operations/camera-setup.md` (a SIYI section), its B197 row, and `docs/bench-pi.md` here.

| # | Step | How | Accept / record |
|---|---|---|---|
| W1 | **Connect** | Ethernet to the Pi. This takes the Pi's only Ethernet port, so check nothing else needs it on the drone (the bench network moves to Wi-Fi). Set a static IP, the RTSP URL and the SDK port in the config | The RTSP stream and the SDK both reachable from the Pi; firmware version recorded |
| W2 | **Fix the camera's settings** | **Zoom at 1×** (zoom changes the intrinsics); a fixed resolution and frame rate (target 1280×720 at 25-30 fps; at least 20 fps for the servo); **gimbal in follow mode**, constant pitch (about 40-45° down, as B197), not FPV | Settings saved on the camera and in the config |
| W3 | **Colour stability (T1)** | Through the SIYI's own white-balance and exposure settings (SDK or its app) | Red, blue and yellow target pads keep their colour in sun and shade |
| W4 | **Delay and jitter** (B197, the LED test) | An LED switched by the Pi in view; measure from the switch to the frame's arrival, 200+ samples | Mean latency and sigma recorded and declared (T5); expected 150-300 ms. **If above 300 ms, stop and report**: it decides whether the SIYI is usable for the servo |
| W5 | **Lens calibration** | swarm-orchestrator `docs/operations/camera-setup.md` §7: OpenCV checkerboard at the fixed resolution and 1× zoom; RMS ≤ 1 px | Intrinsics in the camera declaration |
| W6 | **Mount and gimbal calibration** | swarm-orchestrator `docs/operations/camera-setup.md` mount check, with the gimbal angles as the pointing source | Pointing offset recorded; residual within tolerance |
| W7 | **The model on real target pads** | Marios's red, blue and yellow model ([models/MODELS.md](../models/MODELS.md)): folder `models/yolov11n_bedsheets_hailo/` in his v3 (YOLO11n, 640×640, trained 2026-12-03; sha256 prefix c5e4e926766637fd; installed as `targets_rgb_640`, pinned by `hef_sha256` in `deploy/config.targets_rgb_640.yaml`). Not the folders `yolovn11_640_hailo` (one class, "item") or `yolovn11_720_hailo` ("military_tank") on the SIYI's images: target pads at 5, 10, 20 and 40 m, at 0°, 30° and 60° off-axis, in sun and shade | Detection rate and confidence per case. **If confidence drops clearly against Marios's camera, capture data (T6) for a fine-tune** by whoever trained it (Marios); do not fine-tune on the bench |
| W8 | **Range (T2) and outline (T4) on real images** | Target pads at measured distances | Range error at 10 m; outline success rate |
| W9 | **The Pi under load** | Hailo + RTSP decode + node + VIO together on the drone's Pi; `bench.py`; CPU, temperature, power (B199: brownout risk) | Per-stage latency p50/p99; no throttling; frame rate held |
| W10 | **End to end on the bench** | The node with a mission, swarm-payload with the SIYI over API v2: sightings in SEARCH, `target_servo` with `acquire`, bearing and range, the 7 s hold, `lock_released`; the app killed and restarted | The partner conformance checks (B218, if built) or the guidance harness pass with the SIYI's timing model |
| W11 | **Ready for shadow flights** | Config for the flight drones: detections logged and shown on the C2, no swarm reaction (roadmap 6.6) | A flight config committed; the operator guide says what the C2 shows |

## 3. After Wednesday

- **Tiled detection** for small, distant target pads during the search (his `Tiler`, `merge_detections`):
  only if W7 shows misses at 30-40 m, and measured on the Hailo first (compute cost).
- **Annotated video and per-frame log** for evidence after flights: with B184 (AI video to the C2) and
  swarm-payload's `design/video-output` branch.
- **Fine-tune the model** with SIYI data if W7 asks for it.
- **Not taken from Marios's v3:** the ESKF and visual odometry navigation. That is GPS-denied navigation, the
  VIO work owned by another engineer (swarm-orchestrator `docs/design/vio-navigation.md`).
