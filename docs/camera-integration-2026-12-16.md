# Front camera integration on Wednesday 2026-12-16: SIYI A8 mini + swarm-payload

> **This is a dated plan (written 2026-12-14), kept for its reasons. It is not the procedure.** To set up or check a
> drone's forward camera, use [camera-guide.md](camera-guide.md). Where this plan and the guide differ, the guide
> and the code are right. What changed since it was written (2026-12-20):
>
> - **W2:** the gimbal flies **follow at 35 degrees down** (owner, 2026-12-18), not fpv at 40.
> - **W4:** the delay was measured with the **white flashing screen test** (a screen in the camera's view), not
>   with a lamp on a GPIO pin: 132 ms, sigma 25, drone 1, 2026-12-16 (guide section 4.2). The plan's name for this
>   row is replaced below.
> - **W5:** drone 1's lens was calibrated on 2026-12-16 with swarm-vio's calibration page and its AprilGrid board
>   (35 views, rms 0.49 px), not with the checkerboard helper of the node's camera-setup document (guide section 5.5).
> - **W6:** done on drone 1 on 2026-12-17 as the pitch offset on measured floor marks: about 1 degree
>   (guide section 5.8). No yaw offset was measured.
> - **W3, W7 to W11, T1 to T4, T6:** no result is recorded in this repository.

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
| T2 | **Range in metres (PnP)** from each target pad's real size and the camera intrinsics (his `--pad-size`, `--calib`, `src/tracking_common.py`) | Per-class real size in the config (e.g. `red: 2.0` m, `2x3` allowed); range by PnP on the box corners, or the colour outline (T4) when present, using the declared intrinsics; sent as `distance_m` on the `target_servo` stream, which the node already accepts (swarm-orchestrator `swarm/guidance/service.py`); omitted when the intrinsics or the size are missing (never guessed). The stream's client exists since 2026-12-16 (README "Guidance stream") and sends no `distance_m` yet | Synthetic frames at known ranges 5-40 m: error ≤ 5 % at 10 m; a missing size or calibration sends no range; documented in the README |
| T3 | **Tracking IDs** (his ByteTrack via Ultralytics) | A small tracker in swarm-payload: IoU and motion association, a track ID per target pad, confirmation after N frames, deletion after M missed. Implement it (ByteTrack's method, MIT-licensed original) rather than importing Ultralytics. The track ID rides in the existing report fields (`target_sighting.v1` later, roadmap 6.3) | Two red target pads in one clip keep different IDs; a one-frame false detection is never confirmed; unit tests on scripted box sequences |
| T4 | **Colour outline inside the box** (his `--masks`) | Inside each box, the target pad's pixels by colour (HSV range per class, in the config), giving the pad's outline and centroid; the bearing uses the centroid, PnP uses the outline's corners | At a 45° view the centroid's bearing error is smaller than the box centre's on recorded or synthetic frames; falls back to the box when the outline fails |
| T5 | **The SIYI camera source** (B197 (b)) | A `camera.source: rtsp` reader for the SIYI's RTSP stream, low latency (GStreamer or FFmpeg, no buffering, one frame in flight): **the capture time is the arrival time minus a declared, measured latency** (W4), with its sigma. Gimbal angles from the SIYI SDK (UDP), stamped and matched to each frame, used as the pointing source instead of a fixed mount. A stalled stream is reopened (as `pipeline.py` does). **Status 2026-12-15:** the frame source is built on branch `feat/rtsp-source` as `camera.backend: rtsp` (`RtspSource`; README "SIYI A8 mini over RTSP"), tested against a fake capture only: no hardware decode. **2026-12-15 (now on branch `release/2026-12-16`):** read on drone 1 by the preview and the delay tool (240 ms, sigma 25, by the laptop-screen method, four-thread decoder; the config now carries 128 ms for one thread, derived and not yet measured again); the service keeps the gimbal's mode and pitch itself (README "Gimbal ownership": fpv, a fixed pitch, re-checked; laptop tests only). Per-frame gimbal angles as the pointing source are still not built: the pointing is the fixed mount | Works with a recorded RTSP stream on the laptop (e.g. `mediamtx` replaying a file); a dropped stream recovers; the latency and its sigma appear in each report's capture time |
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
| W1 | **Connect** | Ethernet to the Pi. This takes the Pi's only Ethernet port, so check nothing else needs it on the drone (the bench network moves to Wi-Fi). **On the demo drone with the HM30 (§4), connect through a small Ethernet switch instead** (Pi, A8 mini and HM30 air unit on one 192.168.144.x network). Set a static IP, the RTSP URL and the SDK port in the config | The RTSP stream and the SDK both reachable from the Pi; firmware version recorded |
| W2 | **Fix the camera's settings** | **Zoom at 1×** (zoom changes the intrinsics); a fixed resolution and frame rate (target 1280×720 at 25-30 fps; at least 20 fps for the servo); **gimbal in follow mode**, constant pitch (about 40-45° down, as B197), not FPV. **Changed by the owner, 2026-12-15: fpv mode, 40° down** (the camera fixed to the airframe, which is what the node's fixed mount describes); the service sets and re-checks it (`gimbal:` in `deploy/config.siyi_a8.yaml`) | Settings saved on the camera and in the config |
| W3 | **Colour stability (T1)** | Through the SIYI's own white-balance and exposure settings (SDK or its app) | Red, blue and yellow target pads keep their colour in sun and shade |
| W4 | **Delay and jitter** (B197; done as the white flashing screen test, [camera-guide.md](camera-guide.md) 4.2) | Planned: a lamp switched by the Pi in view. Done: a white window on a screen in view. Measure from the switch to the frame's arrival, 200+ samples | Mean latency and sigma recorded and declared (T5); expected 150-300 ms. **If above 300 ms, stop and report**: it decides whether the SIYI is usable for the servo |
| W5 | **Lens calibration** | swarm-orchestrator `docs/operations/camera-setup.md` §7: OpenCV checkerboard at the fixed resolution and 1× zoom; RMS ≤ 1 px | Intrinsics in the camera declaration |
| W6 | **Mount and gimbal calibration** | swarm-orchestrator `docs/operations/camera-setup.md` mount check, with the gimbal angles as the pointing source | Pointing offset recorded; residual within tolerance |
| W7 | **The model on real target pads** | Marios's red, blue and yellow model ([models/MODELS.md](../models/MODELS.md)): folder `models/yolov11n_bedsheets_hailo/` in his v3 (YOLO11n, 640×640, trained 2026-12-03; sha256 prefix c5e4e926766637fd; installed as `targets_rgb_640`, pinned by `hef_sha256` in `deploy/config.targets_rgb_640.yaml`). Not the folders `yolovn11_640_hailo` (one class, "item") or `yolovn11_720_hailo` ("military_tank") on the SIYI's images: target pads at 5, 10, 20 and 40 m, at 0°, 30° and 60° off-axis, in sun and shade | Detection rate and confidence per case. **If confidence drops clearly against Marios's camera, capture data (T6) for a fine-tune** by whoever trained it (Marios); do not fine-tune on the bench |
| W8 | **Range (T2) and outline (T4) on real images** | Target pads at measured distances | Range error at 10 m; outline success rate |
| W9 | **The Pi under load** | Hailo + RTSP decode + node + VIO together on the drone's Pi; `bench.py`; CPU, temperature, power (B199: brownout risk) | Per-stage latency p50/p99; no throttling; frame rate held |
| W10 | **End to end on the bench** | The node with a mission, swarm-payload with the SIYI over API v2: sightings in SEARCH, `target_servo` with `acquire`, bearing and range, the 7 s hold, `lock_released`; the app killed and restarted | The partner conformance checks (B218, if built) or the guidance harness pass with the SIYI's timing model |
| W11 | **Ready for shadow flights** | Config for the flight drones: detections logged and shown on the C2, no swarm reaction (roadmap 6.6) | A flight config committed; the operator guide says what the C2 shows |

## 4. Demo drone: processed video to the ground over a SIYI HM30 (owner, 2026-12-14)

**Goal (demo only, one drone):** the video after the AI detection, with a rectangle drawn round each detected
target pad, goes to the ground over a **SIYI HM30** (Fly More combo) and plays on a separate laptop. It is not
part of the swarm: no flight authority, nothing on the flight controller, no change in swarm-orchestrator.

**How the HM30 carries it (HM30 User Manual v1.8, §6.5 and §6.8; SIYI spec page).**
- The link is an IP network between the two ends: air unit `192.168.144.11`, ground unit `192.168.144.12`.
  Any device on the drone with an address `192.168.144.X` is reachable from a computer plugged into the ground
  unit's Ethernet port (the manual's "third-party Ethernet camera": the ground side opens its RTSP stream).
- Reserved addresses: `.11` (air unit), `.12` (ground unit), `.20` (SIYI handheld's Android). SIYI cameras
  default to `.25` (the A8 mini, RTSP `rtsp://192.168.144.25:8554/main.264` main stream, measured on drone 1 on 2026-12-15: H.265, 1280×720, 30 fps; `/video1` answers 404) and `.26`.
- Air unit: one Ethernet port (GH1.25 8-pin), UART to FC, S.Bus/PWM, USB-C (firmware). Power 3S-6S straight
  from the battery (the manual asks for battery power or SIYI's power module, not a PDB); 2.8 W average,
  12 W peak; 74 g. Radio 5.1-5.8 GHz (no clash with the swarm's 2.4 GHz link). Video 1080p60/720p30,
  H.264/H.265, about 150 ms. The ground unit has Ethernet (GH1.25 4-pin), Wi-Fi and a small OLED, no HDMI out.
- **Use the HM30 for video only:** do not connect its UART (telemetry) or its RC outputs to the flight
  controller. The swarm's command gateway stays the only command path (swarm-orchestrator AGENTS.md).

**Wiring on the drone: a small Ethernet switch (recommended).** The Raspberry Pi 5 has one Ethernet port and
the A8 mini is itself an Ethernet camera on `192.168.144.x`. A USB-to-Ethernet adapter for the HM30 would put
two interfaces on the same subnet, which Linux cannot route cleanly (the A8 would have to move to another
subnet). A small 5-port switch (drone switches weigh about 10-20 g, 5 or 12 V) puts the Pi, the A8 and the
HM30 air unit on one network, as SIYI designs it; the Pi keeps its built-in port. Pi address: a free
`192.168.144.X`, e.g. `.50` (not `.11`, `.12`, `.20`, `.25`, `.26`, `.60`). Alternative: SIYI's Air Unit HDMI
Input Converter fed from the Pi's micro-HDMI (no networking; an extra 3 W box, the Pi drives a display).

**Status, 2026-12-15, later the same day (this paragraph is newer than the next one, which is kept as written and is out of date where the two differ).** The preview has run on drone 1 with video to the laptop over the HM30; the wiring is the switch after all (README "The address plan"; the USB adapter was dropped). Video from the service itself is built (`deploy/install.sh --camera siyi-a8 --video IP[:PORT]`, the same overlay and encoder child through `videofeed.py`), with the installer, the unit's network drop-in and a status check: tested on a laptop only, **not started on a drone**. Still not done: `LOCKED`, the CPU quota of H2 for the encoder alone (the child runs inside the service's own `CPUQuota=180%`, `nice 10`), H5-H6.

**Status on 2026-12-15** (superseded on 2026-12-16: the service with the A8, the gimbal and video out runs on drone 1, branch `release/2026-12-16`; the README has what was measured). H1-H4 are built as a
standalone preview, `python -m swarm_payload.preview` (README "Standalone preview and video out"): the overlay,
an `ffmpeg` child process as the encoder behind a one-slot hand-off, `video_out:` in the config (off by
default), a MediaMTX configuration and unit, and `deploy/config.siyi_a8.yaml`. Tested on a laptop with fakes
and FFmpeg 4.4 to a file. Not done: video from the service itself, `LOCKED`, the status line's lock state,
the CPU quota of H2 (the encoder is only `nice 10`), and every accept column below (all need the hardware).
**The wiring now planned differs from the paragraph above:** the camera on the Pi's built-in port (the Pi
`192.168.144.51`, a host route to `192.168.144.25`) and the HM30 on a USB Ethernet adapter (the Pi
`192.168.144.50`), not a switch. Two ports in one subnet is the case the paragraph above warns about; the
host route is the intended answer and is **not verified**.

**What to build in swarm-payload (branch `feat/demo-video-out`, about half a day to a day).**

| # | Item | Detail | Accept |
|---|---|---|---|
| H1 | **Overlay** | Draw each detection's box, class and confidence on the frame it was detected in (not a later frame); colour per class; a small status line (lock, frame rate). Drawn after detection, never fed back into it | Recorded clip: every reported detection has its box on the same frame |
| H2 | **Encode** | **The Pi 5 has no hardware H.264 encoder** (the Pi 4 had one): software x264 (`ultrafast`, `zerolatency`), 1280×720 at 15-30 fps, 2-4 Mbit/s, keyframe every 1-2 s. Its own process, `nice` and a CPU quota (systemd `CPUQuota`, e.g. 150 %) so it can never starve the flight node, the Hailo or VIO | `bench.py`: node, Hailo and VIO latency unchanged with the encoder on; CPU and temperature recorded (W9) |
| H3 | **Serve** | An RTSP server on the Pi (`mediamtx`, publish from GStreamer or FFmpeg), e.g. `rtsp://192.168.144.50:8554/ai`. Bounded: one frame queue, drop when behind, never block detection | VLC on the laptop plays it; killing the encoder never affects detection |
| H4 | **Config and off switch** | `video_out: {enabled, url, fps, bitrate_kbps, width}` validated with the rest; **off by default**, on only on the demo drone | Disabled: no process, no CPU cost |
| H5 | **Ground laptop** | Laptop on the HM30 ground unit's Ethernet with a static `192.168.144.30` (manual §4.2.1); open the RTSP URL in VLC (`--network-caching=100`) or QGroundControl's video settings. Do not run SIYI FPV and QGC at once (manual: shared bandwidth, less range) | Picture on the laptop within about 0.5 s of real time |
| H6 | **Bench test, Wednesday after W1-W10** | A8 → Pi (Hailo + overlay + encode) → switch → HM30 → laptop; measure the glass-to-glass delay (the light of W4) and the link's bandwidth with the A8's own stream not opened on the ground (both streams share the link) | Delay and frame rate recorded in `docs/bench-pi.md`; flight config for the demo drone committed |

**Buy before Wednesday:** the HM30 Fly More combo; a small Ethernet switch with short GH1.25-to-RJ45 or
plain RJ45 leads to suit the A8 and HM30 cables; the HM30 air unit's power lead from the battery.

**Risks:** CPU on the demo drone's Pi (H2's quota and W9 decide the frame rate); 5 GHz range and antenna
placement on the X500 (keep the antennas clear of the carbon frame); one more 2.8-12 W load on the battery.

## 3. After Wednesday

- **Tiled detection** for small, distant target pads during the search (his `Tiler`, `merge_detections`):
  only if W7 shows misses at 30-40 m, and measured on the Hailo first (compute cost).
- **Annotated video and per-frame log** for evidence after flights: with B184 (AI video to the C2) and
  swarm-payload's `design/video-output` branch.
- **Fine-tune the model** with SIYI data if W7 asks for it.
- **Not taken from Marios's v3:** the ESKF and visual odometry navigation. That is GPS-denied navigation, the
  VIO work owned by another engineer (swarm-orchestrator `docs/design/vio-navigation.md`).
