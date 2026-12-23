# swarm-payload

Onboard payload software for the swarm drones (Raspberry Pi 5, Raspberry Pi OS trixie, Python 3.13,
Hailo-8). Phase 1 is a target detector: it finds targets in the front camera's frames and reports them
to the swarm through the node's local **API v2 for onboard apps** (2.0.0-beta.2) as
`bearing_sighting.v1` reports.

**The app measures and reports; the swarm decides; the drone's own gateway flies.** It publishes only to
the node's loopback API with an `app`-scope token. It never opens the flight controller's port or any
serial device, never sends a flight command, and opens no listening socket.

Beyond loopback it reaches two things, each only when the configuration names it, and the installed unit
allows exactly those addresses: an Ethernet camera (the SIYI A8 mini: its RTSP stream, and its SDK port to
keep the gimbal's mode and angle), and on the demo drone one ground station that receives the processed
video.

**Setting up or checking a drone's forward camera? Use [docs/camera-guide.md](docs/camera-guide.md).** It is the one
procedure, in order: checklist, exact commands, pass criteria, where each result is stored, when to redo what.
This README is the reference behind it: how the app works, what each setting means, and the measurements the
values come from. It holds no procedure of its own; where a section used to carry one, it now points to the guide.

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
| `streamhealth.py` | the camera-blind check on every frame (decoder-concealed grey, blank) and stream gaps ("Camera blind"); `tools/blind_scan.py` runs it on recordings |
| `detectors.py`, `hailo.py` | mock detector; YOLOv8 `.hef` on the Hailo-8 via HailoRT 4.23 (scheduler, NMS on chip in every output wrapping, letterbox fill 114, labels and threshold from the model's `metadata.yaml`/`nms_config.json`, `.hef` sha256 pin) |
| `reports.py` | **the report mapping**: pixels to API angles with the declared intrinsics, the `bearing_sighting.v1` body |
| `node.py` | the API v2 boundary: the vendored client, problem+json as one `Problem`, a token bucket |
| `publisher.py` | pose check at the capture time, pacing, retries (same `Idempotency-Key` and body), refusal handling |
| `watcher.py` | mission subjects, the declared camera and its mount check, the event stream (resumed after every end) |
| `pipeline.py` | camera and detector stages: each owns, reopens (with backoff) and releases its device; a stalled camera is reopened; failures degrade, never crash |
| `accelerator.py` | the Hailo-8's recovery: the app's request and the readiness it shows, and the root helper (`python -m swarm_payload.accelerator`, swarm-payload-accelerator.service) that reloads the driver around a PCIe remove and rescan, bounded ("AI accelerator recovery") |
| `filters.py` | which detections count, and why not: the one rule of the detector stage, the overlay and the guidance stream ("Which detections are reported") |
| `replay.py` | `python -m swarm_payload.replay`: detection logs of a flight through the report filters of a configuration, offline |
| `metrics.py` | per-stage latency histograms (fixed buckets) in the status file |
| `bench.py` | `python -m swarm_payload.bench`: the real pipeline measured stage by stage (laptop and Pi) |
| `app.py`, `health.py` | supervision, readiness reasons and counters, status file, sd_notify |
| `gimbal.py`, `siyi_pointing.py` | the service's keeper of the SIYI gimbal (mode and pitch set at start, confirmed, re-checked) and the gate that drops sightings while it is not confirmed; the measured pointing procedure, shared with the operator tool |
| `videofeed.py`, `overlay.py`, `videoout.py`, `udpsend.py` | video out (off by default): the detections drawn on their frame, a one-slot hand-off, an `ffmpeg` child process, and for `sink: udp` the paced, bounded, non-blocking sender that reads the encoder's output; shared by the service and the preview |
| `provision.py`, `doctor.py` | for the installer: the addresses the unit must allow, read from the configuration, and the `--video` edit; the read-only checks behind `install.sh status` |
| `guidance.py`, `guidance_link.py`, `wsclient.py` | the node's local target stream, off by default: the mapping, the one-target association and the protocol (no I/O); the worker with its one slot and reconnects; a minimal WebSocket client on the standard library |
| `track.py` | one target across frames: a constant-velocity Kalman filter in the image plane, gated nearest neighbour in the Mahalanobis distance ("Guidance stream") |
| `gimbal_stream.py`, `gimbal_bench.py` | off by default: the gimbal's attitude stream (SDK 0x25) on its own socket, a bounded history and the gimbal's yaw, pitch and roll at each picture's capture time; its bench test (rate, gaps, the yaw's frame and sign, the reporting delay). Simulated only |
| `siyi.py`, `siyi_cli.py` | the SIYI SDK client (UDP) and the operator tool |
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

A sighting lives `reports.ttl_s` in the swarm: 60 s by default, the node's own default for a report and the age
up to which its fusion still uses a sighting (`swarm/scenarios/landing_pads/fusion.py` `max_age_s`). The default
was 20 s until 2026-12-18: in that day's flights the swarm's decision came later than 20 s after the last
sighting and found none left. A longer life also keeps a wrong sighting longer; the kind's cap is 255 s. The
retry deadline of one report is not changed by it (`max_retry_s`, 15 s).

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

### Which detections are reported

One rule decides for the publisher, the video overlay and the guidance stream alike (`src/swarm_payload/filters.py`).
A detection is not reported when, in this order, its box is not inside the picture
(`dropped:invalid-detection`), its class is not in `reports.subjects` (`ignored:label`), its box centre lies in
the airframe mask (`ignored:airframe`), or its score is under `reports.min_confidence`
(`ignored:low-confidence`). The names in brackets are the counters in the status file.

**The airframe mask (`reports.airframe_mask`, default: none).** A camera tilted down sees parts of its own drone.
Drone 1's left landing leg carries a red band; in the flights of 2026-12-18 the model called it `red` at up to
93 %, and the node turned each into a bearing far from any target (56 boxes in one recording at 60 degrees down,
8 at 35). The mask is a list of at most 8 regions; a detection whose **box centre** lies in one is not reported:

```yaml
reports:
  airframe_mask:
    - rect: [0.0, 0.63, 0.19, 1.0]   # x0, y0, x1, y1 as fractions of the picture; 0 0 is the top left
    - rect: [0.92, 0.90, 1.0, 1.0]
    # - rect: [...]
    #   pitch_max_deg: -50           # optional: only while the configured camera pitch is -50 or steeper
```

- `rect` is in fractions of the picture, so it holds at any stream size.
- `pitch_min_deg`, `pitch_max_deg` (optional): the region applies only while the camera pitch is within them.
  The pitch is the configured one (`gimbal.pitch_deg`, else `camera.mount.pitch_deg`; negative is down), not a
  reading from the gimbal.
- `touching_edge: true` (optional): only boxes clipped by the picture's border are ignored (the report's
  `edge_clipped` rule, 2 px). An airframe part always enters from the border; a target wholly in view inside the
  region is then kept. In the recordings about a quarter of the leg's boxes did not touch the border, so the
  example does not use it.
- A masked detection is neither a sighting nor a guidance candidate or measurement; on video out it is drawn
  dimmed with `ignored: airframe`. The detection log still has every box.

The example above is drone 1's, sized from the recordings and detection logs of 2026-12-18 (1280 x 720, gimbal in
follow), every episode checked on the video (frames drawn with the logged boxes): the leg's band was detected
in three episodes, flight 3 at 252.9..253.1 s and 257.0..258.0 s and the 12:15 flight at 275.4..276.6 s, with
box centres from x 0 to 218 px and y 478 to 713 px (87 boxes at 0.5 and above); the right leg once, at the
bottom-right corner (flight 3, 236.4 s, centre 1246, 704). The rects add about 25 px of margin: x under 243 px
and y over 454 px on the left, the corner from 1178, 648. They take all 87 (the 2026-12-18 example before this,
`[0, 0.55, 0.08, 1]` and `[0, 0.40, 0.12, 1]` under -50 degrees, took 57: the 12:15 flight's leg reached x 218).
In follow mode the gimbal holds the camera level while the airframe leans, so the leg comes and goes with the
drone's attitude (in turns, when it brakes or accelerates) and is larger at a steeper tilt.
**The cost, measured:** at 0.5 and above, 276 boxes of other things are centred in these rects in the four logs
(the old example: 277), most of them real target pads at the left border: in the 12:24 flight a blue and a red
target pad sat at the left edge for 6 s and 3 s (seen on the video), and flight 3's red target pads at 251.4 s and
320.9 s were there for a moment. Run through `replay` with the heights of each flight (`min_confidence` 0.5,
`min_height_m` 10), the reports at `min_interval_s` change from 58/57/50 without a mask to 56/56/45 (flight 3,
12:15, 12:24): the paced reports barely change, because a target pad is reported again as soon as it leaves the
strip. A position mask cannot tell the leg from a target pad in the same place; a mask that follows the
airframe's attitude against the camera's would (backlog C8). Measure another airframe's own regions from a
recording and its detection log (`python -m swarm_payload.replay`, below) before copying these numbers.

**Do not make the mask a default; tape the band instead.** A fixed mask is a position, and the leg is not at a
position: while the gimbal follows the nose (`follow`) it holds the camera level and the airframe leans under it, so
the leg moves with the drone's attitude (box centres from x 0 to 218 px and y 478 to 713 px in the three episodes
above, larger at a steeper tilt), while a target pad at the border is exactly where the mask is. The mask costs
276 boxes of other things in these four logs, most of them real target pads, and it cannot be right for both. The
cause is the red band on the leg: **cover it with matt black tape, or take the colour off the leg (hardware)**, and
nothing needs masking. Keep `airframe_mask` empty by default; use it only as an opt-in, for a drone that cannot be
taped, knowing that cost, and measure that drone's regions.

**The confidence floor (`reports.min_confidence`, default 0.5).** What `targets_rgb_640` scored in the flights
of 2026-12-18 (on-chip threshold 0.2; the drone flew with 0.3):

| What | Score |
|---|---|
| The 1.5 m red sheet within 45 m slant range (30 px wide and more) | 0.62 to 0.92 (0.49 once, cut by the picture's border) |
| The same sheet at 63 to 69 m, flying towards it at 30 m height | 0.56 to 0.75 |
| The same sheet at 78 to 82 m (about 10 px wide) | 0.30 to 0.41 |
| Boxes in the air that located no steady point on the ground | half of them under 0.47, some up to 0.87 |
| One steady object 110 m from the sheet (not identified), seen for 27 s | 0.30 to 0.45, once 0.69 |
| The landing leg's red band | 0.30 to 0.93 (the mask's work, not the floor's) |
| The home mat's red disc from the ground | 0.32 to 0.92 (the height's work, not the floor's) |

Of the 197 sightings the node accepted that day, 0.5 would have left 101. 0.5 stays the default: it keeps every
close view of the sheet and drops most of what was not a target. **The cost is range.** At 0.5 the approach
above gave its first report at 69 m instead of 82 m, 3.5 s later; at 80 m the sheet (about 10 px wide) scored
0.30 to 0.41, under the floor. A search flown higher than the model reaches needs a lower floor
(0.3, with the mask, the height and the node's own fusion to carry the strays) or, better, a flight height at
which the sheet is 30 px wide. The floor alone does not stop a wrong sighting: the leg and the mat scored as
high as the sheet.

**Confirmation over time (`reports.confirm`, default: off).** With `count: N` a sighting reaches the publisher
only when the same subject was also detected in N - 1 other pictures of the `window_s` (1.0) before it, each
within `gate` (0.1) frame widths of it; the others are counted `ignored:unconfirmed`. Every sighting is judged
the same way, there is no state to get stuck in.

```yaml
reports:
  confirm:
    count: 2        # 1..10; 1: off
    window_s: 0.5   # 0.1..10
    gate: 0.1       # 0.01..1 frame widths between the box centres
```

Replayed on the recordings of 2026-12-18 (`count: 3`, 1 s): it removed 1.5 to 11 % of a recording's sightings,
the boxes that show in one or two pictures. It kept 302 of 305 sightings of the sheet in view. It did **not**
remove the landing leg (in view for up to a second each time) nor the steady object that was not the sheet:
what stays in the picture is confirmed, whatever it is. Its cost is the first report of a target at long range,
where the model finds it only in some pictures: 1.3 s later at a floor of 0.3, and 1.1 s and 3 s later at 0.5,
in the two approaches recorded. It is off by default for that reason; it is not shown on video out (a sighting it holds back is
drawn as counting) and it does not apply to the guidance stream, which has its own association.

**How often (`reports.min_interval_s`, default 2.0, range 0.5 to 60).** A lower value is accepted by the node:
a state kind is never refused for its rate, a newer sighting replaces the one the radio has not sent yet (`202`,
counted `coalesced`). It does not make the swarm decide sooner. The first sighting of a subject is never held
back by the interval (it goes out after `pose_wait_ms`), and the radio carries about 0.76 reports a second per
drone for all its subjects together (API v2 section 5.4): on 2026-12-18, at 2.0 s and with `red` sightings only, the node
already replaced 74 of 197 reports before they were sent. What a lower value buys is that the report the radio
takes next is at most that much younger. Every report costs two loopback requests (the pose, the publish) of
`node.requests_per_s` (4): 1.0 s is within it for up to two subjects, 0.5 s for one; beyond that the app's own
budget paces the reports and nothing is refused.

**Nothing from the ground (`reports.min_height_m`, default: off).** On 2026-12-18 the red disc of the home mat
was published as `red` at 84 to 92 % while the drone stood on it, 29 s and 69 s before two launches, and in the
climb the camera saw the launch site: each opened the mission's decision window before the search began. With
`min_height_m` set, a sighting is published only when the node's pose **at its capture time** is at least that
high above home:

```yaml
reports:
  min_height_m: 10
```

- The height is `position.alt_rel_home_m` of `GET /api/v2/pose?at_mono_ns=`, the lookup the publisher already
  makes for every sighting: no new request, no other source, and the node's value, not the app's guess. A pose
  without a usable height counts as too low (`skipped:height-unknown`).
- Counters: `skipped:below-min-height`. While the drone stands below the height, one pose lookup per subject
  every `min_interval_s` is all that happens. Readiness is not touched: standing on the ground is not a fault.
- **Only publishing.** Detection, video out (the boxes are drawn as counting: the picture does not know the
  height), the detection log and the guidance stream carry on, so a bench test, `install.sh status` and the
  preview show every detection. On a bench with a node whose drone stands on the table, set it to off (remove
  the key) to see reports published.
- It is height above **home**, not above the ground under the drone: over ground that rises or falls from the
  home point it is off by that much, and the flight controller's height drifts by a metre or two in a flight.
  Choose it well above that drift and well below the search height (10 m for a search at 30 m or more).
- The API's own rule is wider: an app should report only in the mission's search phase
  (`picture.self.phase`, swarm-orchestrator `docs/api/ai-app-procedure.md`). That is not implemented here; the
  height is what the pose already carries. A node that refused sightings outside the search would make this
  setting unnecessary.

**What the video shows.** A reported detection is drawn as before: a thick box in its class colour with class
and score above it. With `video_out.show_ignored` (default true) a detection that was found but is not reported
is drawn too, so that the viewer sees why it does not count: a one-pixel box in the class colour mixed with grey
and, below it, `red 87% ignored: airframe`, `ignored: low conf` or `ignored: not a subject` (a class the model
knows and `reports.subjects` does not map: with only `red: red` configured, blue and yellow targets appear this
way). The header counts them apart: `AI 1 det +2 ign`. `show_ignored: false` gives the picture of before
2026-12-18. The video never shows what the node did with a report (pose, range gate, fusion).

**Drone 1, from the flights of 2026-12-18.** In `/etc/swarm-payload/config.yaml`, under `reports:` (the drone
flew that day with `min_confidence: 0.3`, `ttl_s: 20` and none of the rest):

```yaml
reports:
  min_confidence: 0.5
  ttl_s: 60
  min_height_m: 10
  airframe_mask:
    - rect: [0.0, 0.63, 0.19, 1.0]
    - rect: [0.92, 0.90, 1.0, 1.0]
```

The mask is the one sized above ("The airframe mask"). With the earlier mask (`[0, 0.55, 0.08, 1]`,
`[0, 0.40, 0.12, 1]` under -50 degrees), of the 197 sightings the node accepted from drone 1 that day these settings
would have published 40: none of the 91 from the ground, none of the 23 centred in the leg's strip, and 40 of the
other 83, the ones at 0.5 and above. **Of flight 3's five published sightings at the picture's edge** (captured at
236.2, 251.4, 253.1, 257.0 and 320.9 s), the video shows the leg only at 253.1 s; 236.2 and 320.9 s are a red target
pad beside a green one at the left border, 257.0 s a red target pad at the right border, and 251.4 s a red object
sweeping out of the picture in a turn (no leg there). This mask removes 251.4, 253.1 and 320.9 s; a position mask
cannot keep the two real ones. Not flown with these settings yet; drone 1's configuration is not changed by this
repository. `confirm` stays off.

**Trying settings on a recorded flight.** `python -m swarm_payload.replay --config CONFIG LOG.jsonl ...` runs
detection logs ("The detection log", below) through the same code with the `reports:` section of a
configuration and prints, per log, the boxes each check stops, the sightings left and the reports they would
make at `min_interval_s`. `--heights FILE` ("<monotonic seconds> <metres above home>" per line, from the node's
flight log) lets it apply `min_height_m` too; `--pitch` overrides the camera pitch the log records. It reads
files only. It cannot say which box was a real target: look at the recording for that.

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

### SIYI A8 mini over RTSP (camera.backend: rtsp)

An Ethernet camera's RTSP stream as the frame source (`RtspSource` in `cameras.py`; plan row T5 in
[docs/camera-integration-2026-12-16.md](docs/camera-integration-2026-12-16.md)).

**Measured on the real camera and Pi (drone 1, 2026-12-15):**

- The stream is `rtsp://192.168.144.25:8554/main.264`; the path `/video1` answers 404. Server: LIVE555
  2019.08.12. Codec **H.265** (rtpmap `96 H265/90000`), 1280x720, 30 fps, about 1570 kbit/s. The address
  can be changed on the camera, so the URL is configuration.
- The Pi's OpenCV is 4.10.0, built with FFmpeg and with GStreamer 1.26.0. The `ffmpeg` and `gst-launch`
  command-line tools are not installed; the stream is read through `cv2.VideoCapture` only.

**Configuration** (under `camera:`; with it set `width`, `height` and `fps` to the stream's own):

```yaml
camera:
  backend: rtsp
  width: 1280
  height: 720
  fps: 30
  rtsp:
    url: rtsp://192.168.144.25:8554/main.264
    transport: udp              # udp | tcp
    transport_api: ffmpeg       # ffmpeg | gstreamer: which OpenCV VideoCapture backend opens it
    codec: h265                 # h264 | h265 (builds the GStreamer pipeline; FFmpeg reads it from the SDP)
    latency_ms: 200             # EXAMPLE for a camera not measured yet. Required, no default. The A8 mini's
    latency_sigma_ms: 50        # measured 132 and 25 are in deploy/config.siyi_a8.yaml (docs/camera-guide.md 4.2)
    # stream_clock_sigma_ms: 15 # set: the capture time comes from the stream's own timestamps (below)
    stall_timeout_s: 3          # 0.5..30
    max_frame_age_ms: 200       # 10..5000
    open_timeout_s: 5           # 1..30
    # gstreamer_pipeline: "..." # only with transport_api: gstreamer; replaces the built pipeline
```

Every key is checked (an unknown key, a URL that is not `rtsp://`, or a value out of range is exit 2), and
the block is checked whenever it is written, whichever backend is selected. `sensor_id`, `sensor_model` and
the forbidden lists are libcamera's: this backend does not use them and the start-up camera selection is
skipped. `capture_sigma_us` is refused with this backend (`latency_sigma_ms` is the sigma). Credentials in
the URL are never logged.

**How it works.**

- **One frame in flight.** `cv2.VideoCapture` queues frames internally, so a reader thread reads as fast as
  frames come and keeps only the newest (`overwritten` counts the rest); the pipeline is handed the newest
  frame not yet returned, and one older than `max_frame_age_ms` at hand-off is dropped (`stale_dropped`).
  The counters are in the status file under `camera`.
- **Capture time = arrival - `latency_ms`.** The camera gives no capture clock the app can trust. The
  arrival is taken on the monotonic clock when the decoded frame comes out of OpenCV; the report carries
  `basis: arrival` (API v2 has three basis names and the node uses the basis only for its default sigma)
  with `sigma_us` = `latency_sigma_ms`. API v2 payloads are unchanged.
- **The stream's own clock (`stream_clock_sigma_ms`, `streamclock.py`).** An arrival carries the jitter of
  the network, the decoder and the scheduler; the camera's frame timestamps do not. With this key set, the
  offset between the two clocks is the median over the last 250 frames, the arrival is replaced by
  `timestamp + offset`, and this sigma is sent. `latency_ms` is still subtracted, so the sigma must include
  that number's own uncertainty: no timestamp can reveal it.
  **Late frames (a defensive guard).** A frame that arrives seconds after its capture (a stall, a decoder backlog
  flushed at once) would be timed from its arrival minus the latency, and in a turn its ray would be tens of degrees
  off. The 1.8 s bursts (a 38 degree error at flight 3, 236.4 s) were seen in the front recorder's `pictures-*.txt`
  (`deploy/record_camera.py`), not in this app's reader; they were most likely a recorder artefact (SD writes block
  the recorder's RTSP reading: 40 % of bursts began during an SD stall over 1 s, against 10 % at random times), which is
  likely but not proven. The armed-only RAM-ring recorder on branch `fix/recorder-armed-only` removes that SD
  blocking. This app has no evidence of late frames. With this key set it is timed by its timestamp and the offset of the frames before it, whatever
  its arrival: a lag of `LATE_MS` (100 ms) or more is counted (`stream_clock_late`, logged `stream-late-frame`), and is not
  taken for a clock step unless it lasts 100 frames (the offset is the median of the frames that were not late, and no time is given until a second of on-time frames is known, so a lag soon after an open, in the first half second too, cannot drag it onto itself; every span of the clock is in seconds and made into frames by the camera's rate: window 10 s, baseline 1 s, step 0.48 s, lag 4 s) (4 s; then it cannot be told from one). **While the clock is not
  known** (the first 25 frames after an open, and after any shift, wrap or reset of the timestamps; GStreamer's
  default buffer mode makes a shift of 19 to 36 ms, 1 to 3 s after opening the A8, the shipped `buffer-mode=none` none
  in 270 s) **the frame is dropped** (`stream_clock_dropped`), not timed from its arrival, for at most 1.8 s; a clock
  still unknown after that (timestamps that do not tick evenly) is unusable: frames keep their arrival and
  `latency_sigma_ms` (`stream_clock_fallbacks`, `stream_clock_unusable`, readiness `camera-clock`, logged). Without
  `stream_clock_sigma_ms` nothing separates a late frame from a recent one: **set it** (the shipped A8 configuration
  does). The guidance session also refuses a frame captured no later than the last one it took
  (`dropped:out-of-order-frame`) before any track sees it. OpenCV exposes the stream timestamp only as
  `CAP_PROP_POS_MSEC` (FFmpeg and GStreamer backends; the RTP timestamp itself is not reachable). **Evidence:** the
  three payload logs of 2026-12-18 (38,870 frames) show no stall: the longest gap between arrivals is 0.11 s, so
  the payload shows no late frames at all; no recording carries the per-frame stream timestamp next to the arrival, so the guard is proved on synthetic stalls, flushed
  backlogs, a wrap and a restart (tests/test_streamclock.py, tests/test_rtsp_source.py), **not on a replay of flight 3's own bursts**.
- **FFmpeg (default):** `OPENCV_FFMPEG_CAPTURE_OPTIONS` is set to
  `rtsp_transport;<udp|tcp>|fflags;nobuffer|flags;low_delay|timeout;<open_timeout_s in µs>` immediately
  before each open (the variable is process-wide and read at open; the app opens one stream), and OpenCV's
  own open and read timeouts are set where it has them.
  **GStreamer:** `rtspsrc location=<url> protocols=<udp|tcp> latency=0 buffer-mode=none ! rtph265depay ! h265parse !
  avdec_h265 ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false` (the
  h264 elements for `codec: h264`). Hardware H.265 decode on the Pi 5 is not built: `gstreamer_pipeline`
  is the hook for it once a pipeline has been tried on the Pi.
- **Faults** go through the camera stage's existing mechanism (above): a failed or timed-out open, failed
  reads (5 in a row), a frame that is not `height` x `width` x 3 uint8 (refused, never resized) or no frame
  for `stall_timeout_s` degrade readiness (`camera`, with the reason) and the stream is closed and reopened
  after 1, 2, 4 ... 30 s. Closing waits 2 s for the reader; a reader stuck inside an OpenCV call is
  abandoned (`camera-close-timeout` in the log, `readers_abandoned`) and releases the stream when its call
  returns. With more than 2 stuck at once the app stops and exits 1 for systemd to restart it.

**The unit's network sandbox.** `deploy/swarm-payload.service` allows no address but localhost
(`IPAddressDeny=any`, `IPAddressAllow=localhost`) and stays that way. `deploy/install.sh` writes the drop-in
`/etc/systemd/system/swarm-payload.service.d/20-network.conf` from the configuration file (it asks
`python -m swarm_payload.provision allow`, and `deploy/net-allow.sh` writes the answer): one
`IPAddressAllow=` line per host the configuration names, each a single IPv4 address, never a network.
For `deploy/config.siyi_a8.yaml`:

```
[Service]
# camera
IPAddressAllow=192.168.144.25
# gimbal
```

- The camera's URL (and `gimbal.host`) must be an IPv4 address: a name is refused, because the unit allows
  addresses and a name resolved at install time is not the name resolved in flight.
- **Ports are not limited.** systemd filters by address, for every process of the unit; it has no per-port
  filter. The service uses RTSP on 8554/TCP and the SDK on 37260/UDP, but nothing in the unit stops another
  port of the same host. With `transport: tcp` (the shipped setting) the video travels inside the RTSP
  connection; with `transport: udp` the camera sends RTP to ports the reader opens, which the same address
  line lets in.
- Change an address in the configuration, then run the installer again: the drop-in follows.
  `sudo deploy/install.sh status` fails its `sandbox` check while the two differ.

**Not verified.** The source was built against a fake capture and, opt-in, a local video file through
OpenCV 5.1's FFmpeg on a laptop (`SWARM_PAYLOAD_TEST_CV2=1 python -m pytest tests/test_rtsp_source.py`).
On drone 1 the real stream has since been read through it by the standalone preview and the delay tool, over
TCP with OpenCV's FFmpeg (the two sections below say what was measured). Still not verified: `transport: udp`,
the GStreamer reader when the stream stalls or the camera restarts, hardware decode (not attempted),
and **the service itself reading this camera inside the unit's sandbox with the drop-in** (it has run only on
a laptop, with fakes).

### Camera blind (corrupt and blank frames, stream gaps)

On drone 1's flight 3 of 2026-12-18 (286.47..288.51 s) the A8's H.265 stream lost its references for 2.0 s: the
decoder filled 51 frames with its concealment (the separate recorder saw the same frames, so it is the stream). The
detector ran on them, saw nothing, and the guidance stream reported "looked and saw nothing" 25 times a second. The
camera stage now judges every frame as it arrives (`streamhealth.py`; 0.9 ms per frame on the laptop, **not
measured on the Pi**):

```yaml
camera:
  blind:
    enabled: true
    mid_value: 130          # the decoder's concealment fill in BGR (Y = U = V = 128)
    mid_tolerance: 3
    mid_enter_fraction: 0.5 # blind "grey" begins at this share of the examined blocks flat at ONE exact mid value ...
    mid_fraction: 0.06      # ... and lasts while it stays at this one (the real spell: 0.72 falling to 0.12)
    solid_fraction: 0.90    # blind "flat": this share flat at one exact value of any colour (a blank frame)
    block: 8                # the codec's block; every 3rd block row and column is examined (block_stride)
    gap_ms: 250             # a frame captured this long after the previous one ends a counted gap
    seen_max_mid: 0.5       # a detection whose box holds less than this share of the concealment's blocks proves it sees
```

**The signature, and why not "grey".** What libavcodec fills in for what it cannot reconstruct is one value,
mid-scale, colourless and identical in every such block: BGR (130, 130, 130). The first version called any
mostly-colourless frame blind, which flagged plain grey ground; the independent review of 2026-12-18 encoded
synthetic concrete, smooth asphalt, overcast sky and clipped sky over concrete with libx265 and a colourless-and-flat
rule flagged up to 20 of 20 frames at 600 kbit/s, because the codec zeroes the residual of faint texture and leaves
exactly flat blocks. Those blocks are at the scene's own grey (many values, none the decoder's); the concealment is
one value. A blank frame in any colour, e.g. (0, 135, 0) or (0, 0, 200), is one value over the picture, which a
global standard deviation could not tell from a colourful scene.

**The evidence** (`tools/blind_scan.py`, the service's own function on every frame, decoded by FFmpeg at full size):
all of drone 1's recordings of 2026-12-18, 55,549 frames in 189 files. The 51 concealed frames (segment `-11/00004`,
frames 624..674) have a concealment share of **0.120 to 0.723** (threshold 0.06); **all 55,498 other frames have
0.0**; their solid share is at most 0.051 (threshold 0.90). Exactly the 51 were flagged, none of the others. The
same function on 23,367 frames of the earlier archive (`drone1-camera-archive`, 443 files, the first 595 files of
the scan): none flagged, solid share at most 0.393. The four H.265 grey-ground scenes (`tests/fixtures`, 600 kbit/s, 20
frames each; 1.5 and 4 Mbit/s were also tried) have a concealment share of at most 0.027 and a solid share of at
most 0.574. Zero false alarms in 55,498 frames bounds the per-frame rate below 5.4e-5 at 95 % confidence (3/n);
consecutive frames are correlated, so the independent evidence is smaller, and nothing is claimed for scenes
unlike these (fog, a lens cap, another camera, a decoder with another fill value, GStreamer's colour conversion
on the Pi, which was not part of the scan). A uniform blown-out sky filling 90 % of the picture is also "flat":
a picture with nothing in it to see. Gaps: the detector's spacing on the same flights was at most 90 ms (40 ms
typical), so 250 ms is 2.8 times anything seen.

**The decoder's own flag.** PyAV 19.1.0 installs from an `abi3` aarch64 wheel (`manylinux_2_28`, Python 3.12 and
up, so Debian 13's 3.13 qualifies; **not tried on the Pi 5**). On the recording of flight 3 its `frame.is_corrupt` was
false for all 51 concealed frames, but FFmpeg logged one error line per broken frame ("Could not find ref with POC
n", "Error constructing the frame RPS", 51 of them, POC 0..50, in the first loop of the test): a PyAV capture
backend that counts those log lines per decode call would give the decoder's own signal. That means replacing
OpenCV's capture by PyAV for the RTSP source, which changes the default path, so it is **not done**: opt-in only
once proven on the Pi with the live stream. The pixel signature stays the always-on check.

**Ground of exactly the decoder's grey (second review, 2026-12-18).** A red target pad (160 px) on luma-128 ground with
noise of sigma 1 to 2, libx265 at 600 kbit/s (`tests/fixtures/target_pad_on_mid_grey_*.mkv`, 20 frames each) has the
concealment's blocks over 0.34 to 0.96 of every frame, so the per-frame signature flagged 20 of 20 with the target pad in plain
view. No number of one frame tells this from the real spell (0.72 falling to 0.12), and the share's *rise* does not
either: on such ground consecutive frames move it by 0.13 (tried and dropped). What a concealed picture cannot do
is show a target on real colour, so **a detection of 32 px and more whose box holds less than `seen_max_mid` (0.5) of the
concealment's 8 x 8 blocks AND at least `seen_chroma_share` (0.45) of pixels whose saturation, (max - min) / max, is `seen_chroma` (0.35)
or more (pixels under value 30 never count as coloured and stay in the share's denominator) proves the camera sees** (`streamhealth.blind_unless_seen`): that frame is used as a picture (counter
`blind-seen`; the detection log still records the frame's `blind` flag, the signature). The block share alone was
too loose (third review: from frame 634 of the real spell most boxes hold under 0.5, the picture is still grey noise, so any
detection, a false one too, cancelled frames 634..674); the concealment is colourless. Measured over the real spell
(frames 624..674, 450,330 boxes of 32 to 300 px on a 20 px grid, every one a false detection): **0 excused**. **Real margins
(drone 1, 2026-12-18; round 4):** the real spell's boxes holding under 0.5 concealment (779,947 of 32 to 96 px) reach
a saturation share of **0.35** at most (the airframe's leg); the real target pad's detector box **0.59** (14 more target
pads found by colour in 24 recordings: 0.59 to 0.65); a shadow of x0.35 takes it to 0.52 (a plain channel difference, the
former rule, 0.38: refused); the box at 1.2 times 0.42 and at 1.5 times 0.28, both **refused** (the frame then stays blind and
the stream silent, the safe side). The threshold 0.45 sits 0.10 above the spell and 0.07 to 0.14 below the target pad; the
synthetic fixtures (share 1.0) say nothing about it. One spell and one drone: not a proof for other ground. **Migration:** `seen_chroma` was an integer channel difference (50) in the
third review's commit and is now a saturation fraction (0.35), `seen_chroma_share` 0.4 became 0.45; the old value is not
converted: a configuration that still says `seen_chroma: 50` is refused at start with a `ConfigError` naming the key (the
range is 0.05 to 1). It was never in a deployed file (the shipped examples have it commented out). A box inside the concealment, or under 32 px, excuses
nothing; with no detection the flag stands, so on such ground with no target pad
in view the guidance stream is silent (the node holds, then releases `stale-stream`) instead of saying `visible:
false`. Limits: a concealed frame with a detection on its still-valid part is used (no such frame occurred in
the 51); decoder error lines (above) would remove the ambiguity, and are not wired.

**Smooth grey at the A8's rate (second review, 1.6 Mbit/s).** Luma-128 smooth ground coded at 1.6 Mbit/s reaches a concealment share of 0.10 to 0.33 and was flagged in 11 to 18 of 20 frames by the 0.06 threshold alone. A spell now **begins** at 0.5 (`mid_enter_fraction`; the real one began at 0.72) and lasts while the share stays at 0.06 or more; on 2026-12-18's frames 618..680 that still flags exactly 624..674 (51 of 51) and none of the 12 around them; the two smooth fixtures (`tests/fixtures/grey_ground_*128_1600k.mkv`) give none. The cost: a concealment that begins below 0.5 is not caught until it grows (one event is the whole evidence). The check above (a detection on real content) remains for ground that is grey enough to begin a spell.

**What a blind frame does:** it is still drawn and logged (`blind` in the detection log), its boxes are not
sightings (`dropped:camera-blind`), and the guidance stream sends nothing for it (above, "Guidance stream").
Readiness carries `camera-blind` while it lasts; the log says `camera-blind` and `camera-sees` (with the spell's
length); counters `camera-blind:grey|flat` and `stream-gaps`. **Tested on a laptop and on the recorded video only;
not yet run on the Pi.**

### Readiness

`/run/swarm-payload/status.json` (rewritten every `interval_s`, only above the `min_free_mb` floor):
`ready`, `reasons` (`starting:*`, `camera`, `camera-stalled`, `detector`, `node-unreachable`,
`node:<code>`, `not-permitted:<code>`, `camera-mount-mismatch`, `gimbal`, `guidance:<code>`, `camera-blind`,
`hung:<worker>`, `accelerator:recovering`, `accelerator:failed` ([AI accelerator recovery](#ai-accelerator-recovery)), ...), counters, queue depth, `stream` (blind frames and spells, gaps, the longest of each: "Camera
blind"), and with those parts configured `gimbal` (its state, the mode, the pitch wanted and read) and
`video_out` (the encoder's counters; with `sink: udp` also `udp`, the sender's: [Video out](#standalone-preview-and-video-out)). Video out is never a readiness reason. systemd gets `READY=1`, a `STATUS=` line, and `WATCHDOG=1` only while the camera, detector and
publisher workers make progress (a call stuck in a driver gets the service restarted).

**Restart behaviour.** Nothing is persisted. A restarted app gets a new run id (so its Idempotency-Keys
never collide with its previous life's), re-reads the picture and cameras, and opens a fresh event
stream; sightings in flight are lost, and the next frames replace them. A node restart is seen as
`stream.reset`; the app re-reads everything and carries on.

### AI accelerator recovery

**The fault** (drone 1, 2026-12-21, kernel 6.18.65+rpt-rpi-2712, `hailo_pci` 4.23.0; the kernel and payload logs
are in [docs/incidents/2026-12-21-drone1-hailo/](docs/incidents/2026-12-21-drone1-hailo/)). Twice in two boots
the Hailo-8 stopped answering when its driver woke it from low power, and every open after that failed with
`ENXIO` (`Device disconnected while opening device` in the kernel log, `detector-open-failed` "Failure in hailort
driver ioctl" in the app's, every 30 s) until something reset the device: no detections and no standoff for a
whole flight. Power was fine (`get_throttled` 0x0).

- Boot of 13:29: at the app's first open, `Refused to change power state from D3hot to D0`, then disconnected.
- Boot of 13:20: the app worked from 13 s, logged nothing more after 22.3 s and was killed by systemd's watchdog
  at 84.7 s; the driver's shutdown message to the device then timed out (`hailo_nnc_driver_down, timeout waiting
  for shutdown response`) and every open of the restarted app failed. Why the app stopped at 22.3 s is **not
  known** (nothing logged; a call stuck in the driver is a candidate, not shown).
- The driver (hailort-drivers 4.23.0, `linux/pcie/src/fops.c`, `pcie.c`) puts the device in D3hot after loading
  and whenever its last user closes it, and wakes it to D0 at the next open, unless `no_power_mode` is set; on
  drone 1 it is not (`/sys/module/hailo_pci/parameters/no_power_mode` = N). Both failures are at that wake.
- `WARNING ... find_vma+0x6c/0x80`, `lr : hailo_vdma_buffer_map+0x8c/0x620 [hailo_pci]`: the 4.23.0 driver calls
  `find_vma()` without the mm lock, which this kernel asserts. It is a warning, not an oops, and it appears at
  **every** model load (24 times), on the healthy boots too (13:36, and after the recovery at 13:29): it is not
  what lost the device. hailort-drivers v4.24.0 takes the lock (`linux/vdma/memory.c`); moving to it means moving
  the pinned HailoRT with it (backlog C14).
- A reboot cleared it. So did, on the ground at 13:31, with the app stopped: `modprobe -r hailo_pci`, `echo 1 >
  /sys/bus/pci/devices/0001:01:00.0/remove`, `echo 1 > /sys/bus/pci/rescan`, `modprobe hailo_pci` (unload in 0.8
  ms, `/dev/hailo0` 0.17 s after the rescan; the app then logged `hailo-open` and `recovered starting:detector`).

**What runs now.** The app stays unprivileged; a small root helper does the reload:

1. The detector stage counts failed opens in a row. From `detector.recovery.after_open_failures` (3: the opens at
   0, 1 and 3 s) it rewrites `/run/swarm-payload/accelerator-recover.request` (its own runtime directory), at
   each failed open (spaced by its backoff, 1 s doubling to 30 s) until the helper answers. It has no handle on
   the device while its open fails. It never asks for a failure that is not the device's: a model file that does
   not load (`ModelFileError` and other configuration `ValueError`s), a HEF that is not there, a HailoRT that is
   not installed; these stay `detector` "open: ..." with the normal backoff. Every other error asks (HailoRT's
   own exceptions too: the real fault came as `HailoRTDriverOperationFailedException` "Failure in hailort driver
   ioctl", ENXIO underneath).
2. `swarm-payload-accelerator.path` sees the file change and starts `swarm-payload-accelerator.service`, a
   oneshot (`python -m swarm_payload.accelerator`), which also runs **at every boot before the app** (the boot
   check). The helper never reads the request: it opens and closes `/dev/hailo0` itself, and
   - when that works, does nothing (`healthy`, or `recovered` after a reload);
   - when the driver is held by anyone (`/sys/module/hailo_pci/refcnt` not 0), does nothing (`busy`): a driver is
     never pulled from under a process. The detail names the holders (`pid (command)`) when the helper can read
     them; its unit keeps only `CAP_SYS_MODULE`, so another user's process (the payload's, for one) shows as
     "holder unknown". Held through `max_busy` (5) looks in a row: `failed` with the reboot advice. Each look is
     one app request, 4, 8, 16 and 30 s apart, so 5 looks are a holder that stayed at least 58 s (a passing
     `hailortcli` holds for seconds: assumed, not measured). The holder may be the payload itself (a HailoRT
     handle left open by a failed open, not seen so far): then `sudo systemctl restart swarm-payload` frees it
     and the next request reloads; otherwise reboot the Pi on the ground, disarmed;
   - else, at most `max_attempts` (3) times per boot, spaced by `backoff_s` (30 s) doubling to `backoff_max_s`:
     `modprobe -r hailo_pci`, PCIe remove of every device of vendor 0x1e60, rescan of the PCIe port above it (only
     that port's buses: never domain 0002 with the RP1's Ethernet, USB and cameras; the whole bus only when the
     device is no longer on it), `modprobe hailo_pci`, wait for `/dev/hailo0` (`device_wait_s`), open it again.
   - A `modprobe` still running after `step_timeout_s` is taken as stuck in the kernel (the module cannot be
     unloaded): `failed` at once. After the last attempt: `failed`. Either way the state says "reboot the Pi on the
     ground, disarmed (the swarm node restarts with it)", and the helper does nothing more in this boot.
   - If the reload gave `/dev/hailo0` a new device number, it restarts the payload (its unit allows the device by
     the number it had at start).
3. The helper writes `/run/swarm-payload-accelerator/state.json` (`state`, `attempts`, `max_attempts`, `detail`,
   monotonic times, `busy`). While its own open fails, the app reads it each second: readiness
   `accelerator:recovering` or `accelerator:failed` with the detail, the video header `AI ACCEL RECOVERING 1/3` or
   `AI ACCEL FAILED - REBOOT ON GROUND` beside `NO DETECTOR`. What the app does with the helper's answer to its
   request:
   - `recovered` from a reload made since the request: it opens at once instead of waiting out its backoff;
   - `healthy` (or `recovered` repeating an earlier reload): the device opens for the helper, so the app's open
     fails for another reason (a HailoRT or sandbox refusal, say). It keeps its backoff, readiness says
     `detector` "detector open failing; accelerator healthy: <error>" (counter
     `accelerator:healthy-open-failing`), and it stops asking for that kind of error (its class and errno): an
     error of another kind asks at once (the device may have dropped since, ENXIO after a "device in use"),
     the same kind again after `reask_after_s` (300 s; log `accelerator-asking-again`). A request written while
     the helper is mid-reload (`recovering`) still takes that reload's `recovered` as news and opens at once. Before 2026-12-22 that answer reopened at once and asked again,
     a loop every 1-3 s that started the root helper each time until systemd's start limit (30 per 300 s)
     refused it for the rest of the boot;
   - `waiting`, `busy`, `recovering`: the request stands and the next failed open asks again (at most every 30 s).
   Log events: the app's `accelerator-recovery-requested`, `accelerator-healthy-open-failing`,
   `detector-reopen-after-recovery`, `detector-opened-after-failures`; the helper's `accelerator-healthy`,
   `accelerator-lost`, `accelerator-busy`, `accelerator-busy-exhausted`, `accelerator-recovery-start`,
   `accelerator-pci-removed`,
   `accelerator-recovered`, `accelerator-recovery-failed`, `accelerator-recovery-waiting`,
   `accelerator-recovery-hung`, `accelerator-recovery-exhausted` (`journalctl -u swarm-payload-accelerator`).
4. `sudo deploy/install.sh status` (the doctor's `accel` line) shows the last state.

**No automatic reboot, on purpose.** The Pi also runs the swarm node, its VIO and the radio; a reboot takes all of
them down for about a minute, and the helper has no trusted, authenticated source for "disarmed and on the
ground" (the node's API gives the app a token with the `app` scope, and the helper would need its own). The
operator decides from `accelerator:failed`. A reboot step could be added to the helper's sequence later, behind
the node's armed state, without changing the state file or the app.

**Not on the C2 yet.** The app's readiness reaches the status file, systemd's `STATUS=` and the video (drone 1's
HM30 link); API v2 has no way for an app to report its own health to the node, so the C2's own panels do not show
it (backlog C14, an API gap for swarm-orchestrator).

**What is proven and what is not.** Proven on drone 1: the fault, and that this reload sequence (with
`/sys/bus/pci/rescan`, by hand) brings the device back once. Not proven: the helper and its units on a Pi (tests
with a fake machine and a scratch sysfs only), the port-scoped rescan, a second recovery in one boot, a recovery
while armed, the device-number change. On the bench (props off, the app running): `sudo sh -c 'echo
0001:01:00.0 > /sys/bus/pci/drivers/hailo/unbind'` takes the device from the driver; the app's opens then fail
and after three of them the helper should log `accelerator-recovery-start` and `accelerator-recovered`, and the
app `detector-opened-after-failures`. (Check the driver's directory name with `ls /sys/bus/pci/drivers/` first; an
unbind is not the D3hot fault, only a way to make the open fail.) Expected timing, from the code, not measured: the
detector's failure streak closes it, its opens fail about 1, 3 and 7 s later and the third asks; the helper waits
up to `device_wait_s` (10 s) for `/dev/hailo0`, then reloads; the app opens within a second of `recovered`. Pass:
`detector-opened-after-failures` within 30 s of the unbind, one `accelerator-recovery-start` (attempt 1) and no
further helper run in the next 5 minutes, `state.json` `recovered` with `attempts` 1, and no `detector` or
`accelerator:*` reason left in the readiness.

**Prevention, not on by default.** `deploy/host-setup.sh` reports the driver's power mode, and `sudo
deploy/host-setup.sh --apply --hailo-always-on` writes `options hailo_pci no_power_mode=Y` (Hailo's own
`/etc/modprobe.d/hailo_pci.conf` says to set it where the platform does not support the D3 transition): the
device then stays in D0 and the wake that failed never happens. It takes effect at the next boot. It is not
proven to prevent the fault and costs some idle power (not measured): the owner's decision (backlog C14).

## Running on a Pi

With the SIYI A8 mini as the camera, follow [the next section](#running-as-a-service-with-the-siyi-a8-mini)
instead: it is the same installer with the camera's options.

1. System packages: `deploy/host-setup.sh` lists what is missing and `sudo deploy/host-setup.sh --apply`
   installs it (`python3-venv python3-setuptools python3-numpy python3-picamera2 python3-opencv`, and
   `python3-hailort` 4.23.0-1, held). The Hailo kernel driver is Raspberry Pi's AI Kit instructions'.
2. Install from a checkout: `sudo deploy/install.sh` (idempotent; `--enable`, `--start`; every option is in
   the script's header and `--help`). It creates
   the `swarm-payload` user (groups `video`, and the Hailo device's group if needed; never `dialout`),
   `/opt/swarm-payload/venv` with hash-pinned dependencies, `/etc/swarm-payload/config.yaml` from the
   example (never overwritten), the systemd unit, and the AI accelerator's check and recovery
   (`swarm-payload-accelerator.service` and `.path`, enabled with the service: [AI accelerator
   recovery](#ai-accelerator-recovery)).
3. Token: on the node, as the node's user, `python -m swarm.api.clients --file <security.api_clients_file>
   add --id payload --scope app` (the file the node's config names, e.g.
   `/opt/swarm-orchestrator/secrets/api-clients.yaml`; `--file` is required), then restart the node (it
   reads the file at start). Put the printed token in `/etc/swarm-payload/token` (root:swarm-payload,
   mode 640; a world-readable token is refused). To rotate it, replace the file: the app re-reads it on
   the next 401.
4. The node's drone profile must declare the front camera, or bearing reports answer 409 and the status
   shows `camera-not-declared`. In the node's config, top-level `cameras` (swarm/config.py CameraConfig):
   `id: front` (= `camera.camera_id`), a `mount` block with `roll_deg`/`pitch_deg`/`yaw_deg` as fitted (body
   FRD, Z-Y-X; negative pitch is down; it must match `camera.mount` within `tolerance_deg`) and `offset_m`,
   an `intrinsics` block with `width_px`/`height_px`, `hfov_deg`/`vfov_deg` and, when calibrated,
   `fx_px`/`fy_px`/`cx_px`/`cy_px` (+ `distortion`), and `attitude_sigma_deg`. What must agree between the two
   files: [docs/camera-guide.md](docs/camera-guide.md) section 5.6. The signed mission must grant the app
   `bearing_sighting.v1` and name the subjects.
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

The unit: `CPUQuota=180%`, `MemoryMax=768M`, `Nice=5`, no core pinning (CPU budget, below);
`ProtectSystem=strict`, `NoNewPrivileges`, loopback-only networking plus the installer's drop-in for the
addresses the configuration names, `DevicePolicy=closed` with only V4L2/media/DMA-heap devices and
`/dev/hailo0`. The accelerator's helper unit runs as root for its few steps only, with `CAP_SYS_MODULE` as its
one capability, no network, and the syscall filter `@system-service @module`.

## Running as a service with the SIYI A8 mini

For a drone whose front camera is the SIYI A8 mini on the Pi's Ethernet port. Built and tested on a laptop
on 2026-12-15 and installed on drone 1 on 2026-12-16; the installed service has run there since then, on the bench only (what is and is not verified:
the end of this section). The address plan is under [Standalone preview and video out](#standalone-preview-and-video-out).

### 1. Install

The commands, in order: [docs/camera-guide.md](docs/camera-guide.md) section 5.3. What the two scripts do:

- `host-setup.sh` looks after the host packages: `python3-hailort` exactly 4.23.0-1 (installed when missing,
  never replaced when another version is there, every installed Hailo package held), the Raspberry Pi OS
  Python packages, `ffmpeg` only with `--video`, and it reports `/dev/hailo0`, whether OpenCV has FFmpeg, and the
  Hailo driver's power mode (changed only with `--apply --hailo-always-on`: [AI accelerator
  recovery](#ai-accelerator-recovery)).
  `--apply` needs the package archive reachable and refreshes the package lists first (old lists made apt
  refuse a package on drone 1 on 2026-12-16).
- `install.sh` points `node.url` at this drone's node: the port is `api.port` of the one
  `/opt/swarm-orchestrator/config/node-*.yaml` on the Pi (5000 + the drone's number). With none, or more than
  one, it leaves the value and says so.
- `install.sh --camera siyi-a8` writes `/etc/swarm-payload/config.yaml` from `deploy/config.siyi_a8.yaml`
  when the Pi has none. An existing configuration is kept; `--replace-config` replaces it and keeps the old
  one beside it as `config.yaml.before-<UTC time>`. It installs the unit and the drop-ins (ordering after the
  node, the apps slice, the network sandbox) and prints a summary. Running it again changes nothing.
- `--model DIR` copies the model (`best.hef`, `metadata.yaml`, `nms_config.json`;
  [models/MODELS.md](models/MODELS.md)) to `/opt/swarm-payload/models/<DIR's name>/`. The configuration pins
  `best.hef` by sha256 and another file is refused before anything is changed.

### 2. Configure

`/etc/swarm-payload/config.yaml`, as shipped for this camera:

| Block | What it says | Change it when |
|---|---|---|
| `node.url` | this Pi's node; set by the installer from the node's own configuration | never by hand, unless the installer says it could not |
| `camera.rtsp` | `rtsp://192.168.144.25:8554/main.264`, TCP, H.265 1280x720 at 25 fps, GStreamer, `latency_ms: 132`, `latency_sigma_ms: 25`, `stream_clock_sigma_ms: 15` (157 measured with the light on 2026-12-16, less about 25 for the monitor) | another camera address, or a new delay measurement |
| `camera.mount` | pitch -35 (negative is down): the angle the gimbal is set to, not a measurement (the measured difference is the node's `mount.pitch_offset_deg`) | another angle; it must stay within 5 degrees of `gimbal.pitch_deg` |
| `gimbal` | `mode: follow`, `pitch_deg: -35` (owner, 2026-12-18; the template said fpv at -40 until 2026-12-20), the SDK at `192.168.144.25:37260` | another angle: change it here **and** in `camera.mount` **and** in the node's camera declaration |
| `guidance` | `enabled: true`, `ground_gate.enabled: true` (round 7; owner, 2026-12-19) with `spacing_m: 25`, `ceiling_frac: 0.5` stated (a 12.5 m ceiling; owner, 2026-12-20): a standoff needs the stream | never off on a drone that flies visits |
| `detector.hailo` | `targets_rgb_640/best.hef` and its sha256 | another model |
| `reports.subjects` | `red`, `blue`, `yellow` to the mission's subject ids | the mission names them differently |
| `video_out` | **off**; `sink: udp`, `udp_target: 192.168.144.30:5600` | never by hand: `install.sh --video` / `--no-video` |

**Identity with the node.** The app sends no name: the node knows it by its token. An API client is one
entry of the node's clients file (`security.api_clients_file`; the node's installer puts it at
`/opt/swarm-orchestrator/secrets/api-clients.yaml`, mode 600, the node's user) with an id, its scopes and
the SHA-256 of its token. The id is chosen when the client is added, and this repository's installer and
documents use **`payload`**:

```
# on the Pi, as the node's user; prints the token once (it is not stored anywhere else)
python -m swarm.api.clients --file /opt/swarm-orchestrator/secrets/api-clients.yaml add --id payload --scope app
# list shows ids and scopes only, never a token
python -m swarm.api.clients --file /opt/swarm-orchestrator/secrets/api-clients.yaml list
```

Restart the node (it reads the file at start; never with the flight controller armed), put the token in
`/etc/swarm-payload/token` (root:swarm-payload, mode 640: the installer sets owner and mode and never
writes the content; a token readable by others is refused), and run the installer again. To rotate: replace
the file; the app re-reads it on the next 401. This is not the node's own app hosting
(`deployment/install.sh app-add`, client id `app-<id>`, a unit the node renders that reaches the node's
API and nothing else): that sandbox has no way to reach an Ethernet camera, so swarm-payload keeps its own
unit, and the node's `/healthz` does not list it under `app_processes`.

**What the node and the mission must say** (swarm-orchestrator):

- The node's configuration declares the camera, top-level `cameras`: `id: front`, and under `mount`
  `pitch_deg: -35`, `yaw_deg: 0`, `roll_deg: 0` (the same mount as `camera.mount`, within `tolerance_deg`) and,
  for the gimbal in follow, `stabilised: pitch_roll`; under `intrinsics` `width_px: 1280`, `height_px: 720` and the
  lens (`hfov_deg`/`vfov_deg`, or a calibration). The full list of what must agree and how to check it:
  [docs/camera-guide.md](docs/camera-guide.md) section 5.6. Drone 1's A8 was calibrated
  on 2026-12-16 (35 views, rms 0.49 px, 83.9 x 53.6 degrees; with swarm-vio's calibration page) and the result is in
  that drone's node configuration; every other A8 needs its own (the guide's section 5.5). Without the declaration bearing reports answer 409
  and the status shows `camera-not-declared`; with another mount, `camera-mount-mismatch`.
- The signed mission's `apps` section grants the client and names the subjects. When a mission has an
  `apps` section, a client it does not list publishes nothing (403 `publish-not-granted`); a subject it
  does not list is refused (422 `unknown-subject`):

  ```json
  "apps": {
    "clients": {"payload": {"publish_kinds": ["bearing_sighting.v1"], "read_kinds": ["landing_pad.v1"]}},
    "subjects": [{"kind": "landing_pad.v1", "id": "red"}, {"kind": "landing_pad.v1", "id": "blue"},
                 {"kind": "landing_pad.v1", "id": "yellow"}]
  }
  ```

  `publish_kinds` is what this app needs. It reads the mission's subjects from the picture and never calls
  the facts route, so `read_kinds` is not needed by it today; the fragment carries it because the swarm's
  own scenario mission grants it (`swarm/simulation/scenario_a.py`, to the simulation's client `sim-app`).
- For the swarm to act on the sightings the mission also carries the scenario's `policies` (one per role:
  `fusion`, `allocation`, `sequencing`, `behaviour`, each `{name, version, params}`), as that file builds
  them: `landing_pads.ray_triangulation` (`params.labels`: the subject ids), `landing_pads.capacity`,
  `landing_pads.clear_evidence`, `landing_pads.standoff`, all version 1. Their parameters are the mission
  planner's, not this app's.

### 3. Check

`sudo deploy/install.sh status` ([docs/camera-guide.md](docs/camera-guide.md) sections 5.15 and 6). Read-only. One line per check, `ok`, `FAIL`, `warn` or `off`; exit status 0 when none failed:

| Check | Passes when |
|---|---|
| `hailort`, `hold` | `python3-hailort` is 4.23.0-1, and held |
| `unit` | the unit, and the accelerator helper's two units, are installed; says whether they are enabled (and the service active) |
| `config`, `token` | the configuration loads; the token file is there and private (its content is not read) |
| `camera` | the camera answers an RTSP `DESCRIBE` for the configured path (no stream is started) |
| `gimbal` | the SDK answers and the mode is the configured one; prints the attitude as read |
| `hailo`, `model` | `/dev/hailo0` is there; the `.hef` has the pinned sha256 |
| `accel` | the accelerator helper's units are installed and its last run found the device opening (`warn` before it ran, or while it recovers; `FAIL` when it gave up: reboot on the ground) |
| `node` | the node's loopback API answers HTTP (its token check is the service's own) |
| `video` | `off`, or on with its target and `ffmpeg` installed |
| `sandbox` | the unit's network drop-in allows exactly the addresses the configuration names |
| `service` | the running service's status file says ready (or its reasons), and is fresh |

Before the first start `gimbal` fails if the camera is in another mode (the service sets it at start) and
`service` warns that nothing is running.

### 4. Run

`sudo deploy/install.sh --start` enables the service at boot and (re)starts it, with the AI accelerator's check at
boot and its recovery on the app's request ([AI accelerator recovery](#ai-accelerator-recovery)); it is refused while the check
fails ([docs/camera-guide.md](docs/camera-guide.md) section 5.15). The log is `journalctl -u swarm-payload -f`
(JSON lines); the status is `/run/swarm-payload/status.json`.

### Gimbal ownership

With a `gimbal:` section the service owns the gimbal's mode and pitch (`gimbal.py`); without one it never
talks to the gimbal. (With `gimbal.attitude_stream.enabled`, off by default, a second module reads the gimbal's
attitude stream on a socket of its own and commands nothing:
[Gimbal attitude stream](#gimbal-attitude-stream-gimbalattitude_stream-off-by-default).)

- **At start** it selects the mode (the camera gives no reply to that command), reads the mode back, waits
  until the gimbal has stopped moving (a mode change recentres it, and an angle sent meanwhile is
  overridden), then sends the pitch at yaw 0. It is the procedure `siyi_cli set-mode --pitch` uses, one
  piece of code (`siyi_pointing.py`). Already in the mode: no mode command is sent, the angle is.
- **Until the gimbal is confirmed the service is not ready and publishes nothing**: readiness carries
  `starting:gimbal` (never confirmed yet) and `gimbal` (the last failure, in words), and every sighting whose
  frame was captured while the gimbal was not confirmed is dropped and counted
  (`dropped:gimbal-unconfirmed`). A camera at another angle than the mount says gives wrong bearings with no
  error anywhere, so no bearing is better. Detection and video carry on.
- **Not confirmed** means: the camera does not answer (bounded: `timeout_s` x (`retries` + 1) per request),
  the mode does not read back within `settle_s`, the gimbal is still moving after `settle_s`, or, in lock and
  follow, the pitch does not read back within `tolerance_deg`. The attempt is repeated after 1, 2, 4 ... 30 s
  for as long as the service runs; the camera coming up later needs no restart.
- **The yaw's read-back** (`gimbal.confirm_yaw`, 2026-12-21): in `lock` (`judge`, the only choice there) the yaw must
  read back within `tolerance_deg` of 0 too. In `follow` the default is `ignore`: the pitch alone confirms, the yaw is
  read, kept in the status (`yaw_read_deg`, `yaw_judged: false`) and logged (`gimbal-confirmed`), not judged. Why: in
  follow the yaw trails the drone's turn, and on flight r000275 (drone 1, 2026-12-21) a 1.1 degree pitch step asked
  during a turn of about 28 deg/s waited about 5 s for the yaw, the target stream silent under the lock all that time.
  Without the yaw's wait the pitch's reading is taken no sooner than 0.2 s (`POLL_S`) after the command and not
  while the pitch turns faster than 10 deg/s (`PITCH_MOVING_DPS`): that reading is what every frame states until the
  next re-check, and one taken as the command lands would still show the old pitch (a step under the tolerance
  would pass at once). `confirm_yaw: judge` in follow brings the old behaviour back. Not measured: the A8's pitch
  response time (a gimbal that starts moving more than 0.2 s after the command would be confirmed on its old
  reading, within `tolerance_deg`). `retarget_confirm_s` in the status is how long the last new pitch's hold lasted.
- **In fpv the angle cannot be confirmed by reading it back**: the command is against the airframe, the
  camera's reading against the horizon (the drone on its gear read -44.5 for -40). The status then says
  `pitch_judged: false` and carries `pitch_read_deg` as it came. What is confirmed in fpv is the mode, that
  the angle command was answered, and that the gimbal stopped.
- **The angle is checked against the drone's own tilt** (`gimbal.angle_check`, fpv only): the keeper reads the
  camera's pitch, asks the node for the airframe's roll and pitch at that instant, and compares the reading with
  what a camera fixed at `pitch_deg` must read (-40 with the nose 4.5 degrees down: -44.5). Three readings in a
  row, one second apart, more than `angle_tolerance_deg` (5) off mean the camera moved without a mode change:
  a push by hand (drone 1, 2026-12-16, twice: it stays near level; with the re-pointing below it was back at its
  angle 3 s after the check found it), the flight controller's mount driver (`MNT1_TYPE` not 0), the pilot's RC or SIYI's app.
  The camera is then pointed again, without sightings until that is done (counter `gimbal-angle-repointed`).
  `warn` (as shipped) does so at most 3 times in a row and then only reports: status `gimbal.angle: off` with
  `angle_read_deg` and `angle_expected_deg`, the log line `gimbal-angle-off` and its counter. `enforce` gives no
  sightings until the angle is right. Without an attitude from the node, banked more than 10 degrees, or turning fast: `angle: unjudged`,
  which stops nothing. **Pitch only**: a camera turned sideways is not caught.
- **Afterwards** (chosen: a periodic re-check, read-only): every `recheck_s` (30 s, but every 5 s for the first 12 after each
  pointing; 0 turns it off) the mode
  and the angle are read back. Another mode, or no answer, closes the gate at once and the gimbal is pointed again. The
  angle is not re-sent on a timer (whether a repeated identical angle command disturbs the gimbal is not
  measured). And whenever the camera's stream had to be reopened, the gimbal is pointed again before the
  service vouches for it: a camera that lost power may have lost its mode and angle (not known either way).
- **The node must declare the camera the way the gimbal holds it** (its `cameras[].mount.stabilised`, read from
  `GET /api/v2/self/cameras`; absent means fixed to the airframe). `fpv` needs `none` (or no field), `follow` needs
  `pitch_roll`: the gimbal holds pitch and roll against the horizon and follows the airframe's heading, and the node
  then turns a bearing with the heading alone. On a mismatch nothing is published and no guidance measurement is
  sent: readiness `camera-stabilisation-mismatch`. In the wrong frame the pad's ground point moves about 2 m per
  degree of the drone's pitch from 25 m up (flight of 2026-12-17: follow declared as fixed, the standoff froze 33
  times and never descended). In `follow` `gimbal.pitch_deg` must equal `camera.mount.pitch_deg` within 5 degrees,
  as in `fpv`. `lock` also holds the heading against the earth, which no node can declare: no bearing in `lock`.
  Video and detection carry on in every mode. The log line `gimbal-mode-not-airframe-fixed` says which declaration
  the mode needs. Not measured: the gimbal's lag behind the airframe's heading in a turn (follow).
- **What the app does not correct.** The angles sent are the picture's own (pixel to angle, the lens calibration);
  the gimbal's angle is never added to them. Two errors of the gimbal are the node's to carry, declared on its
  camera once measured (swarm-orchestrator `docs/design/camera-stabilised-standoff.md` section 7): the camera's
  true pitch against the commanded one (`mount.pitch_offset_deg`: on drone 1 the bench measurement gives `-1.0`, the camera about 1 degree
  lower than asked, swarm-orchestrator `docs/operations/field-onboarding/README.md`; the in-flight readings of
  2026-12-16 and 2026-12-17 suggested up to 5 degrees but are not the measured value) and the yaw lag in follow (`mount.yaw_lag_s`). The gimbal's
  own pitch reading is not sent with a sighting: it agreed with the commanded angle within a degree on both days
  while the picture said 5, so it would not have shown the error. A target far away near the horizon is the
  node's to refuse too (its range gate under a standoff lock): the app reports what it sees.
- At shutdown the gimbal is left as it is. `deploy/gimbal.sh` and `siyi_cli` still work beside the service;
  a mode set by hand is put back at the next re-check.

### The pitch follows the flight height (`gimbal.tilt`, on by default)

Requested in the field on 2026-12-18: every change of search height meant editing two files over SSH and two
restarts. For a gimbal kept in follow the pitch is therefore no longer one number. It is **on without anything
written** (the operator's decision of 2026-12-18); `gimbal.tilt.dynamic: false` here, or better the node's
`cameras[].mount.tilt.dynamic: false` (this service follows what the node declares), keeps `pitch_deg` as the one
pitch:

- **The node decides, this service moves and vouches.** The node works the tilt out from the drone's height
  above home and serves it with its camera declaration (`GET /api/v2/self/cameras`, `mount.tilt.wanted_pitch_deg`;
  swarm-orchestrator `docs/design/camera-dynamic-tilt.md`). `tilt.py` reads it every `poll_s` and hands it to the
  keeper, which points the gimbal with the same measured procedure as at start.
- **While the gimbal moves nothing is published.** From the moment a new pitch is taken until its read-back is
  within `tolerance_deg`, every sighting and measurement is dropped and counted (`dropped:gimbal-unconfirmed`,
  `dropped:gimbal-pitch-unknown`). The move itself does not degrade readiness; a move that fails does (`gimbal`).
- **Every sighting states the pitch the gimbal read back** (`camera_pitch_deg`, in `bearing_sighting.v1` and in the
  target stream's `measurement`): the node turns the bearing with that, never with what it asked for. The reading
  is taken when the move is confirmed and again at every re-check (`recheck_s`, 5 s for the first minute); a
  reading that left the tolerance has the gimbal pointed again. It is not read for every frame: the A8's attitude
  rate and delay are not measured.
- **Held, and said**: the node not answering, a value that is not a number, or one outside
  `min_pitch_deg..max_pitch_deg` keeps the last confirmed pitch (at start `gimbal.pitch_deg`), and what is
  published still states the pitch read back. The status file's `tilt` says which (`held`) and how old what is
  followed is (`age_s`); `doctor`'s service line shows it. Out of range is also a readiness reason
  (`tilt:out-of-range`).
- **The node's switch is the switch.** A node that declares no `mount.tilt` (an older node, or one with
  `cameras[].mount.tilt.dynamic: false`) is followed too: the gimbal is taken back to `gimbal.pitch_deg`, no
  pitch is stated, and the service behaves as it did before (`tilt.held: node-static`, not a fault). Going from
  one to the other is a move like any other: nothing captured before it is published after it.
- **Where it cannot work it is not on**: without a `gimbal` section, in `fpv` or `lock`, or with a `pitch_deg`
  outside the bounds, nothing changes and no file needs editing. A follow gimbal left fixed for that last reason
  says so (start log `tilt-not-dynamic`, status `tilt.why`). `dynamic: true` written where it cannot work stops
  the service at start.
- **What still must agree.** `gimbal.pitch_deg` stays the pitch to start at and must still be the mount's and the
  node's declared `pitch_deg`. A node that declares `mount.tilt` while `dynamic: false` is written here, or whose
  range lies outside this drone's bounds: readiness carries `camera-tilt-mismatch` and no bearing is published.
- **The bounds are this drone's**: `min_pitch_deg` -55 by default because drone 1's own landing leg is in the
  picture at -60.

Tested against the tests' scripted camera. On a real gimbal: drone 1 flew with the tilt following the height on
2026-12-18 (the node's `apps.camera_tilt` events of flights 2 and 3; swarm-orchestrator
`tests/data/flights/2026-12-18-drone1/README.md`). The bench list in the node's design note, section 9 (the true
pitch at each tilt), has no recorded result. The per-drone check: [docs/camera-guide.md](docs/camera-guide.md)
section 5.9.

### Gimbal attitude stream (`gimbal.attitude_stream`, off by default)

**Simulated only.** Built 2026-12-20 against the tests' scripted camera; the A8 mini's attitude stream (SDK 0x25)
had never run on the real unit. Off (the default) the service never sends 0x25 and behaves as before.

What it is for: the gimbal's own yaw, pitch and roll **at each picture's capture time**. Without it the service
knows the gimbal's attitude only from the keeper's read-backs (at each pointing, then every 5 s at first and every
`recheck_s`), and in a turn the camera in follow mode trails the nose by several degrees that nobody measures: the
node models it for sightings (`mount.follow_yaw`) and ignores it for a lock.

```yaml
gimbal:
  attitude_stream:
    enabled: true          # default false: 0x25 is never sent
    record_only: true      # default true: recorded and shown, used by nothing, nothing sent to the node
    rate_hz: 50            # 2, 4, 5, 10, 20, 50 or 100 (the SDK document's set; not verified on the unit)
    latency_ms: 0          # NOT MEASURED. How long after the instant it describes a sample arrives here
    # yaw_frame: base      # base (against the nose) | earth (the gimbal's own inertial zero).  No default:
    # yaw_positive: right  # right (clockwise from above) | left.  both REQUIRED with record_only: false,
    #                        and decided by the bench test below, never by guess
```

| Setting | Default | Meaning |
|---|---|---|
| `enabled` | `false` | the stream's worker (`gimbal_stream.py`): its own thread and UDP socket |
| `record_only` | `true` | `true`: every picture's angles go to the detection log and the status, nothing else changes. `false`: they are also stated to the node (below); needs `mode: follow`, `yaw_frame` and `yaw_positive` |
| `rate_hz` | 50 | asked of the camera; what it sends is in the status (`rate_hz`) |
| `latency_ms` | 0, **not measured** | subtracted from each sample's receipt time. 0 takes a sample to describe the instant it arrived |
| `yaw_frame`, `yaw_positive` | none | what the SDK's yaw is measured against and which way it grows. Unknown for this unit until the bench test |
| `stale_after_s` | 1.0 | no sample for this long: stale, asked again |
| `history_s` | 4.0 | how much is kept (a picture is looked up 0.15-0.4 s after its capture) |
| `max_gap_ms` | 250 | samples further apart are not interpolated between |
| `max_extrapolation_ms` | 60 | a capture later than the newest sample by at most this is extrapolated; further, no value |
| `record_raw` | `true` | every sample also goes to the detection log, one line a second |

**How a picture gets its angles.** Each pushed sample is stamped when its datagram is read (the Pi's monotonic
clock) less `latency_ms`, and kept in a bounded history. A picture's capture time is the service's usual one (the
video stream's clock; when that falls back, receipt less the 132 ms, sigma 25 ms, measured with the white flashing
screen test). The lookup interpolates yaw, pitch and roll between the two samples around the capture time, the
shorter way round across ±180°; just past the newest sample it extrapolates along the last two (at most
`max_extrapolation_ms`); across a gap, or further out, it gives nothing. It states `age_ms` (the distance to the
nearest sample used) and `interpolated` or `extrapolated`. A lookup is a lock and a bisection: it never waits on
the camera, and the socket is touched only by the stream's own thread.

**Units and signs.** The SDK's int16 tenths of a degree. Pitch is negative down (measured on drone 1, 2026-12-15).
The recorded values are always the SDK's own. Only what is sent to the node is converted, by `yaw_frame` and
`yaw_positive`: to the node yaw is always positive to the right (clockwise from above), -180 to 180.

**Supervised.** No sample for `stale_after_s`: the stream is `stale`, lookups find nothing, and everything falls
back to what it did before the stream existed (the keeper's read-backs are untouched; the node gets no heading and
uses its model or gate). The request is sent again after 1, 2, 4 ... 30 s for as long as the service runs, and at
once when the camera's video stream had to be reopened (a power-cycled camera forgets the request). With
`record_only: false` a stream that has not started or has gone stale is a readiness reason
(`starting:gimbal-stream`, `gimbal-stream`): the service says it is degraded, and keeps publishing without the
heading. With `record_only: true` readiness is left alone (nothing depends on a recording); the status and the
counters say it. At shutdown the camera is asked to stop the stream. Status: `gimbal_stream` (`state`
starting | streaming | stale, `rate_hz`, `samples`, `gaps`, `requests`, `acks`, `lookups`, `error`).

**What is recorded** (the detection log, whether or not the angles are used): each picture's line (`t: f`) and
each report's audit line (`t: r`) gain `g`: `[yaw, pitch, roll, age_ms, "i"|"e"]` at that capture time (absent
when the stream had none); and with `record_raw` one line a second (`t: gs`) with every sample as the camera sent
it: `mono_ns` of the first, then per sample `[0.1 ms since it, yaw, pitch, roll, yaw rate]` in the SDK's integer
tenths. Volume, measured in the tests at 50 Hz and 25 pictures a second: 1.1 kB/s of raw samples and 0.75 kB/s of
per-picture fields, **1.85 kB/s, 6.6 MB an hour**, inside the log's 20 MB files and 1 GB total. The log's own thread
and bounded queue: a full queue drops lines and counts them, and never holds the stream or the detector.

**What the node gets** (`record_only: false`, and only while the node declares the camera's
`mount.yaw_source: measured` in `GET /api/v2/self/cameras`): `camera_attitude` in each guidance `measurement` and
each `bearing_sighting.v1` body: `{yaw_deg, yaw_frame: airframe|earth, pitch_deg, age_ms, quality}`
(swarm-orchestrator `docs/api/guidance-stream.md` §4.3). A node that does not declare it is sent nothing new, so
an older node is never given a field it would refuse. The stream's version is unchanged (the owner decides it).
The same bytes are checked in both repositories (`tests/data/camera_attitude_contract.json`).

**The bench test** (`python -m swarm_payload.gimbal_bench`, on the Pi, the service stopped, the node running,
the gimbal in follow, the drone level where it can be turned by hand):

```
/opt/swarm-payload/venv/bin/python -m swarm_payload.gimbal_bench --config /etc/swarm-payload/config.yaml \
    --out ~/gimbal-bench.json --keep-samples
```

It asks for the stream on its own socket, reads the flight controller's attitude from the node's pose stream,
tells you when to keep still and when to turn (15 s still, then right about 90° in 5 s, 6 s still, left, 6 s
still, for two minutes), asks the camera to stop, and prints one JSON result. It sets no mode and no angle.

| It reports | How | PASS needs (each a named criterion, `--criteria KEY=VALUE`) |
|---|---|---|
| `stream`: rate, intervals, gaps | the samples' receipt times | at least 0.8 of the rate asked (`min_rate_fraction`: at 40 Hz samples are 25 ms apart, a quarter of the 100 ms the node believes a heading for); the 99th percentile interval at most 60 ms (`max_p99_interval_ms`: three periods at 50 Hz); at most 2 gaps over 250 ms (`max_long_gaps`, `long_gap_ms`: the service's own `max_gap_ms`) |
| `still_sigma_deg` | the reported yaw before the first turn | at most 0.3° (`max_still_sigma_deg`; the SDK's step is 0.1°) |
| `frame.yaw_frame` | the slope of the reported yaw against the FC's heading over the whole run: near 0 = `base` (the yaw comes back to about 0 after each turn), near ±1 = `earth` | under 0.3 or over 0.7 in size (`base_max_slope`, `earth_min_slope`); at least 2 turns each way over 10°/s (`min_turns`, `min_turn_dps`) |
| `sign.yaw_positive` | `base`: at the start of a turn the camera stays put, so the reported angle changes by minus the airframe's rotation (right) or plus it (left); `earth`: the slope's sign | every start of a turn agreeing, the reported change 0.6-1.3 of the heading's (`min_onset_ratio`, `max_onset_ratio`) |
| `follow`: largest offset, offset per yaw rate, where it settles | the camera's offset from the nose through the run | settled within 3° of the nose 4 s after a turn (`max_settled_offset_deg`) |
| `latency.estimated_ms` (`base` only) | the time shift that best lays the reported angle on minus the heading change over the first 5° of each turn (`onset_deg`: under the follow mode's dead zone, about 8°, where the camera has not started to follow) | fit within 0.5° (`max_onset_residual_deg`), the reported change at least 0.9 of the heading's (`min_latency_share`), between -20 and 150 ms, and within 20 ms of the configured `latency_ms` (`max_unset_latency_ms`: 20 ms at 60°/s is 1.2°, twice the 0.6° the node takes for a ray's own error) |

`verdict`: `PASS` (exit 0; `settings` has `yaw_frame`, `yaw_positive`, `latency_ms` to write), `FAIL` (1; `failed`
names the checks), `INCOMPLETE` (2: no flight-controller attitude, only the stream was judged), exit 3 when the
camera sent nothing. A `FAIL` on `latency_usable` alone still gives the settings: write the delay and run it again.

*The delay estimate is coarse.* Against simulated gimbals it read -3 to +5 ms off with the follow model fitted on
drone 1, +20 ms with a re-centring twice as fast, and refused to name one for a gimbal without a dead zone. It
tells whether `latency_ms: 0` is tenable for a first flight, no more. **To measure `latency_ms` properly later:**
the same run with the gimbal in **lock** mode (`siyi_cli set-mode lock --pitch -35`, then
`gimbal_bench --frame base`, the frame known from the follow run): the camera then never follows, every start of a
turn is clean, and the shift is the delay alone (in simulation within 6 ms; the verdict of that run is not
meaningful, only `latency`). Only possible when the frame is `base`: an earth-frame yaw does not move when the
camera holds still. In that case, and as the independent check in either, compare the recorded yaw with the
camera's heading measured from the picture in a turn (the node's fit of 2026-12-18 did that), which carries the
video's own 25 ms sigma.

**What is assumed about the real A8 mini until the bench shows it:**

1. The firmware (camera 0.3.7, gimbal 0.4.10 on drone 1) honours 0x25 at all, with the payload `(data type 1,
   frequency code)` and the codes of the SDK document.
2. It pushes 0x0D frames at about the rate asked, to the address the request came from, and the keeper's own
   requests on its own socket still work beside it (a frame pushed to the keeper's socket is passed over there).
3. Whether the stream survives a video-stream reopen or a camera restart is not known: the service asks again in
   both cases.
4. What the yaw is measured against, and which way it grows.
5. The reporting delay, and the jitter of a receipt stamp taken by a Python thread (a few ms assumed).
6. That code 0 stops the stream.

**Tested** (`tests/test_gimbal_stream.py`, `tests/test_gimbal_bench.py`): the request's and the pushed frame's bytes
through the real codec; interpolation, the wrap, gaps, extrapolation bounds, latency, the bounded history; the
contract's vectors (the node's test reads the same file); the worker against a scripted clock (stale, backoff,
recovery, reopen, socket fault, garbage, shutdown); the whole service against a scripted camera on real UDP; the log's
volume and a full queue; the bench's judgement against simulated gimbals of both frames and signs. **Not run on
the A8, the Pi or a drone.**

### Drone 1 (the demo drone) and the others

Only drone 1 carries the SIYI HM30 air unit, so only drone 1 sends video. Everything else is the same.

| | Drones 2-6 | Drone 1 |
|---|---|---|
| Host packages | `sudo deploy/host-setup.sh --apply` | `sudo deploy/host-setup.sh --apply --video` (adds `ffmpeg`) |
| Install | `sudo deploy/install.sh --camera siyi-a8` | `sudo deploy/install.sh --camera siyi-a8 --video 192.168.144.30:5600` |
| `video_out` | off: no encoder process, no per-frame cost | on: `sink: udp` to the ground laptop |
| The unit may reach | loopback, `192.168.144.25` | loopback, `192.168.144.25`, `192.168.144.30` |
| Start | `sudo deploy/install.sh --start` | `sudo deploy/install.sh --start` |

`--video IP[:PORT]` (port 5600 unless given) sets `video_out.enabled`, `sink: udp` and `udp_target` in the
installed configuration and nothing else, adds the ground station's address to the unit's drop-in (and
`TasksMax=128` for the encoder's threads), and wants `ffmpeg` installed. `--no-video` turns it off again and
takes the address out. On the ground laptop: `python3 tools/demo_video.py` (below).

In the service video is made exactly as in the preview (`videofeed.py`): each detected frame with the boxes
the service reports, a header line, `NO DETECTOR` when the detector is down, the last picture repeated as
`STALE` when frames stop. It cannot slow or stop detection (a one-slot hand-off; every fault is counted as
`overlay-errors` or in the status under `video_out`) and it is never a readiness reason.

### Verified and not verified (2026-12-15)

**Verified on a laptop** (the tests; no hardware): the gimbal keeper and the gate against a scripted A8 over
a real UDP socket and the real frame codec; video out in the service with a fake sink; the configuration
checks; `install.sh`, `host-setup.sh` and `net-allow.sh` run under bash with stubbed system commands and a
scratch root; the doctor's checks against loopback servers. `systemd-analyze verify` on the unit (systemd
249 on the laptop) reports only the missing interpreter.

**Verified on drone 1 earlier the same day, outside the service**: the camera read through the same source
by the preview (10 minutes, 25 fps, detector 12.5 ms) with video to the laptop; the pointing procedure
through `siyi_cli set-mode fpv --pitch -40`; the delay (240 ms, sigma 25, with the
four-thread decoder; the shipped 132 ms was measured later, with GStreamer, [Camera delay](#camera-delay-the-white-flashing-screen-test)).

**Not verified on a drone** (each with the command that would show it):

| What | How to see it on the drone |
|---|---|
| The installer and `host-setup.sh` on a real Pi (trixie, real `apt`, `useradd`, `systemctl`) | `deploy/host-setup.sh`; `sudo deploy/install.sh --camera siyi-a8`; `sudo deploy/install.sh status` |
| The service reading the camera **inside the unit's sandbox** with the drop-in | `sudo deploy/install.sh --start`, then `sudo cat /run/swarm-payload/status.json`: `frames` counting, no `camera` reason |
| That the sandbox still denies other hosts | `systemctl show -p IPAddressAllow -p IPAddressDeny swarm-payload` |
| The keeper on the real gimbal, from the unit | status `gimbal.state: confirmed`; `deploy/gimbal.sh status` shows fpv; put it in follow by hand and watch the log for `gimbal-unconfirmed`, then `gimbal-confirmed` within 30 s |
| The angle check (`gimbal.angle_check`): its tolerance on the real camera and in flight | status `gimbal.angle: ok` with the drone level and tilted by hand, and `off` after `siyi_cli set-pitch` to another angle; no `gimbal-angle-off` in a flight's log. Seen on drone 1 (2026-12-16): the difference stays within 2 degrees while the drone is tilted by hand, but the camera reads a constant 4-5 degrees lower than expected, cause open. After that is settled `angle_check: enforce` |
| Whether the camera keeps its mode and angle over its own power cycle, and that a power cycle is seen (the stream reopens) | power-cycle the camera with the service running; `journalctl -u swarm-payload` |
| Video out from the service (the `ffmpeg` child inside the unit: `ProtectSystem`, the syscall filter, `nice`) | drone 1: `python3 tools/demo_video.py` on the laptop; status `video_out.written` counting, `restarts` 0 |
| The unit's limits with everything on: `TasksMax` (64; 128 with video), `MemoryMax=768M`, `CPUQuota=180%` | `systemctl show -p TasksCurrent -p MemoryCurrent swarm-payload`; `systemd-cgtop` |
| Sightings accepted by the real node (token, camera declaration, mission grant) | status counters `accepted`, no `not-permitted:*` or `camera-*` reason |
| The doctor's RTSP `DESCRIBE` against the A8 (LIVE555), and that it does not disturb a running stream | `sudo deploy/install.sh status` while the service runs |
| `python3-hailort=4.23.0-1` installable from the Pi's archive by `host-setup.sh --apply` | on a Pi without it |
| The AI accelerator's recovery helper and its units on a Pi (2026-12-21; only the hand-made sequence is proven) | [AI accelerator recovery](#ai-accelerator-recovery): the bench unbind, `journalctl -u swarm-payload-accelerator` |
| The shipped `latency_ms: 132` (measured with the light on a monitor, whose own 10..40 ms is estimated) | `python -m swarm_payload.latency --screen` (section "Camera delay") |
| Bearings with the mount as it was on 2026-12-15 (fpv, nominal -40; since 2026-12-18 follow at -35 with drone 1's measured `pitch_offset_deg`), the lens on drones other than 1 (not calibrated) | [docs/camera-guide.md](docs/camera-guide.md) sections 5.5 and 5.8, then a shadow flight |

### Recording the camera (raw, no boxes)

`sudo deploy/install-recorder.sh` installs `swarm-camera-recorder.service`: it saves the front camera's own stream on
the Pi as it comes (copied, not re-encoded, no boxes), around every flight. It starts at every power-up and is separate
from the AI app: either runs without the other, and neither the node nor the flight depends on it.

- **When (since 2026-12-18; before, the whole time the Pi was on):** from the arm until `POST_S` (30 s) after the
  disarm, read from the node's health page (`armed`, only while `flight_link` is ONLINE) every 5 s. A disarm and a new
  arm within those 30 s stay one recording.
- **How:** one ffmpeg, opened at start and never again for an arm, writes the stream all the time into a ring in memory
  (`/run/swarm-camera-recorder`, a tmpfs, never the SD card), in 5 s pieces with their picture lists. While the drone
  waits, the ring keeps the last `PRE_S` (30 s) and at most `RING_MB` (64). From the arm, each finished piece is copied
  to the recording on the card, at most two per tick (twice the stream's rate; the unit runs at the idle I/O class),
  then deleted from the ring. So the 30 s before the arm are simply the ring's last pieces and the pictures run on
  without a gap across the arm. The price: a power cut loses what is still in memory (the piece being written, up to
  5 s, plus up to a tick). A ring that cannot keep up (`RING_MB` reached while armed, e.g. a stalled card) drops its
  oldest piece and says so. A `RING` that is not in memory: no ring; ffmpeg writes straight to the card while armed
  (one file a minute, the stream opened at the arm) and nothing before the arm is kept.
- **Armed not known** (the node not answering, not hearing the flight controller, or still starting at power-up): it
  records, for at most `UNKNOWN_S` (1800 s, longer than one battery) from the moment it stopped knowing, then says so in
  its log and stops; an arm read later starts a recording again. So a flight in which the node is down, or a Pi that
  restarts in the air, is kept whole; a bench with the flight controller off records 30 minutes per power-up.
- **Files:** `/var/lib/swarm-camera/<UTC start>-<n>/` per recording: `video-<k>-*.mkv` (one per 5 s piece; `<k>`
  counts the stream's openings within the recording), `pictures-<k>.txt` (one per opening, the same format as before:
  each picture's arrival on the Pi, third column / 90000 = unix seconds; capture is earlier by `camera.latency_ms`),
  `clock.log`. `/var/lib/swarm-camera/recorder-clock.log`: every 5 s, also while waiting, the same columns plus the
  state (`waiting`, `recording`, `full`): when no recording exists, it says why (1 MB, then `.1`).
- **Settings** (environment of the unit, e.g. a drop-in): `URL`, `OUT`, `NODE`, `MIN_FREE_MB`, `CLEAN_FREE_MB`, `KEEP`,
  `SEGMENT_S`, `TICK_S`, `PRE_S` (30), `POST_S` (30), `UNKNOWN_S` (1800), `RING` (`/run/swarm-camera-recorder`), `RING_MB` (64).
  Without any of them it behaves as written here.
- **Space:** about 12 MB a minute while recording. Under 3000 MB free it deletes, oldest first and only until
  there is room: bench recordings (the newest three stay), then flights that have a checked copy on a laptop. **A flight
  without a checked copy is never deleted.** Bench means the node read "disarmed"
  throughout, with no gap over 20 s; anything not sure (the node or the flight controller not heard, the drone's FC
  without power) counts as a flight. Under 2000 MB it stops (the stream too; what the ring holds stays there until
  there is room) and says so in its log.
- **Check before a flight:** `sudo deploy/install-recorder.sh status` must say `WAITING` (armed 0) on the ground, and
  `RECORDING` once armed.
- **Copy to the laptop:** `deploy/pull-recordings.sh pi@drone-1.local` copies, compares every file and then marks the
  recording as copied on the drone (into `~/flight-videos/drone-1.local/`). It copies the detection log too, into
  `detections/` beside the recordings.
- **Measured on drone 1 (2026-12-16, on the bench):** 25 pictures a second, 1.4 % of one core; the AI app beside it kept
  its 25 pictures a second and 144-149 ms (142 ms without); copied to a laptop and compared.
  That was the first version, a shell script; the Python one (`deploy/record_camera.py`, the same ffmpeg command) has
  passed its tests only. **Not tried:** in flight, a power cut, a full disk on the real Pi (the last is tested with a fake one), the A8's own memory card.
  The arm-only recording through the ring (2026-12-18): tests with a fake ffmpeg, and on a laptop with the real
  ffmpeg 4.4 from a file instead of the camera (every picture of the 10 s before, the flight and the margin in one
  `pictures-000.txt`, as many as the videos' packets); not yet on a drone.

### The detection log (what the AI saw in every picture)

The service writes one JSON line per detected picture to `/var/lib/swarm-payload/detections/<UTC start>-<n>.jsonl`
(`src/swarm_payload/detectionlog.py`): the capture, receipt and finish times on the Pi's monotonic clock (the clock of
the node's run record), and every box with its label and score, also those below the report floor and pictures with
nothing in them, and `blind` on a corrupt or blank picture ("Camera blind"). Every report sent to the node adds an
audit line (`t: r`): the subject, capture time, box and centre in pixels, the angles sent (`angle_x_rad` right,
`angle_y_rad` down, from the optical axis), the camera pitch stated with it (null: the node's declared tilt
applies) and the gimbal's last read-back attitude with the configured pitch. **The read-back is not from the
report's moment:** it is the one of the last pointing or re-check (every `recheck_s`, 5 s apart at first), so the
line carries `read_mono_ns` (when it was read, the Pi's monotonic clock) and `read_age_ms` (how old it is when the
line is written); a reader judges the angle's age from them. Every ray the node was given can then be drawn
again and checked after a flight. Every 10 s it adds the service's status with wall and monotonic time
together. With the gimbal's attitude stream running (off by default) the picture and report lines also carry the
gimbal's attitude **at that capture time** (`g`), and the raw samples are logged once a second (`t: gs`):
[Gimbal attitude stream](#gimbal-attitude-stream-gimbalattitude_stream-off-by-default). With the raw recording
this is enough to draw the boxes again after a flight; line the two up by time (`pictures-*.txt`), not by picture number.

- On without any setting where systemd gives the service its state directory; the status has `detection_log`
  (`written`, `dropped`, `error`).
- Files of 20 MB, 1 GB in total, the oldest deleted first (copied or not). Under 1000 MB free it stops until the next
  start. Written to the card every second.
- It cannot slow detection: its own thread and a bounded queue; what the card cannot take is dropped and counted.
- **Tested on a laptop only.** Not yet run on the Pi; its cost there is not measured.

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

## Guidance stream (the standoff's measurements)

The node flies the Scenario A standoff only on a live measurement stream from this app: its loopback WebSocket
`/api/v2/local/target` (subprotocol `swarm-guidance.v1`, task `target_servo`; contract: swarm-orchestrator
`docs/api/guidance-stream.md`, stream 1.1, read at `release/2026-12-14`). Without it a standoff fails at once
with `no-stream`. With `guidance.enabled: true` the service opens the stream at start and keeps it open. The
app measures; the node grants the lock, decides and flies.

```yaml
guidance:
  enabled: false          # off by default
  association_gate: 0.15  # frame widths (0.01..1): the ceiling of any gate (from the prediction or last position)
  gate_probability: 0.999 # chi-square, 2 dof (0.5..0.999999): the filter's own gate
  accel_sigma: 1.0        # frame widths/s^2: the image motion's white acceleration (measured, below)
  measurement_sigma: 0.003 # frame widths: a box centre's 1-sigma (3.8 px at 1280)
  velocity_sigma: 0.2     # frame widths/s: a new track's velocity 1-sigma
  max_missed_frames: 25   # 0..300: looked-at frames without it after which an UNLOCKED track is over
  lost_after_s: 3.0       # a locked track coasts this long; the node's welcome limits.lost_after_ms wins
  relock_gate: 0.15       # frame widths: a relock takes only a detection this near the previous lock
  relock_window_s: 15.0   # how long a LOST lock's track is followed (by every acquire in that time)
  velocity_horizon_s: 0.3 # the image velocity is believed this long; past it the position is held
  drift_sigma: 0.05       # frame widths per second of gate growth past the horizon
```

The address is `node.url`, the token `node.token_file`: the node takes the client that the token belongs to as
the app's identity and refuses a client without the `app` scope (403). The stream's label of a target pad is its
mission subject (the values of `reports.subjects`), which is what the node asks for.

- **What is sent.** Nothing is proposed unasked. The node's `acquire` is answered with a candidate from the next
  frame that shows one of its labels (two of that colour: the more confident one, counted `ambiguous-target`).
  Under the lock every detected frame is one measurement, `visible: false` included, from the same detections
  the reports use and with the same angles. Capture time, basis and sigma are the frame's own.
- **Lock continuity: the same target pad across frames** (`track.py`). Each track is a constant-velocity Kalman
  filter in the image plane (state: position and velocity per axis, in frame widths; white acceleration
  `accel_sigma`; measurement noise `measurement_sigma`). A detection is the track's when its squared Mahalanobis
  distance to the prediction is within the chi-square gate of 2 degrees of freedom at `gate_probability`
  (13.8 at 0.999) **and** within `association_gate` of the predicted or last measured position; of those, the
  nearest in that distance is taken (gated nearest neighbour), never the most confident. Missed frames are
  `visible: false` and the filter coasts. **The velocity is believed for `velocity_horizon_s` (0.3 s) only:** the
  prediction then holds its position (the estimate is of a calm hover, and a turn since is not in it; in the
  first version 10 s at 0.1 frame widths/s predicted 1280 px ahead and a red object 636 px away was taken), the
  covariance is the filter's at that time, and for the time past it the gate grows by the stated `drift_sigma`
  (0.05 frame widths per second, about 5 degrees/s of turn at 90 degrees of field of view), always inside
  `association_gate`. A track that was silent past the horizon restarts its velocity from the next detection.
  **A locked track lives until the node's own lost-after** (`welcome`
  `limits.lost_after_ms`, 3 s; `lost_after_s` until a node says), so a target pad that comes back while the node
  still holds the lock is measured under the same track id (`track-reattached`); an unlocked track is over after
  `max_missed_frames`.
  **A relock follows only a lost lock.** When the node releases a lock as `lost` or `stale-stream` its track
  becomes the prior of **every acquire until it expires or a lock is granted** (the node re-issues an acquire when one lapses): that request's candidate is the detection nearest
  the prior's prediction within `relock_gate` (`relock-followed`); one outside is not proposed
  (`relock-refused:outside-gate`); the prior is dropped after `relock_window_s` without it (`relock-prior-expired`)
  or a lock is granted. After any other end (`task-ended`, the operator, a failsafe) nothing is
  followed: the next request is a new target pad and takes the most confident of the colour (the first version
  refused it for 15 s).

  **Through a turn: the picture measures it** (`egomotion.py`, `guidance.ego_motion`, on). Between the frames the
  link sees, background features (the target's box and the picture's border masked out) are followed with
  Lucas-Kanade, checked by following them back, and a RANSAC homography is fitted, at `ego_scale` 0.25 with `ego_max_features` 100 (the default since the third review): **4.3 to 5.3 ms median per frame on a laptop core, p95 error 2.0 px against a full-size reference** (12 flight recordings, 696 frames). **Measured on the Pi 5** (drone 1 on the bench, other services running, 2026-12-18, the other session's `pi-bench/ego_results.jsonl`, 696 real frames): 0.25 / 100 median 6.25 ms, p95 7.26, p99 7.96, max 41.0 with OpenCV's default 4 threads, 8.18 ms median single-threaded; 0.4 / 200 median 9.84 ms (4 threads), 16.0 single-threaded. `guidance.opencv_threads` (default 1: the app shares the Pi with the VIO and the node) sets OpenCV's thread count at service start; `guidance.ego_budget_ms` (default 25) abandons a measure between its stages when it has used that much (the tracks widen by the no-matrix variance for that frame, counted as `ego-motion-overrun`), so the 41 ms outlier cannot hold the worker for more than its one slow stage. **`setNumThreads(1)` is process-wide** (set when the guidance link starts, with the motion measure or the template on): it also reaches the other OpenCV calls of the live path, which were checked (round 4): the detector's letterbox resize (`hailo.py`), the grey conversion and the overlay drawing. The video encoder is an `ffmpeg` child process and the camera's decoder uses FFmpeg's own threads (`DECODER_THREADS`), neither uses OpenCV's pool. On the laptop (2 cpus, 1 against 4 threads): letterbox resize 1280x720 to 640x360 1.73 against 1.54 ms, grey conversion 0.93 against 0.21 ms, overlay of 8 boxes 0.34 against 0.25 ms: about 1 ms more a frame; on the Pi 5 only the motion measure was timed (+1.9 ms median, above), the others not; the former 0.4 / 200 took 8 to 11 ms (median, 10 to 17 p95) for 1.7 px. It is skipped while no track is held, the airframe regions are masked from its features (`guidance.ego_mask`, fractions of the picture; default the regions of `reports.airframe_mask`; **drone 1's zone is not agreed yet** (open on the orchestrator's `fix/ray-gate-and-decision`) and none is set), and it sits behind `GuidanceLink._measure_ego` so an attitude-based source can replace it with this one as the fallback. The velocity learnt over frames whose motion could not be measured (it holds the camera's turn) is dropped when a matrix returns, so the turn is not counted twice; a scene whose motion is never measured keeps learning it. A template find is sent with `confidence_pct` at most 30 (0.3 times its similarity), below any detection the app sends in practice; the contract has no field to say "find", so backlog C9 stays open. Every track the
  session holds (the followed one, a lost lock's prior) is carried through each frame's homography whether or not
  it was detected: position through the matrix, velocity through its Jacobian, variance plus `h_sigma_px` (1.5 px)
  per transition (`ego-measured`). A transition that could not be measured (blind, featureless, a gap) gives no
  matrix and **no guess**: the variance grows by `noh_sigma_px` (25 px) instead and the position stays
  (`ego-failed`); from that frame until the next real detection the track's place is a held one, not a carried one
  (`Track.carry_measured` false), and the ground-distance gate below has no prior. The velocity moves the position for the first 0.3 s of coasting only. The camera's attitude
  (`Session attitude_at`, with `track.rotation_shift`) is a backup for a frame without a measurement and is **not
  wired on the drone**: the node answers a pose only for a past instant (about 0.5 s later, API v2 section 4.3), the
  frames are sent within 100 ms, and no capture-time stamp of the gimbal's yaw exists in this app, so none can be
  proven. No distance between target pads is assumed anywhere: the gate must hold without one.
  **Identity by appearance** (`appearance.py`, `guidance.appearance`, on): a 48 px grey template of the followed
  target (updated with weight 0.3 from accepted detections only, and only from one that looks at least `reacquire_min_similarity` like it, counted `template-update-refused`; a box of another shape is resized to the template's, never swapped in), compared with normalised correlation (the best match within 15 % of the box's size around it, so a box a few pixels off still matches; a box cut by the picture's border is compared by its visible part at the target's scale: measured on synthetic textures 0.56, 0.26, 0.12 for cuts of 10, 25 and 40 px before, 1.0 after, and 0.26 for another object). **The target pad turned** (the drone yawed; third review): the template is also tried turned by 10, 20, 30, 45 and
  60 degrees either way and at 0.7, 0.85, 1.0, 1.2 and 1.4 times `expected` (the track's box is an average of boxes, a
  turned square's box is up to 1.41 times its side, and the range changes), near the box. **Round 5, what it is and what
  it is not.** The grey correlation of a small box has too little information to tell a target pad from ground: of the
  50 tries the best one matches ground, the more so the smaller the box, and the old flat 0.2 per try was below the
  measured median gain at every size. So the score is the grey correlation **times a colour match**
  (`appearance.colour_match`: the hue of the box's coloured pixels, one circular mean, within 15 units (30 degrees) of the
  lock's, falling to 0 at 30, and at least half of the lock's coloured share: a turned sheet fills at least half its box)
  **and every turned or resized try pays the measured median gain of its box size** (`camera.identity.try_penalties`, since
  round 6 a camera setting: 0.47 under 1,200 native pixels, 0.39 under 2,500, 0.29 above, the round-5 measure on 2,217
  random ground boxes of four recordings; the A8 file now ships 0.45, 0.41, 0.31 from `tools/identity_calibrate.py`). Where each constant comes
  from (all drone 1, 2026-12-18, four recordings; none was moved to make a test pass): hue tolerance 15 = the largest
  measured drift of a real target pad's hue (1.4, 0.5 and 11.5 units at the near, mid and far lock) rounded up to 5; the hue is
  one number per box because the histogram of a 27 x 40 px target pad was too noisy (its intersection with the lock's fell to
  0.70); the try penalty = the median of (best of all tries minus the single direct try) over strangers, per size class
  (0.47, 0.39, 0.29; the three large classes 0.285, 0.289, 0.314); `GOOD_ENOUGH` 0.75 only ends a search that has already
  succeeded (any value above the 0.45 limit decides nothing differently, it saves the cost); `SCALES` and `ROTATIONS_DEG`:
  a 10 % size error or a 5 degree turn costs the true target pad 0.2 to 0.3 of its score near, so the steps are 17 % and 10 to
  15 degrees and no finer (more tries, more penalty). **Measured per lock** (the real target pad red, random ground and green
  boxes of 0.7 to 1.4 times the lock; `evalr5` method: three recordings, locks 114 x 72, 89 x 82 and 31 x 44 px; "turned"
  = the real frame yawed 15 to 60 degrees at 0.7, 1.0 and 1.4 times, held at the lock's size and its own; strangers at or
  above 0.45):

  | lock | ground+green strangers at or above 0.45: 71060fc / 93535dc / now | turned target pad: min, p05, below 0.45 (71060fc / 93535dc / now) |
  |---|---|---|
  | near 114 x 72 | 6 of 724 / 7 of 724 / **0 of 724** | 0.28, 0.30, 32 of 54 / 0.53, 0.53, 0 / 0.44, 0.44, 5 of 54 |
  | mid 89 x 82 | 28 of 725 / 56 of 725 / **0 of 725** | 0.31, 0.32, 113 of 216 / 0.52, 0.56, 0 / 0.43, 0.47, 6 of 216 |
  | far 31 x 44 | 89 of 741 / 208 of 741 / **0 of 741** | 0.33, 0.38, 33 of 162 / 0.43, 0.47, 2 / 0.19, 0.30, 44 of 162 |

  **What colour cannot do, said plainly:** other RED things are not separated by it (a red roof, another red target pad;
  the "red-other" boxes of the recordings, at or above 0.45: 0 of 37 near, 14 of 32 mid, 1 of 49 far (3 and 11 before), 47
  of 49 at a 16 x 24 px lock; some of those boxes are plainly red target pads like the lock, so this is an upper bound). **The far lock lost
  recall at round 5** (the real target pad over its later frames below 0.45: 12 of 15 at its own size, 5 of 15 at 93535dc):
  grey structure of a 31 x 44 px box cannot prove identity. **Round 6 fixes that, see "Identity by box size" below.** Hue was fixed at the lock, so a target pad that changes hue (a light change) is not
  followed by it. The data are one drone, one flight, one red target pad colour: green and blue target pads were not locked (their
  hue is compared the same way, untested). **Cost** (laptop, 2 cpus, loaded; not measured on the Pi 5): a matching box returns after the direct try
  (0.1 ms), a turned one 5 to 8 ms, a stranger **3 to 6 ms median, 8 to 16 ms p95**, against 0.13 ms without `expected`.
  It is bounded per frame: only boxes of the **followed colour**, the nearest to the expected place first, at most
  **6 of them** and **30 % of the frame's period** together (`COMPARE_CAP`, `guidance.compare_budget_frac` 0.3, 12 ms
  at 25 fps; the nearest is always compared). **Only when identity is in question** (2026-12-21): the comparison
  runs when the session asks for a similarity, on a re-acquisition or relock, or when more than one box of the
  colour is inside the followed track's gate; a frame with one box in the gate (a second red box far away
  included) sends without it (counter `appearance-unneeded`). Its inputs (the template, the expected place and
  size) are taken before the frame goes in, so the result is the one an up-front comparison gave, and when it ran
  the frame's age is judged again after it (`tests/test_guidance_deferred_compare.py`: the same messages, field by
  field). Flight r000275 (2026-12-21): the hand-off grew from 14 to 25..31 ms mean under the lock with two red boxes
  per frame, and frames reached the 200 ms age limit (`dropped:stale`); what share the comparison had there is not
  known (no stage timing then): see "Hand-off timing". A box left over is **not proven**: it is marked `uncompared`, counted
  `appearance-skipped`, and never taken on a re-acquisition (`identity-refused:uncompared`; it can be on a later frame);
  this is not the same as a box with no template at all (no OpenCV), which the gate alone decides.
  **"Nearest" is in the frame's pixels (fix of 2026-12-20).** Until then the expected place was asked for at a frame
  width of 1 (`Observation.frame_width` was set only with a motion measure, and after the comparison), so the boxes'
  pixels were measured against a point in frame widths: "nearest first" was "nearest the picture's top-left corner".
  With a second box of the colour in the picture (drone 1's red leg bands, a roof) and the budget spent, the true
  target pad could be the one left `uncompared` and refused for that frame, with `visible: false` sent under the lock
  (`tests/test_guidance_link.py`, through the worker with real pictures: fails before). The observation now always
  carries the frame's width (`Observation.frame_width_px`, set by `observe`), and a width that is not a positive
  pixel count is an error, not a default.
  **Identity by box size (round 6, `camera.identity`).** Where grey structure is informative is a property of the camera
  (resolution, optics, compression), so it is a setting, in native pixels of the box (the information it holds), not a
  constant in the code: `size_boundary_px`, `try_penalties`, `veto`, `hue_tolerance` (`config.IdentityConfig`, validated;
  code defaults 5,000 px, 0.47/0.39/0.29, 0.15, 15, "measured on SIYI A8 mini 1280x720; recalibrate for another camera").
  `appearance.identity_score` is the one rule, used by the service and by the calibration tool: from the boundary up,
  grey structure times colour; below it, **colour against the lock decides** (hue and share, always relative to the target pad
  at lock time, never an absolute hue) **and the position gate does the rest**, and structure may only veto when even
  the best of its tries is under `veto` (the lowest of the real target pad's best tries over the small boxes, 0.23, rounded
  down by a 0.05 step after 0.05 of margin). `uncompared` boxes are still never accepted. Correctness does not depend on
  any spacing of the target pads: the gate (`relock_gate`, the chi-square gate) is the position evidence. **What the A8 data say** (`tools/identity_calibrate.py` on the four locks, the
  evidence is `tests/fixtures/identity_records.json`): structure never reached 95 % recall of the real target pad at under 5 %
  false acceptance at any size class (recall times colour: 0.67, 0.61, 0.81, 0.33, 0.97, 0.88, 0.90 for the classes
  under 1,000, 2,000, 3,500, 5,000, 8,000, 12,000 and above; cumulative from 5,000: 0.92), so the derived boundary is
  "never": colour and the gate decide at every size on this camera. **Cost, said plainly:** colour cannot separate other
  red target pads. Measured with the same collector, same-colour boxes (red blobs of other recordings, some plainly red target pads
  like the lock) at or above 0.45: colour only 37/37, 32/32, 49/49 (near, mid, far), against 25/37, 28/32, 33/49 with
  structure times colour from 5,000 px (and 24/37, 28/32, 31/49 from 3,500); the real target pad's later frames refused 0/12,
  0/81, 0/30 with colour only, against 2/12, 0/81, 0/30 at 5,000 (turned target pad refused 0/54, 0/216, 0/162 against 9/54,
  15/216, 0/162). Ground and green strangers at or above 0.45 with colour only: 6/724, 7/725, 1/741 (and 1/745 at the 18
  x 26 px lock), against 0/724, 0/725, 1/741 with structure from 5,000. So **colour only never refuses its own target pad and
  admits a few ground boxes and many red target pads; structure times colour refuses some real frames and admits fewer.** Which
  to ship is the owner's: set `size_boundary_px: 5000` in the camera file for the second. Telling red target pads of one colour
  apart needs the ground position (backlog C10). **The measured limit of the pixel gate (2026-12-18
  flights, flight height from the flight controller's relative altitude, gimbal pitch per session, fx 712.55, flat
  ground assumed; scratch script `rng.py`, not in the repository):** every red detection was 18 to 68 m away. A red
  object about 25 m BEHIND the target pad (along the line of sight) appears 87 to 234 px from it (median 234), inside the
  relock gate of about 190 px in 37 % of detections; beside it the object is at least 262 px away and never inside; in
  front of it 10 of 2,035 were inside. So today such an object is separated only by that pixel gate, and colour does
  not stop red. Only one red target pad was out per flight, so a second red target pad was never present in the data: its
  behaviour is not measured. A ground-distance gate is planned (backlog C10), not built. Round 5 measured against round 6 on the far lock (2b97c81 against
  this): the real target pad's later frames refused 12/15 against 0/30; turned target pad min 0.19, 44/162 refused against 0.81,
  0/162. **Not modelled:** a target pad of another colour (green, blue: untested), a second camera, the Pi's cost (the
  colour path adds no tries). **Bad end** (assumed values, information, not a verdict; scored with the A8 block):
  box edges jittered up to +-10 % of the size: turned target pad min 0.88 / 0.83 / 0.54 / 0.77 (near, mid, far, 18 x 26),
  nothing refused, strangers 6/723, 6/727, 1/741, 1/745; plus the hue shifted 11.5 units on every picture **on top of
  the 11.5 the far lock already shows** (so up to about 23, beyond the tolerance of 15): near and mid unaffected, far
  96 of 162 and the tiny lock 46 of 108 refused. The tolerance of 15 holds up to about 15 units of total drift, not
  beyond it. Assumed values: the 5 % detector margin, the hue shift, the jitter, the collector's 0.7 to 1.4 ground boxes,
  the 5 and 95 % criteria (`RECALL`, `FALSE_RATE`, set before looking).

  **A new camera** (recalibrate, do not copy the A8's numbers; the same steps with their pass criterion are
  [docs/camera-guide.md](docs/camera-guide.md) section 4.4): 1. record a few flights with the camera over the target
  target pad and other ground (the same recorder, any codec you fly with); 2. `python tools/identity_calibrate.py REC1.mp4
  REC2.mp4 ... --colour red --other green --save evidence.json` (several recordings, each with a lock; the first frame
  with a compact blob of the target colour is the lock; `--jitter 0.1 --hue-drift 11.5` runs the bad end); 3. paste the
  printed `camera.identity` block under `camera:` in the camera's config and read the table under it (false acceptance
  and recall per lock, the same table as above); 4. `python -m pytest` again. The block's `source` records where it came
  from.
  **Ground-distance gate (round 7, `guidance.ground_gate`, OFF by default; branch `fix/track-ground-gate`).** Colour and the
  pixel gate cannot tell a red object 25 m behind the target pad along the line of sight from the target pad (above:
  inside the relock gate in 37 % of detections). With `ground_gate.enabled: true` a **re-acquisition or relock** (a
  track unseen for more than the velocity horizon, never the frame-to-frame association of a held track) also asks
  where the box is on the ground relative to where the carried track says the target pad is: both pixels of the SAME
  frame are placed on flat ground from the height and the camera's depression (forward = along the line of sight,
  sideways from the pixel offset times range over f), the difference in metres is tested with a chi-square gate (13.8,
  2 dof) on a covariance of the pixel noise, the camera-motion measure's carried error (`Track.carry_var`: the filter's
  velocity and drift terms are NOT used, a target pad does not move on the ground) and the common bias (height, pitch,
  roll through a numerical Jacobian of the difference). **No distance between target pads is assumed (owner,
  2026-12-20; "No ceiling unless a spacing is stated" below).** Heading is not needed.
  **Fail closed in the only sense that is safe:** without a fresh height (`height_max_age_s`), a pitch, a ray at least
  `min_depression_deg` below the horizon, or the local scale, the check says so (`ground-gate-unavailable:<why>`, in
  the counters and `status().guidance.ground_gate`) and the pixel gate alone decides; it never accepts or refuses on
  missing data. **The prior is data too (fix of 2026-12-20).** The box is compared with the place the track was
  CARRIED to through the camera's measured motion. When any frame since the last real detection had no measured motion
  (no matrix: the measure ran over `ego_budget_ms`, blur, too few features, the chain restarted after a dropped frame;
  or no measure at all: OpenCV missing, a frame without pixels), the place was only held and nothing states how far
  the picture went meanwhile: the answer is `ground-gate-unavailable:camera-motion-unmeasured` and the pixel gate
  decides, until the next real detection makes the place a measured one again (`Track.carry_measured`,
  `groundgate.evaluate`). Before this the gate refused against the held place, and because a refused box never
  corrects the place it refused the true target pad on every frame for `relock_window_s` (15 s), longer than the
  node keeps asking (3 target servos, 5 s per acquire, an 8 s freeze): with the 12.5 m ceiling of that day a target
  pad back 70 or 100 px higher or 150 px
  to the side after 10 frames without a matrix was never measured again in 20 s and all three servos were spent
  (`tests/test_groundgate.py`, a real `Session` with the node played; with the fix it is measured on its first frame
  back, as with the gate off). **The price, said plainly:** on those frames the gate does not protect either: a
  lookalike inside the pixel gate is taken as it was before round 7. On the 2026-12-18 recordings the service's own
  measure gave no matrix on 28 of 4,449 frames (0.6 %, three segments of recording 20261208T055553Z-11, laptop, no
  time budget; **the Pi's rate with the 25 ms budget is not measured**, counters `guidance:ego-failed` and
  `guidance:ego-motion-overrun`). `guidance.ground_gate.enabled: true` with `guidance.ego_motion: false` is refused
  when the configuration is read (the gate could never decide), and a measure that is asked for but cannot be
  imported is the readiness reason `guidance:ground-gate-no-motion-measure`. **Sources** (what the app has): the height is the node's `alt_rel_home_m`, i.e. **height above home,
  not above ground**, polled by `groundgate.HeightSource` (one pose lookup every `height_poll_s`, at an instant the node
  can bracket; its own supervised worker "height", own request budget); on sloping ground it is wrong by the slope times
  the distance from home, and `sigma_height_m` (3, assumed) plus `climb_mps` times the reading's age cover it. The
  pitch is the gimbal's: in follow mode earth-frame (the read-back when the tilt states one, else the kept pitch);
  in fpv the camera is fixed to the airframe, the drone's own pitch is unknown and `sigma_pitch_body_deg` (8, assumed)
  is used. Roll 0 with `sigma_roll_deg` (assumed; the roll's sign convention was not verified). **Switching:** edit
  `guidance.ground_gate.enabled` and restart the service; off is exactly the pixel gate (`test_off_is_the_pixel_gate_exactly`).
  **No ceiling unless a spacing is stated (owner, 2026-12-20).** Round 7 also refused any box further than 12.5 m
  from the carried place whatever the covariance said: half of an assumed 25 m between target pads, one site's layout
  (target pads are laid 35 m apart now, and a mission states no such distance). That number is gone from the code:
  `guidance.ground_gate.spacing_m` is optional with no default, and
  without it the chi-square test alone decides (`ground-refused:far`; the reason `ground-refused:ceiling` cannot
  occur). A file that states `spacing_m` (1 to 1000 m, what the operator knows of the site) gets the ceiling
  `ceiling_frac` (0.5) times it exactly as before; `ceiling_frac` without `spacing_m` is refused.
  `groundgate.check(..., ceiling_m=None)` takes the ceiling as an argument: the seam for its proper source, the
  mission's own value sent by the node with the acquire (proposed optional field `min_same_colour_separation_m`,
  absent = no ceiling; **not built**, after Monday, backlog C11). **Monday's install template states the value on
  purpose** (`deploy/config.siyi_a8.yaml`: `spacing_m: 25`, `ceiling_frac: 0.5`, owner, 2026-12-20), so the drones
  fly with the 12.5 m ceiling. What that is: a re-found box more than 12.5 m on the ground from where the followed
  target pad was is not that target pad (a target pad does not move). It only compares boxes of the followed colour,
  so other colours' target pads do not matter; it tells the target pad from same-colour look-alikes (a roof, the
  drone's own leg bands). It is stated for the field lay-out, not assumed by the code, and after Monday the value
  comes from the mission. **What it costs to state none, said plainly: the gate is weaker
  without the ceiling, and it is nearly nothing at a low height; no other bound was put in its place.** The
  chi-square test opens as the carried error grows (1.5 px a frame), so it delays a far object rather than keeping
  it out, and from 10 m the 3 m of assumed height sigma make it refuse nothing inside the picture. Computed
  2026-12-20 (laptop; `groundgate.check`, A8 fx 712.55, flat ground, the camera's motion measured on every frame of
  the gap; the target pad at the 102 picture positions of every 10th red box of flight 3, a red object injected
  behind it along the line of sight, counted where it lies inside the 192 px relock gate; **height and depression
  are ASSUMED**, so this is a model on real picture positions, not a replay of a flight), refused with the 12.5 m
  ceiling -> with no spacing stated:

  | height, depression | object | inside the pixel gate | after 1 s | 3 s | 8 s | 15 s |
  |---|---|---|---|---|---|---|
  | 30 m, 35 deg | 25 m behind | 46 of 102 | 46 -> 46 | 46 -> 41 | 46 -> 11 | 46 -> 0 |
  | 35 m, 35 deg | 25 m behind | 56 of 102 | 56 -> 56 | 56 -> 51 | 56 -> 20 | 56 -> 2 |
  | 40 m, 35 deg | 25 m behind | 90 of 102 | 90 -> 90 | 90 -> 85 | 90 -> 53 | 90 -> 29 |
  | 30 / 35 / 40 m, 35 deg | 10 m behind | 102 of 102 | 97 / 97 / 95, unchanged | 67 / 65 / 61, unchanged | 26 / 5 / 1, unchanged | 0, unchanged |
  | 10 m, 35 deg | 13 / 15 / 20 m behind | 28 / 8 / 3 of 102 | all -> 0 | all -> 0 | all -> 0 | all -> 0 |
  | 10 m, 35 deg | 10 m behind | 38 of 102 | 0 -> 0 | 0 -> 0 | 0 -> 0 | 0 -> 0 |
  | 10 m, 45 and 55 deg | 10 to 25 m behind | 0 of 102 (the pixel gate keeps them out) | - | - | - | - |

  So round 7's "25 m behind: all refused at every gap" holds without a stated spacing only for a short gap: all at
  1 s, about nine in ten at 3 s, a quarter to six in ten at 8 s, almost none at 15 s from 30 to 35 m (a third from 40 m).
  An object 10 m behind was never the ceiling's (it is inside 12.5 m): unchanged. On the optical axis the chi-square
  test alone first refuses an object 4.5 to 5.5 m behind after 0.4 s, 7 to 8.5 m after 1 s, 13 to 16 m after 3 s
  (30 to 40 m, 35 degrees), and none inside the picture from 8 s on, or from 10 m at any gap. In a session
  (`tests/test_groundgate.py`): a box 100 px up the picture (about 20 m further) with the motion measured is refused
  for 6 s and more with 25 m stated, and for 30 frames (1.2 s) and then taken with none. What still stands between
  such an object and the lock: the pixel gate, the appearance check, the 15 s relock window, and the node's own
  anchor gate on the lock's ground point. **The numbers of the next paragraph were measured WITH the 12.5 m ceiling
  (round 7, before this change); with no spacing stated their "25 m behind" rows weaken as the table says.**
  **Measured on the real 2026-12-18 flights (drone 1, red detections of the payload logs, FC relative altitude, gimbal
  follow, fx 712.55, flat ground; replay `rng.py`-style, two of the three flights had usable red detections and height,
  172 frames sampled, every 10th pad frame, edge boxes included, the gimbal pitch from the status records every 2 s):** the real target pad, carried through a measured camera motion and re-acquired after 1, 3, 8
  and 15 s: **0 of 172 refused at every gap**, also with the height 3 m wrong either way, the pitch 3 degrees wrong
  either way, and the carried place 10 or 20 px wrong; a 40 px carried error is refused at 1 s (172 of 172) and
  accepted from 3 s on (the carried error has grown to the tolerance). A red object injected 25 m BEHIND it: **42 of 172
  lie inside the 192 px relock ceiling (24 %; the 37 % above counts every detection), all 42 refused at every gap**;
  10 m behind: 132 of 172 inside the ceiling, refused 132, 119, 78 and 25 of 132 at 1, 3, 8 and 15 s (the gate opens as
  the carried error grows: `h_sigma_px` 1.5 px per frame is the track's own, conservative assumption); the same counts
  within 3 objects under the height and pitch errors above (25 m: all refused; 10 m at 8 s: 52 to 55 of 68 and 23 to 26 of
  64 in the two flights). **Cost:** 0.055 ms median, 0.11 ms p99 per candidate on the laptop (2 cpus); the Pi was not
  measured; one node pose lookup a second. **What it cannot catch without the heading:** the ground place of an object
  within the gate's metres of the target pad (about 3 to 5 m at 1 s, 10 m and more after 8 s), a same-colour pad that
  is nearer than that, a moved target pad (sheet) versus a stranger, and any object whose bearing and range happen to
  equal the target pad's; and it does not separate several target pads of one colour (that needs their ground
  positions, north/east, with the heading: backlog C10). **Not measured / assumed:** every sigma (README table of the
  config), the pitch read-back accuracy, the ground flatness (the sites are not flat), the ego error in flight (the
  replay carries the track with a perfect camera motion plus the stated errors, not the app's own `EgoMotion` on the
  flights' pictures: the logs hold boxes, not frames), no second red target pad was ever present in the data, and the
  pose lag of the height. The calibration tool does not learn the sigmas: there is no ground truth in the recordings.
  **Time alignment (round 7).** The pitch and roll of a frame are the gimbal read-back nearest its capture time within
  its confirmation (`GimbalKeeper.attitude_at`, never the latest one; frames captured while the gimbal moves are dropped
  upstream, `dropped:gimbal-unconfirmed`, so a pitch step never reaches the gate at a stale pitch); the pitch sigma is
  widened by `gimbal.tolerance_deg` and by `pitch_drift_dps` (0.1, assumed) times the read-back's age, and a read-back
  older than `pitch_max_age_s` (60) is not used (`ground-gate-unavailable:pitch-stale`). The height is carried from its
  reading to the capture at the last two readings' rate (at most 3 s; a dive of -6 m/s and a climb of +5 m/s tested)
  and the age widens its sigma by `climb_mps`. A 10 degree roll moves one pixel by 2.0 m sideways and 3.1 m forward on
  the ground; the check is a difference of two points of one frame, so a roll error both share mostly cancels, and the
  roll sigma is in the covariance (tests). **Relock time on the real losses** (flight 3, losses of 1.4, 10.1 and 1.5 s at
  438.8, 459.7 and 481.0 s of the payload log; the camera's motion over the gap taken from where the target pad
  reappears, an oracle): the target pad is taken back at the frame it reappears with the gate off and on (0 extra
  frames, 3 in one loss with a red distractor in view, equal off and on); a distractor 10 m behind never took the lock
  in those replays even with the gate off, so they cannot show the gate's benefit: the 172-frame replay and the tests do.
  **Replay of real pictures (2026-12-20, `tools/groundgate_replay.py`, laptop; simulated inputs are named, nothing
  here is a flight).** The recording's pictures go through the default blind check, the service's `EgoMotion` and a
  real `Session` with the gate on; the detector is a red-blob stand-in (not the Hailo model), the height and
  depression are ASSUMED (35 m, 35 degrees; the recording does not carry them), the node is played. The real 2.0 s
  blind spell (segment 00004, frames 622 to 672, 51 concealed frames): the measure spans it (100 features followed, 99
  agreeing), the target pad is taken back on the first frame after it under the same track id with
  `ground-accepted` and no refusal, also at 20 m / 47 degrees and 40 m / 30 degrees
  (`tests/test_groundgate_replay.py` replays the saved inputs, `tests/data/blind_spell_seg4_560_760.json.gz`); with
  that one measure discarded (the labelled bad end, assumed: a Pi over its budget on that frame) the gate is
  unavailable and the pixel gate takes it back on the same frame. Frames 0 to 620 of the same segment with the
  stand-in's box withheld for 10 frames in every 50: 12 re-acquisitions, 12 `ground-accepted`, 0 refused, one track
  id. Carried over 0.3 to 3 s of really measured motion (the review's scan, three segments, 204 to 291 samples per
  gap), the red sheet's carried place was wrong by 1.0 to 5.1 px median, 17.6 px at most, and the gate refused none
  at 30, 35 and 40 m with 35 degrees assumed.
  **Cost** (`python tools/groundgate_bench.py`, laptop, 2 cpus, 5,000 runs): `make_view` 0.0015 ms, `height_at` 0.0004 ms,
  one candidate 0.034 ms median (0.043 p99), six candidates 0.21 ms median (0.24 p99, 0.50 max); the Pi 5 is to be run
  with the same script. **Known limits, accepted for Monday (owner, 2026-12-19):** a red object 10 m behind after a
  gap of 8 to 15 s is refused only 60 % and 20 % of the time (the carried error has grown); an object within a few
  metres of the target pad on the ground passes; the height is above home, not ground; every sigma is assumed; the
  replay's camera motion is the track's own carry model, not the app's `EgoMotion` on the flights' pictures; no
  second red target pad, run-in and dive only partly covered (the replay samples every 10th frame of all red
  detections with a known height, the gimbal pitch from the 2 s status records); a pitch known only from the read-back is as good as
  the gimbal's 30 s recheck keeps it within `gimbal.tolerance_deg`. **A refusal is not bounded in time (decided
  2026-12-20, open for the owner):** where the motion WAS measured on every frame, a box the gate refuses is refused
  on every frame while it stays where it is and the prior lives (`relock_window_s`), which is right for a lookalike
  and wrong for the true target pad if the carried place itself is wrong (a measure that followed the airframe or a
  moving background: drone 1 has no airframe mask yet). Without a stated spacing the refusal ends by itself as the
  carried error grows (the chi-square test opens: the table above); with one, the ceiling refuses for as long as the
  prior lives. The position alone cannot tell the two cases apart, so a rule like "after N refusals
  the prior is dropped" would hand the lock to the lookalike after N frames in exactly the case the gate exists for;
  locking the wrong object is the owner's decision (AGENTS.md rule 2), so no such rule is built. Each refusal is
  logged (`guidance-ground-refused` with metres and chi-square) and counted. **Seams, not built:** the height and the attitude
  come in through two callables (`GuidanceLink.height_at`, `GuidanceLink.attitude_at`) that the pose stream
  (`feat/pose-stream`) and the gimbal's per-frame 0x25 angles can replace without touching the gate; the ground
  place is relative (forward, right) and becomes north/east by one rotation once a heading exists; the check is keyed
  by the track it is asked about (`Session._on_the_ground(track, ...)`), so several target pads of one colour keep
  their own predictions.
  `Appearance.similarity(rotation_deg=...)` takes a known rotation (the pose stream, later) and then tries only that and 8
  degrees either side. A template **update** is gated and aligned by the template at the lock (`anchor`), by the best match
  within 15 % of the box (a detector's few pixels of jitter no longer refuse it), so a box that slides off the target pad
  by a pixel a frame is learnt 23 times in 199, not 199, and the template still matches the true target pad at 0.92. A
  border-cut box showing under 30 % of the target's full box is not compared (no appearance check, the gate decides). **The
  anchor gate refuses updates from 30 and 45 degrees turned (and accepts 0 to 20), so the template stops learning in a
  turn and keeps the look it had: stated and acceptable, the turned search finds the target pad meanwhile.**
  Of several
  candidates inside the gate the one with the best look and place together is taken (`identity-by-appearance`: the similarity less
  half the way to the gate's edge, so a rival that looks 0.15 better does not outrank the expected one, one that looks 0.75 better does); a target found again after
  more than 0.3 s without a detection, and every relock, needs a similarity of at least 0.45 and a width within 2.5 times
  the old track's (`identity-refused:appearance`, `identity-refused:size`; settings `guidance.reacquire_min_similarity`
  and `guidance.size_ratio_max`, which reach the session since 2026-12-20: before, the first only gated what the
  template learnt and the session kept its built-in 0.45, and the second was not a setting), so another red object
  inside the gate does not take the lock; a relock inherits the lost track's template. Where the detector gave nothing for the
  locked target, the template is searched within 0.75 box sizes of the expected place for at most `bridge_s` (1 s), and a
  find of at least 0.6 is a visible measurement with three times the noise that never feeds the template
  (`bridge-found`; each run is logged `guidance-bridge-start` / `guidance-bridge-end`: the measurement has no field to mark it, backlog C9). A find is not a detection: it does not count as a confirmation hit and does not restart the
  clocks, so a lock lives at most `bridge_s` on finds alone and is lost after `lost_after_s` (3 s) without a real
  detection, however well the template matches. **A new track is proposed once seen in 3 of the last 5 frames** (`candidate-unconfirmed`
  counts the frames before). Measurement noise is the base 0.003 frame widths, 1.6 times it for a box cut off by
  the picture's border (measured: those boxes have 2 to 2.5 times the innovation variance of the others);
  nothing in the logs shows it growing with the box's width in the 0.02..0.15 frame widths the flights had, so that
  term is 0.
  **Duplicate boxes are merged** before association (`merge_duplicates`: of two boxes of one label with IoU of 0.5 or
  more, or one 80 % inside the other, the more confident is kept), and **the position sent is the filter's**
  (the measurement smoothed with the track's history, moved through the camera model's local scale), not the raw
  box centre. The filter's covariance has no field in stream 1.1 (a gap for the node's 1.2, backlog C9); the node
  receives the filtered angles and the box's own size.
  **Why (drone 1, 2026-12-18, flight 3):** the stream went blind for 2.0 s; after 25 frames (1 s) the track was
  given up, the target pad came back 2 px from where it was under a new id, the lock got `visible: false` until
  the node released it as `lost`, and the relock took the most confident red in frame. Replayed through this
  code from that flight's detection log, the lock keeps `trk-1` from 259.4 to 298.7 s (928 frames visible, the
  blind frames sent as nothing, one re-attachment); the old code gives the target pad `trk-2` at 288.55 s and 306
  `visible: false`.
  **The noise model, measured again on the production association** (the first version built its chains with
  a 0.06 frame width limit and confidence 0.5, production gates at 0.15 and takes what the report floor lets
  through, 0.3 in those flights, and used them to tune the gate: circular). Now every frame of the four 2026-12-18
  detection logs goes through the production path (`merge_duplicates`, the report floor of each log, `Track` with
  the production `Motion`, gate 0.15, 25 missed frames): 6,302 accepted associations in 82 tracks, 105 frames
  whose nearest same-colour box fell outside the gate (1.6 % of the 6,407 tried; 41 of them within 0.15 frame
  widths). Normalised innovation squared of the accepted: mean 0.29, median 0.013, p90 0.51, p99 7.3, p99.9 12.1,
  max 13.6 (a consistent filter has mean 2, p99 9.2, p99.9 13.8), 39 above 9.21 (0.62 %), none above the 13.8 gate
  (which truncates what is accepted). Reading: most frames are calm (the median is a hundredth of the expected),
  the tail is heavy: 1.6 % of nearest boxes are not the track's (their median NIS is 33; what they are was not
  characterised, and the gate is not widened to take them). The gate is not retuned from this. Boxes touching the border:
  mean NIS 0.58 and 0.77 at widths 0.04..0.10 against 0.28..0.33 for the others. On data drawn from the filter's
  own model the filter is consistent and the gate keeps its probability (`tests/test_track.py`). Not modelled: a
  target that turns faster than the gate allows (a new track then), a parallax of near objects.
- **A blind camera sends nothing** (camera.blind, "Camera blind" below): a corrupt or blank frame is no
  measurement, counted `dropped:camera-blind:<reason>`. The node then sees silence, which the contract reads as
  "the stream died" (holding `stale` after 500 ms, released `stale-stream` after 3 s), not `visible: false`
  ("looked and saw nothing"). The track coasts meanwhile. `camera_fit.rate_hz` counts usable frames only.
- **One bad frame costs one frame (fix of 2026-12-20).** An unexpected exception in a frame's work (the template
  search and comparison, the gimbal's stamp, the ground view, the session, the JSON encoding) is caught at the link,
  where the frame is owned: the frame is dropped and nothing of it is sent (the node sees one frame of silence, never
  a wrong measurement), the motion measure's chain restarts, the held tracks are marked un-carried (so the ground
  gate does not trust a place that frame did not carry), and the next frame is served as usual under the same lock
  and connection. Counted `guidance:frame-error:<stage>` and `guidance:dropped:frame-error`, logged
  `guidance-frame-error` with its traceback, stage, frame, lock and track once per stage and error type, kept in the
  status (`guidance.frame_errors`), and readiness carries `guidance:frame-error` until 50 frames in a row went
  through (`FIT_WINDOW`, the window the camera's fit is judged over). A failure after the frame was sent (the
  template's update) drops nothing. Before, such an exception reached the app's worker loop, which waits 1 s,
  doubling to 30 s, before the next step (`worker:guidance`): seconds of silence under a lock for one bad picture.
  A fault that repeats on every frame is still a silent stream; readiness and the log say which stage.
- **Never late.** One slot holds the newest frame; a frame too old at send time, or one the socket does not take
  at once, is dropped and counted, not queued. Detection never waits for the stream.
- **Hand-off timing** (2026-12-21). The status's `metrics` time each frame's work in the worker:
  `guidance_wait_ms` (detected to taken by the worker), `guidance_handoff_ms` (taken to sent), and per stage
  `guidance_stage_<stage>_ms` for `grey`, `motion` (the camera-motion measure), `bridge` (the template find over a
  missed detection), `observe`, `prepare` (gimbal stamp, ground view, attitude), `compare` (only the frames that ran
  it), `session`, `send`, and `learn` (the template's update, after the send). A measurement or candidate sent with
  less than `guidance.frame_age_warn_ms` (20) left before the node's `max_frame_age` is counted
  `guidance:sent-near-age-limit`: the frames a few more milliseconds would have cost. The limit is unchanged.
  Per picture, while a lock or an acquire is in force, the detection log has a `gh` line: sent (with its age at
  send) or the reason it was dropped (`gimbal-unconfirmed`, `stale`, ...), and the same stage times
  (detectionlog.py's docstring lists the fields).
- **Limits** (frame age, capture sigma, rates) are taken from the node's `welcome`, with `task_limits.target_servo`
  over the general ones if the node sends it (proposed for stream 1.2, not released). When the camera does not
  meet them, readiness carries `guidance:frame-age`, `guidance:capture-sigma` or `guidance:low-rate` with the
  numbers, from the first second and without a lock; the log says `guidance-camera-unfit` and the status has
  `guidance.camera_fit`. A frame over the age limit is not sent. One over the sigma limit is sent with its true
  sigma, and the node holds (`capture-uncertain`).
- **The ground gate without its motion measure** (`guidance.ground_gate` on, OpenCV missing) is readiness
  `guidance:ground-gate-no-motion-measure` for the whole run.
- **No stream** is readiness `guidance:<code>` (`unreachable`, `forbidden`, `unknown-camera`, `too-many-streams`,
  `unsupported-version`, `node-restarting`, ...). Reconnect: 0.5 s doubling to 5 s, never sooner than the node's
  `Retry-After`. Nothing survives a reconnect. Counters are `guidance:*`.
- **`distance_m` is not sent**: the app has no range yet (camera plan T2). The node falls back to flat ground.

**The SIYI A8 mini and the limits.** A node with stream 1.2 allows a `target_servo` lock 200 ms and 25 ms
(`task_limits`), and this camera meets them: measured on drone 1 on 2026-12-16 with the detector and the video running,
frames 145 ms old at the stream, sigma 15 ms, 25.5 frames/s. The node of `release/2026-12-14` without that change takes
at most 100 ms and 2 ms: with it the app reports both and no standoff can track.

**On drone 1, as written on 2026-12-16:** the service connects to the real node (stream 1.2), idle: no lock had been held there,
on the bench or in flight, and the node's camera declaration was provisional (the maker's 81 degrees, no calibration).
Since then the lens was calibrated (2026-12-16, "What the node and the mission must say" above) and drone 1 flew three
standoff missions on 2026-12-18 with the calibrated declaration (swarm-orchestrator
`tests/data/flights/2026-12-18-drone1/README.md`); this section was not rewritten after those flights.

**Tested on the laptop only:** the protocol on a controlled clock and the worker over a real loopback socket,
every message of both sides checked against the contract's schema (`tests/test_guidance.py`,
`tests/test_guidance_link.py`); and the node's conformance harness with a simulated camera (20 ms old frames,
sigma 500 us; `tools/guidance_harness_app.py` says how). As the service runs, `target_servo`, `idle_keepalive`
and `concurrent_session` pass, and `handshake` is marked failed because its rule H3 needs a candidate nobody
asked for. Most other scenarios need a `follow` lock on such a candidate: with the driver's `--all-tasks` the
same client passes 19 of 20, `precision_land` skipped. **Not proven:** a lock on a real target pad
with the real node, camera and detector; flight.

## SIYI camera tool

`python -m swarm_payload.siyi_cli <command>` talks to a SIYI A8 mini over its UDP SDK (port 37260).
It is a bench and operator tool (`src/swarm_payload/siyi.py`: frame codec, payload codecs, one UDP
socket, standard library only). It sends gimbal and camera commands to the camera and nothing to the flight
controller or the node. The service never imports the tool; with a `gimbal:` section it uses the same client
and the same pointing procedure (`siyi_pointing.py`) to keep the gimbal's mode and pitch
([Gimbal ownership](#gimbal-ownership)), and nothing else of the SDK.

| Command | What it does | Changes the camera |
|---|---|---|
| `probe [--json]` | Firmware versions, hardware id and model, attitude, gimbal mode, main and sub stream configuration, whether 0x81 (get IP) answers. Exit 0 when the firmware and hardware id were answered, else 1 with a one-line reason | no |
| `attitude [--watch N] [--interval S]` | Reads yaw, pitch, roll and their rates, N times | no |
| `set-pitch DEG [--yaw DEG] [--tolerance DEG] [--settle S]` | Commands absolute pitch and yaw (yaw defaults to 0: the command always sets both axes), prints the attitude before and after, exit 0 only when the read-back is within the tolerance (2°) inside the bounded wait (5 s). Outside yaw ±135° or pitch -90°..+25°: refused, nothing sent, exit 2 | yes |
| `set-mode lock\|follow\|fpv [--pitch DEG] [--tolerance DEG] [--settle S]` | Selects the gimbal mode and reads it back (0x19); already in that mode: nothing is sent. With `--pitch` it then points the gimbal as `set-pitch` does, after waiting for the gimbal to stop moving. A mode or pitch that is not valid: refused, nothing sent, exit 2 | yes |
| `centre` | Centres the gimbal, prints before and after, checks yaw and pitch read back near 0 | yes |
| `set-stream --width W --height H --bitrate-kbps K --codec h264\|h265 [--stream main\|sub]` | Sets a video stream, prints before and after, exit 0 only when codec and resolution read back as requested (a differing bitrate is printed as a note) | yes |
| `set-ip --ip A --mask M --gateway G` | Refused (exit 2, nothing sent) unless 0x81 answers and its reply decodes to the address in `--host` | yes |

Common options: `--host` (default `192.168.144.25`), `--port` (37260), `--bind ADDR` (the local source
address: the Pi has several interfaces), `--timeout` (seconds per try, default 1), `--retries` (default
2). Exit status: 0 done, 1 the camera did not answer, answered badly, or the read-back differs, 2 bad
arguments or a refused change.

Every wait is bounded (timeout × tries, on the monotonic clock). A reply is matched by its command id;
other valid frames (for example attitude frames the camera pushes) are counted and passed over, and
datagrams left over from an earlier request are dropped before a new one is sent. "No reply (command not
supported by this firmware, or camera unreachable)" is reported apart from a CRC or format error.

**Measured on 2026-12-15 (drone 1, A8 mini firmware 0.3.7 / gimbal 0.4.10)**, used as the test vectors:

- Frame: `55 66`, CTRL, payload length (uint16 LE), sequence (uint16 LE), CMD_ID, payload, CRC16/XMODEM
  (uint16 LE) over everything before it.
- 0x01 firmware version: two uint32 LE, the low three bytes are major.minor.patch (the top byte is a
  board marker).
- 0x02 hardware id: ASCII `7302254020`, NUL padded; the prefix `73` is the A8 mini.
- 0x0D gimbal attitude: six int16 LE, yaw, pitch, roll in tenths of a degree, then their rates.
- 0x19 gimbal mode: one byte (0 lock, 1 follow, 2 FPV); the unit answered 1.
- 0x20 stream configuration (request: 1 main, 2 sub): the main stream answered H.265, 1280×720,
  1570 kbit/s, and a last byte of 30 that is taken as the frame rate (inferred, not confirmed).
- 0x81 (get IP) and 0x40: no reply at all in 4 tries. An unsupported command is silence, not an error frame.

**Run on drone 1's camera on 2026-12-15** (the tool itself, from the Pi): `probe`, `attitude`, `set-pitch`
and `set-mode`.

- 0x0E set angles: pitch -40 was reached and read back as -39.9..-40.0 within 5 s; pitch is **negative
  down**. The reply carries the angles at that moment, not the target.
- 0x0C with one byte 3, 4 or 5 selects lock, follow or FPV. **The camera sends no reply to it**; 0x19 then
  reports the new mode (0, 1, 2).
- A mode change usually recentres the gimbal (pitch back to 0; follow to FPV and FPV to follow did, lock to
  follow once did not). An angle sent while the gimbal is still recentring is overridden: the gimbal ends at
  0. So `set-mode --pitch` waits until yaw and pitch rates stay under 2 deg/s for three reads, then sends
  the angle, then reads it back. Without that wait the first version ended at 0 with exit 1.
- The modes, as SIYI names them: **follow** holds pitch and roll against the horizon and turns in yaw with
  the drone (the unit's mode when first read); **lock** also keeps its compass direction when the drone
  turns; **FPV** holds the camera fixed to the airframe, so it tilts and rolls with the drone.
- **The set-up of 2026-12-15 was FPV at 40 degrees down** (owner, 2026-12-15: the camera must look where the drone looks
  and not move against the airframe). **Since 2026-12-18 it is follow at 35 degrees down** (owner; "Gimbal
  ownership" above); `deploy/gimbal.sh` with a bare number still selects FPV, so say `follow` to it. In FPV the commanded pitch is against the airframe: with the drone on
  its gear, -40 was commanded and the camera reported -44.5 (taken to be the drone's own 4 degrees
  nose-down plus a report against the horizon; not verified). Not flown: how much the picture shakes
  without stabilisation, and what that does to detection.
- Not known: whether the camera keeps the mode and the angle over its own power cycle (it kept them over a
  power cycle of the Pi, with the camera still powered).

**`deploy/gimbal.sh`** wraps the two commands for bench and field tests. The number is degrees **down**:

```
deploy/gimbal.sh status      # mode and angles, changes nothing
deploy/gimbal.sh follow 35   # follow mode, 35 degrees down: the set-up since 2026-12-18 (also: lock, fpv)
deploy/gimbal.sh 40          # a bare number: FPV mode, 40 degrees down (the set-up of 2026-12-15)
deploy/gimbal.sh up 10       # 10 degrees above level
deploy/gimbal.sh watch       # the angles twice a second
```

It finds the code beside itself (also through a symlink; `SWARM_PAYLOAD_SRC` overrides) and passes the
tool's exit status on.

**Not verified on hardware** (encoded from SIYI's SDK document, exercised only against the tests' fake
camera): 0x08 centre, 0x25 attitude push stream (used by the service only with `gimbal.attitude_stream.enabled`:
[Gimbal attitude stream](#gimbal-attitude-stream-gimbalattitude_stream-off-by-default)), 0x21 set stream configuration, 0x82 set IP, and the layout
of a 0x81 reply. So `centre`, `set-stream` and `set-ip` have not run against a camera. The service sets the
mode and the angle at start when its configuration has a `gimbal:` section
([Gimbal ownership](#gimbal-ownership)); that has run against the tests' scripted camera only.

## Camera delay (the white flashing screen test)

**The procedure is [docs/camera-guide.md](docs/camera-guide.md) section 4.2.** This section is the reference: how
the tool works and every measurement made with it. The measurement the configuration carries (132 ms, sigma 25,
drone 1, 2026-12-16) was made with the **white flashing screen test**: a window on a screen in the camera's view
turns white and black (`--screen`). Call it by that name. The tool can also switch a lamp on a GPIO pin
(`--gpio N`); that variant has never been run.

`python -m swarm_payload.latency` measures `camera.rtsp.latency_ms` and its sigma (plan row W4): a light in
the camera's view is switched at random moments and the arrival of the first frame that shows each switch
is timed, on this Pi's monotonic clock, through the configured camera source.

- `latency = median(switch -> arrival) - half a frame interval`: the switch falls at a random point between
  two exposures. The loop that waits between switches ends on a frame's arrival, so the tool adds a random
  wait of up to two frame intervals before each switch; without it every reading carried the same error of
  up to one interval (found by the test with a simulated camera).
- The light is found by itself (the 24-pixel block that changes most between on and off); under 12 grey
  levels of change it is refused ("the LED is not visible"). Fewer than 80 % of the switches seen within
  1.5 s: refused. `--switches` (default 200, about 1 s each), `--json` (carries `roi` and `contrast`).
  In this tool's messages and option help "the LED" means the light, whichever it is.
- **Live aim view:** with `--screen ... --aim-view 120` the laptop's window shows the camera's live picture in its
  lower half and flashes the upper half. The line on the picture says `NOT SEEN`, or `SEEN 2/3, contrast 95 good,
  fills 30 %`; the green box is the light. Turn the camera or the screen until `AIM GOOD`; the whole window then
  becomes the light and the measurement starts by itself. Any screen will do, the laptop's own or an external
  one; place the window with `tools/latency_screen.py --size 1900x1000+1920+0`.
- **Aim check (see what the camera sees before the run).** Every run starts by finding the light and
  printing one line: `light found at 600,340 24x24, contrast 95: good` ("weak" under 36 grey levels), or
  `no light found: ...` and exit status 1. To check the aim without measuring (about 5 s a try):

  ```
  python -m swarm_payload.latency --config deploy/config.siyi_a8.yaml --screen 192.168.144.30:5700 \
      --aim-only --snapshot /tmp/aim.jpg
  scp pi@drone-1.local:/tmp/aim.jpg .        # on the laptop: look at the picture
  ```

  - `--snapshot PATH` (`.jpg`, `.jpeg` or `.png`, in a directory that exists): one frame taken with the
    light on, the block found drawn as a green box, the status line written along the top. **It is written
    when no light is found too** (no box, or a box around the bright patch that did not follow). A bad path
    is refused (exit 2) before the light is switched. Works with or without `--aim-only`.
  - `--aim-only`: find the light, prove it follows, exit: 0 when found, 1 when not. Nothing is measured.
  - **The blink proof.** The light is switched on and off three times while it is being found, and the
    block found must be bright at every "on" and dark at every "off". A block that changed only once (a
    lamp switched, a hand through the picture) is refused: "the camera sees a bright patch, but it does
    not follow the light: point the camera at the white window (or the LED)". The same message is given
    when nothing follows the light and the picture has a bright patch (40 grey levels above its median).
  - Built and tested on the simulated camera only: **not run on the real camera yet**.
- `--gpio N`: an LED and a 220..1000 ohm resistor between the pin and ground; python3-libgpiod 2.x (on the
  Pi's image). On drone 1, GPIO 17 (pin 11, ground on pin 9) was free on 2026-12-15.
- `--screen IP:PORT`: `python3 tools/latency_screen.py --bind IP --port PORT` on a laptop shows a window that
  turns white or black on one datagram per switch. The datagram's travel, the laptop's drawing and its panel
  are counted as camera delay: **the figure reads high by typically 10..40 ms, not measured**.
- Stop the service or the preview first: they hold the camera's stream.
- Against a simulated camera, known delays of 95, 180 and 320 ms come back within 4 ms (the tests).
- **Measured on drone 1 on 2026-12-15, `--screen`** (the A8 at 1280x720 H.265 25 fps, TCP, OpenCV's FFmpeg
  decoder, the laptop on the HM30 ground unit, link round trip 2.7 ms): 200 of 200 switches seen, switch to
  arrival median 283 ms (5 % 260, 95 % 304), **latency 263 ms, 1-sigma 16 ms** before the laptop's display
  delay is taken off: about 240 ms, sigma 25 ms. `--gpio` has not been run (no LED wired yet).
- **Where 112 ms of that went (found and removed on 2026-12-15).** OpenCV opened the decoder with one
  thread per core, and FFmpeg's frame-threaded H.265 decoder returns a picture only after three later ones
  have been handed in. Two readers on the same stream, the same pictures matched by hash (426 of 426): the
  four-thread reader got each picture 112 ms later (5 % 105, 95 % 120) than a one-thread reader. The capture
  now asks for one thread (`cameras.DECODER_THREADS`); the `flags;low_delay` capture option never reached
  the decoder, because OpenCV 4.10 gives those options to the demuxer only. That left
  240 - 112 = 128 ms.
- **Another 37 ms (2026-12-16).** FFmpeg's H.265 parser holds each picture until the next one starts;
  GStreamer passes it on at the last packet of the picture. Side by side on drone 1, the same pictures
  matched by their picture-to-picture changes (619): GStreamer 37.2 ms earlier (5 % 38.6, 95 % 34.2).
  `deploy/config.siyi_a8.yaml` therefore uses GStreamer. The sums give 128 - 37 = 91 ms, which the next
  measurement showed to be too low. What is left is mostly the camera's own delay. The stream has no B
  pictures (`has_b_frames=0`, I and P only), and the Pi 5's hardware H.265 decoder opens this stream (`ffmpeg -hwaccel drm`, 0.3 s of CPU for
  6 s of video against 1.9 s in software), but decode time is not where the delay is.
- **Measured with the light in the shipped configuration on 2026-12-16** (GStreamer, `buffer-mode=none`,
  `--screen --aim-view`, an external 60 Hz monitor, commands over Wi-Fi with about 5 % packet loss and some
  slow packets; no detector running): 300 of 300 switches seen, switch to arrival median 177 ms (5 % 136,
  95 % 218), **157 ms, 1-sigma 27 ms** with the monitor's delay in it. Less 10..40 ms for the monitor (an
  estimate, not measured) that is 117..147 ms, and the configuration carries the middle, **132 ms**. Why the
  sums gave 91 is not known: the two measurements disagree by about 40 ms, so 132 ms is an
  estimate, not a settled figure: **measured 157 ms less an assumed 25 ms for the monitor**. A lamp on a GPIO pin
  (`--gpio`) would remove the monitor and the Wi-Fi from the figure.

## Standalone preview and video out

For testing the AI app **without the swarm node**: the camera, the detector, the detections drawn on the
picture, and the picture sent out as video. Plan rows H1-H4 of
[docs/camera-integration-2026-12-16.md](docs/camera-integration-2026-12-16.md) §4. Built on the laptop with
fakes, then **run on drone 1 on 2026-12-15** (what was measured and what was not: the lists at the end).

```
python -m swarm_payload.preview --config deploy/config.siyi_a8.yaml               # until Ctrl-C
python -m swarm_payload.preview --config deploy/config.siyi_a8.yaml --seconds 60
python -m swarm_payload.preview --config deploy/config.siyi_a8.yaml --no-detector  # the camera's picture only
```

It needs no token and no node, publishes nothing, writes no status file and opens no listener. It prints one
line a second and a JSON summary at the end:

```
preview t=   3s cam 24.9 fps det 24.9 fps detections 13 drops 32 enc-restarts 0 | ms capture>det-in 0.1 detector 0.0 overlay 0.55 hand-off 0.052
```

- `cam` and `det`: frames read and frames the detector finished, per second. `detections`: boxes drawn in
  that second. `drops`: frames video out did not encode, in total (see below; with a camera faster than
  `video_out.fps` most of these are the rate cap, not a fault). `enc-restarts`: encoder processes replaced.
- Latency per frame, mean over the second, in ms: capture to the detector's input, the detector, the
  overlay, the hand-off to video out. **With an RTSP camera the capture time is the arrival minus the
  declared `latency_ms`, so `capture>det-in` contains that number, which is still a placeholder.** The
  summary gives `declared_latency_ms` beside it, and `queue_wait_ms` (arrival to detector input) is measured.
- Exit status: 0 after a run that showed frames; 3 when the camera never delivered a frame (after
  `--first-frame-timeout`, default 15 s), with one line on stderr saying why; 2 for a bad configuration;
  1 when a worker did not stop.

**What it reuses.** The service's own frame sources and detectors, `CameraStage` and `DetectorStage` (the
reopen and backoff rules), the frame queue, health counters and latency histograms. The detector stage runs
unchanged, with a counter where the Publisher is. Repeated from the service: the worker loop, and the three
checks that decide which detections are reported (valid box, mapped label, `reports.min_confidence`), so
the boxes drawn are the ones the service would report; the rest are counted (`detections_not_reported`).
A detector that is off, cannot open or fails still gives a picture, marked `NO DETECTOR`.

**The overlay** (`overlay.py`): each detection's box, class and confidence on the frame it was detected in;
red, blue and yellow target pads in their own colours; detections that are not reported are dimmed, with the
reason ("Which detections are reported"). The header line carries the frame number, its age when drawn and
its capture time in UTC on the Pi's clock (`cap 14:02:33.4Z`, since 2026-12-22; last, after any note, and the
longest realistic header fits whole from 640x480 up).
Its bar turns red with `NO DETECTOR` (no detector looked at this frame) or `STALE` (older than 1 s; when no
new frame comes the last one is sent again each second with its real age and the same capture time). A picture
frozen after it left the Pi (a dead encoder or link) cannot be marked: there the frame number stops counting. A
picture delayed after it left the Pi cannot be marked either; the capture time is what shows it, against the
ground's own clock (only as good as the two clocks: drone 1's Pi takes its time from the FC's GPS).

**Video out** (`videoout.py`, `video_out:` in the config, off by default):

```yaml
video_out:
  enabled: true
  sink: rtsp                     # rtsp | file | udp
  url: rtsp://127.0.0.1:8554/ai  # loopback only, no credentials
  # udp_target: 192.168.144.30:5600   # sink: udp: the one ground station (IPv4 unicast, port 1024..65535)
  # path: /var/tmp/ai.ts         # sink: file: an absolute .ts or .mp4 path (bench)
  width: 1280                    # 64..1920, even
  height: 720                    # 64..1080, even
  fps: 15                        # 5..30
  bitrate_kbps: 2000             # 300..6000
  overlay: true                  # false: the camera's picture as it came
  show_ignored: true             # false: detections that are not reported are not drawn at all
  max_file_mb: 512               # sink: file: a file stops at this size; at most 8 files a run
  # sink: udp, the sender (udpsend.py); the defaults are the measured HM30 rules
  udp_pace_factor: 1.5           # 1.1..4: datagrams paced at this multiple of bitrate_kbps
  udp_queue_ms: 250              # 50..2000, and >= 1.3 x 250 / udp_pace_factor (217 at 1.5): older video is dropped
  udp_burst_datagrams: 2         # 1..16: back to back at most
  udp_sndbuf_bytes: 0            # 0: twice the interface's unres_qlen_bytes (else 1 MiB); or 65536..16 MiB
  udp_probe_ms: 500              # 100..5000: one MPEG-TS null packet this often while the station is not resolved
```

- The encoder is an `ffmpeg` child process (software x264, `ultrafast`, `zerolatency`, a keyframe every
  second; the Pi 5 has no hardware H.264 encoder), at `nice 10`, fed raw frames on its stdin.
- **Video can never slow detection.** The hand-off is one slot: a frame not yet taken when the next comes
  is replaced and counted (`dropped`). A slow encoder shows fewer frames; a hung one (no byte accepted for
  5 s) is killed; one that exits or cannot start is restarted after 1, 2, 4 ... 30 s. `close` is bounded
  (5.5 s). Counters are in the summary under `video_out`.
- **`sink: udp`** sends MPEG-TS straight to one ground station, with no server on the Pi: the path used on
  drone 1 over the SIYI HM30. On the laptop: `ffplay -fflags nobuffer -flags low_delay -framedrop
  udp://192.168.144.30:5600` (about a second of decoder errors until the first key picture is normal).
  The HM30 loses bursts: 950 datagrams sent evenly at 2 and at 4 Mbit/s all arrived, the same 2 Mbit/s sent
  in bursts of 60 lost 17.5 %, and a viewer then never decoded a frame. So this sink paces its datagrams at
  1.5 x the video bitrate (two at most at once), uses a quarter-second rate buffer and repeats the stream
  headers with every key picture. After that: 2233 datagrams in 12 s, no continuity break.
- **The encoder never waits for the network** (`udpsend.py`, since 2026-12-22). ffmpeg writes MPEG-TS to its
  stdout; a thread of the app reads it always, cuts it into 1316-byte datagrams (7 whole TS packets), keeps at
  most `udp_queue_ms` of video (the oldest dropped first, and anything older than that never sent), paces it
  with a token bucket and sends on a non-blocking socket. Send errors (EAGAIN, ENOBUFS, EHOSTUNREACH,
  ENETUNREACH, ECONNREFUSED, EPERM, any other) drop that datagram and are counted per errno. While the kernel
  has no address for the station (no ARP answer; the entry is read again every 20 ms while video is sent, and
  the first EHOSTUNREACH holds at once) no video is handed to it, so at most 20 ms of video can wait in the
  kernel and arrive late when a station that went away comes back; a TS null packet every `udp_probe_ms` keeps
  the kernel asking, and when the station answers, video (at most `udp_queue_ms` old) leaves at once. x264
  starts with its rate buffer half full (`vbv-init=0.5`): with the default the first key picture was 70-74 kB,
  more than the encoder's whole buffer, and was cut at every start (measured 2026-12-22; now about 25-28 kB). Before this, ffmpeg's own `udp://` output blocked while the address was unresolved: with no
  ground station the encoder was killed and restarted about every 29 s (`-12`, then `-9` in the log), and a
  station that appeared mid-cycle could get up to ~20 s old video that looked live (measured on drone 1,
  2026-12-22). A restart now means the encoder itself died or hung.
- **The status** has `video_out.udp`: `receiver` (`reachable`: the next hop's address is known and the port
  has not refused; `not_resolved`: no ARP answer; `refused`: the station answered "port unreachable" within
  5 s, nothing listens; `blocked`: sends fail with EPERM, a firewall on this Pi, e.g. the unit without the
  `--video` address allowed; `unknown`: the neighbour table cannot be read, video is sent and held only 5 s
  after an EHOSTUNREACH), `sent`, `send_drops` per errno,
  `queue_drops`, `expired_drops`, `probes`, `max_send_age_ms`, `sndbuf_bytes` (what the kernel gave). The log
  has one `video-receiver` line per change of `receiver`, not a warning per cycle. `reachable` is not proof
  that a viewer watches (a host that discards datagrams silently looks the same).
- **The viewer for a demo** is `python3 tools/demo_video.py` on the ground laptop (`--fullscreen` for a
  projector; `--bind`, `--port`, `--stale-seconds`, `--title`). It listens on the port itself and feeds a
  window that shows each picture as it arrives (ffmpeg's SDL output: 0.25-0.5 s ahead of ffplay on the same
  live stream, 2026-12-16), so it knows when the stream stops: after 2 s of silence the picture is replaced
  by a red NO VIDEO card (a bare ffplay keeps the last frame on screen, which looks live), and the picture
  returns when the stream does. It refuses to start while another viewer holds the port. A window that ends by
  itself is opened again after a second (a crashed player); **stop it with Ctrl-C, or close the window twice
  within 5 s**. Checked on 2026-12-15 with a local test stream and the real ffplay: card 1.9 s after the
  stream stopped, picture 0.15 s after it returned, twice. The player studies only the first 32 kB of
  the stream: first picture 1.5 s after the stream starts (7.9 s before), then at most about 0.75 s from encoder to
  screen (measured on the laptop, 2026-12-16, the measuring itself included). The delay over the HM30 is not measured.
- The block is checked whenever it is written. The **service** (`python -m swarm_payload`) sends video the
  same way when the block is enabled (`deploy/install.sh --video`, drone 1 only:
  [Drone 1 and the others](#drone-1-the-demo-drone-and-the-others)); that path has run on a laptop with a
  fake sink only. The design's two-process shape (`design/video-output` branch) and `LOCKED` are not built.
- `camera.width` and `camera.height` must be the frames' real size (a frame of another size is counted
  in `bad_frames` and not sent); `video_out` scales to its own size.

**The RTSP server.** `deploy/mediamtx.swarm-payload.yml` and `deploy/swarm-payload-mediamtx.service` (neither
installed by `deploy/install.sh`; MediaMTX is not downloaded by anything here). RTSP only, one path `ai`,
published from loopback only, read from `192.168.144.0/24` only. It listens on every interface, port 8554
(one marked line in the file says why it is not bound to `192.168.144.50` alone); the unit's
`IPAddressAllow` lets in only loopback and `192.168.144.0/24`.

**The address plan** (the demo drone, as wired on drone 1 since 2026-12-15): the Pi, the camera and the HM30
air unit on one small Ethernet switch, everything in `192.168.144.0/24`.

| What | Address | Where |
|---|---|---|
| SIYI A8 mini | `192.168.144.25` (factory; this firmware cannot change it) | the switch |
| The Pi | `192.168.144.50` | built-in Ethernet port, to the switch |
| HM30 air / ground unit | `192.168.144.11` / `.12` | SIYI's own; the air unit on the switch |
| Ground laptop | `192.168.144.30` | the HM30 ground unit's Ethernet; receives `udp://192.168.144.30:5600` |

A USB Ethernet adapter for the HM30 (the first wiring) was dropped: with it attached the swarm radio lost
most of its packets and the Pi's supply dipped. swarm-orchestrator sets the addresses
(`deployment/pi-network.sh setup --switch`) and records the tests (`docs/operations/network-addresses.md`).
This repository does not set addresses or routes.

**Measured on drone 1, 2026-12-15** (Pi 5, Hailo-8, `targets_rgb_640`, the A8 at 1280x720 H.265, video out
1280x720 H.264 15 fps 2000 kbit/s to the laptop over the HM30, the node and the VIO running):

- 10 minutes: camera and detector 25 fps to the end, detector 12.5 ms a frame, overlay 2.4 ms, no encoder
  restart, clean exit; the swarm radio sent 3344 of 3344 packets.
- CPU: 26 % of the Pi in all (4 cores); the preview 50 % of one core, `ffmpeg` 19 %. 56..59 degrees C.
- **Power: the Pi must have a supply that holds 5 V under this load.** On the drone's BEC and cable the
  Hailo alone gave 6 under-voltage events in 5 minutes and the full chain switched the Pi off 3 times in 5
  runs; on a 3 A wall supply, none in 10 minutes. Recorded in swarm-orchestrator
  (`docs/operations/network-addresses.md`, P8). Not fixed on the drone yet.
- A sudden power loss left a just-copied config file full of NUL bytes: copy, then `sync`.
- Detection on a red sheet hanging over a chair, seen from the side: boxed in 38 of 672 frames at 51..56 %,
  and a small yellow label on the airframe boxed as "yellow" at 81..88 % throughout. Not a fair test of the
  model (not a flat target pad seen from above), but it shows the need for the tracker and the colour
  check (plan T3, T4).

**Not verified** (owner rule: say what is not proven):

- **MediaMTX and `sink: rtsp` have never run anywhere** (MediaMTX is not installed; the demo uses
  `sink: udp`). `ffmpeg` and `python3-hailort` 4.23.0-1 were installed on drone 1 by hand (the three Hailo
  packages are held); `deploy/host-setup.sh` now does this and has not run on a Pi.
- Only on drone 1, on the bench, with the Pi on a wall supply. Not in flight, not on battery for longer
  than a few minutes, not on drones 2-6.
- The Hailo driver logs 24 kernel warnings at each start (`find_vma` from `hailo_vdma_buffer_map`, driver
  4.23.0 on kernel 6.18.65). Nothing failed with them in these runs; not explained.
- `deploy/mediamtx.swarm-payload.yml` was written without a MediaMTX to load it (names as of MediaMTX 1.9
  and later; MediaMTX refuses a name it does not know, at start). The unit passed `systemd-analyze verify`
  on a laptop except for the missing binary; `/opt/mediamtx/mediamtx` is an assumed place.
- `deploy/config.siyi_a8.yaml`: the mount is the angle the gimbal is set to (-35 degrees, follow), not a measurement; the latency and its
  sigma are the ones measured with `--screen` (above); 25 fps measured while the camera's setting says 30;
  `transport: udp` is untested. As shipped its `video_out` is off: for a preview with video, run
  `python -m swarm_payload.provision video --config <a copy> --target 192.168.144.30:5600` on a copy.
- Not measured: glass-to-glass delay, the HM30 link at range or in flight.
- The preview is meant to be run by hand, outside the unit. It ignores the `gimbal:` section (it never
  points the gimbal: use `deploy/gimbal.sh`).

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

The demo (about 2026-12-18, not confirmed): 6 drones, coloured target pads, two drones per target pad; find, classify
by colour, lock and hover (scenario A), landing on the pads if the owner keeps it in (B); processed video with
boxes and LOCKED to the C2. Plan and order for all three repositories: swarm-orchestrator
`docs/roadmap/demo-landing-pads-plan.md` (branch `docs/status-2026-12-11`), items P1-P7. Nothing below has
run on hardware yet; simulation results count as "not proven".

| # | Next | Depends on | Proof needed | Status |
|---|---|---|---|---|
| P1 | Merge `fix/small-gaps-2026-12-09` (= `feat/landing-stream-client`, 41c93ff: bounded camera close, landing stream client, bench T2 tools) into `main` | review | - | partly merged (70d59f7, pull request #1): the landing stream client and the T2 tools (51976d5, 41c93ff) are not in `main`, only on `feat/landing-stream-client` and `fix/small-gaps-2026-12-09` (checked 2026-12-16) |
| P2 | Run on a drone's Pi: bench-pi T1, T3, T5-T9 beside the node and VIO; the 2-minute `camera_timing.source` check | the node's API v2 on that Pi (orchestrator demo base, backlog B179) | the tests' pass criteria; CPU and temperature in budget | not run |
| P3 | Real pads: `targets_rgb_640` (red, blue, yellow) on real coloured pads from search height and on the glide; per-colour range and false-colour rate; subjects mapped to the mission | P2, real pads | correct colour at the planned search height on recorded real frames, then in flight in shadow | not measured |
| P4 | LOCKED (`GET /api/v2/tasks/me`) and the overlay in a separate video process, file sink first (design: `docs/design/video-output.md` on branch `design/video-output`) | P2 | bench recording with LOCKED on the assigned target pad; report rate and latency unchanged with video on vs off | overlay and an encoder child process built; run on drone 1 in the standalone preview (2026-12-15); video from the service built the same day (laptop tests only, not run on a drone); LOCKED not built |
| P5 | SIYI HM30 sink (RTSP on the SIYI interface only) and the C2 video panel | P4, the HM30 fitted (band not verified) | live at the C2; swarm-radio loss unchanged with video on | not started |
| P6 | (B) Landing stream client on hardware | orchestrator B81 re-port | one landing on a real pad | client built (P1 branch, not merged), no hardware. The standoff (A) has its own client since 2026-12-16 ("Guidance stream"); a drone takes one stream, so the two must become one before B |
| P7 | After the demo: bench T2 (LED readout), frame recorder, `target_sighting.v1` (owner decision) | - | - | later |

## Plans and backlog

- [docs/camera-guide.md](docs/camera-guide.md): **the forward camera's set-up and calibration guide** (the procedure).
- [docs/backlog.md](docs/backlog.md): open work for this repository.
- [docs/camera-integration-2026-12-16.md](docs/camera-integration-2026-12-16.md): the front camera plan of 2026-12-14 (Marios's features, the SIYI A8 mini); dated, kept for its reasons.
- [models/MODELS.md](models/MODELS.md): the models used, with their checksums (the files are not in git).
