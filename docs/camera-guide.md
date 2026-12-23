# Forward camera (SIYI A8 mini): set-up and calibration guide

This is the one guide for a drone's **forward camera**: the SIYI A8 mini gimbal camera that the AI app
(swarm-payload, on the Hailo-8) uses to find target pads. It takes a technician from a camera in a box to a drone
that is ready to fly, in order.

- The **downward (VIO) camera** has its own guide: swarm-vio `docs/calibration.md`. Nothing of it is repeated here.
- The **per-drone checklist across both cameras**, the record sheet and the state of each drone are in
  swarm-orchestrator `docs/operations/camera-checklist.md`.
- Why the settings are what they are (design, measurements, evidence) is in this repository's `README.md`. This
  guide only says what to do.

**Words used here.** A **target pad** is a coloured sheet on the ground that the AI detects. A **home pad** is where
a drone takes off and lands. *Pi*: the drone's Raspberry Pi 5. *Node*: the swarm-orchestrator software on the Pi
(`swarm-orchestrator@N`, N is the drone's number). *Gimbal*: the motorised head that holds the camera. *Follow
mode*: the gimbal keeps the camera's tilt against the horizon and turns with the drone's nose. *Lens calibration*
(intrinsics): the numbers that turn a pixel into an angle (`fx fy cx cy` and the distortion).

**How sure each number is.** Every pass criterion says where it comes from: **measured** (with the date and the
drone), **derived** (worked out from measured numbers), or **assumed** (not measured; a reasonable value). Most
measurements exist for **drone 1 only**. On another drone they are *assumed from drone 1* until that drone's own
record says otherwise.

**Safety.** Propellers off and the drone disarmed for everything in this guide. Nothing here writes to the flight
controller (FC). Changing a drone's installed configuration is the owner's decision.

Contents: [1 What you need](#1-what-you-need) · [2 Checklist](#2-checklist-one-drone) ·
[3 When to redo what](#3-when-to-redo-what) · [4 Once per camera model](#4-once-per-camera-model) ·
[5 Once per drone](#5-once-per-drone-in-this-order) · [6 Before every flight day](#6-before-every-flight-day) ·
[7 In the next release](#7-in-the-next-release-not-in-this-one) · [8 Never measured](#8-what-was-never-measured)

---

## 1. What you need

| What | Detail |
|---|---|
| The drone | A8 mini mounted and powered; Pi 5 with the Hailo-8; propellers off |
| Power | A bench supply or a fully charged battery (section 5.1) |
| Node installed | swarm-orchestrator installed on the Pi (swarm-orchestrator `docs/operations/setup-a-drone.md`) |
| This repository on the Pi | A checkout or copy, e.g. `~/swarm-payload`. Commands below run from it |
| The model folder | `targets_rgb_640` (`best.hef`, `metadata.yaml`, `nms_config.json`); checksums in `models/MODELS.md` |
| A laptop | On the drone's network (hotspot: `pi@drone-N.local`; cable: `pi@192.168.10.(100+N)`) |
| For the lens (5.5) | The AprilGrid board (A1, 6 x 6 tags of 60 mm; the print is in swarm-vio `docs/aprilgrid-kalibr--6x6-60mm-calibtools/`), calipers, a copy of swarm-vio on the Pi |
| For the pitch offset (5.8) | A table, tape, a tape measure, the scripts in swarm-orchestrator `docs/operations/field-onboarding/gimbal-offset/` |
| For the stream delay (4.2) | A laptop or monitor the camera can see, `tools/latency_screen.py` |
| For the detection test (6) | A real target pad, 10 to 20 m of open ground |

Addresses (every drone): the A8 is `192.168.144.25` (factory address; firmware 0.3.7 cannot change it). The Pi is
`192.168.144.51` on a drone with only the camera, and `192.168.144.50` on drone 1, where the camera, the Pi and the
HM30 video unit share an Ethernet switch. The ground laptop behind the HM30 is `192.168.144.30`.

On the Pi the app's Python is `/opt/swarm-payload/venv/bin/python` once installed (5.3). The operator tools
(`siyi_cli`, `latency`, `preview`) run with it:
`/opt/swarm-payload/venv/bin/python -m swarm_payload.siyi_cli probe`. `deploy/gimbal.sh` runs the checkout's own
code with the system `python3`.

---

## 2. Checklist (one drone)

Print this page per drone. Do the rows in order. "Stored in" says where the result lives; write the value, the
date and your name in the drone's record (swarm-orchestrator `docs/operations/camera-checklist.md`).

### Once per camera model (done for the A8 mini on drone 1; check, do not repeat)

| ☐ | Step | Time | Pass | Stored in |
|---|---|---|---|---|
| ☐ | 4.1 Stream settings | 5 min | `probe` shows H.265, 1280 x 720 | `camera.rtsp`, `camera.width/height/fps` |
| ☐ | 4.2 Stream delay (white flashing screen test) | 30 min | 80 % of the switches seen; a median and sigma printed | `camera.rtsp.latency_ms`, `latency_sigma_ms`, `stream_clock_sigma_ms` |
| ☐ | 4.3 Detector model | 5 min | `model` line `ok` in `install.sh status` | `detector.hailo.hef`, `hef_sha256` |
| ☐ | 4.4 Identity (colour) calibration | 1 h, laptop | the tool prints a `camera.identity` block | `camera.identity` |
| ☐ | 4.5 Blind-camera thresholds | check only | defaults unchanged | `camera.blind` (defaults) |

### Once per drone

| ☐ | Step | Time | Pass | Stored in |
|---|---|---|---|---|
| ☐ | 5.1 Power | 10 min | `throttled=0x0`; the A8 answers 300 pings | record sheet |
| ☐ | 5.2 Network and Ethernet link | 10 min | the A8 answers at `192.168.144.25` | NetworkManager profile `swarm-eth0` |
| ☐ | 5.3 Install the app and the model | 20 min | installer ends without an error | `/etc/swarm-payload/config.yaml` |
| ☐ | 5.4 Camera answers (SDK) | 2 min | `probe` exit 0, hardware id starts `73` | record sheet (firmware) |
| ☐ | 5.5 Lens calibration | 20 min | verdict `pass`, RMS 0.5 px or less | node config `cameras[front].intrinsics`, `calibration` |
| ☐ | 5.6 Camera declared in the node; app and node agree | 15 min | no `camera-*` reason in the app's status | node config `cameras[front]`; `camera.mount`, `gimbal` here |
| ☐ | 5.7 Gimbal mode and pitch | 5 min | `gimbal.state: confirmed`, mode follow, pitch within 2 degrees | `gimbal.mode`, `gimbal.pitch_deg` |
| ☐ | 5.8 Pitch offset (pointing check on measured floor marks) | 15 min | repeats agree within 0.2 degree | node config `cameras[front].mount.pitch_offset_deg` |
| ☐ | 5.9 Tilt follows the height | 5 min | status `tilt` not `held`, no `camera-tilt-mismatch` | node `mount.tilt`; `gimbal.tilt` here |
| ☐ | 5.10 Airframe in view (legs) | 10 min | no box on the drone's own parts | tape on the leg, or `reports.airframe_mask` |
| ☐ | 5.11 Report settings | 5 min | values as decided for the drone | `reports` |
| ☐ | 5.12 Guidance stream and ground gate on | 2 min | no `guidance:*` reason | `guidance.enabled`, `guidance.ground_gate` |
| ☐ | 5.13 Recorder | 5 min | `WAITING` on the ground | `swarm-camera-recorder.service` |
| ☐ | 5.14 Video to the ground (drone 1 only) | 10 min | picture with boxes on the ground laptop | `video_out` |
| ☐ | 5.15 Final check and start | 5 min | every line `ok`; `ready: true` | status file |

### Before every flight day

| ☐ | Step | Time | Pass |
|---|---|---|---|
| ☐ | 6.1 Power and link | 6 min | as 5.1 and 5.2 |
| ☐ | 6.2 Camera answers | 1 min | as 5.4 |
| ☐ | 6.3 App status | 1 min | every line `ok` |
| ☐ | 6.4 Gimbal | 1 min | mode follow, the configured pitch |
| ☐ | 6.5 A real target pad is detected | 5 min | its colour, steadily; no box on the airframe |
| ☐ | 6.6 Recorder | 1 min | `WAITING` |
| ☐ | 6.7 Video (drone 1) | 2 min | picture on the ground laptop |

---

## 3. When to redo what

| What changed | Redo |
|---|---|
| Camera replaced (another A8 unit) | 5.4, 5.5, 5.6, 5.8, 5.10 |
| Camera remounted or moved on the airframe | 5.8, 5.10; the node's `offset_m` (5.6) |
| Zoom, stream resolution or in-camera picture correction changed | 5.5, then 4.2, 4.4, 5.10 (the mask's pixels) |
| Stream codec, transport, decoder (`transport_api`) or frame rate changed | 4.2 |
| Camera firmware updated | 4.1, 4.2, 5.4, 5.7 |
| Gimbal mode or pitch changed | 5.6 (three places), 5.7, 5.8 at the new pitch, 5.9 |
| Landing legs or anything in the camera's view changed | 5.10 |
| Another detector model | 4.3; check 5.11 (`min_confidence`), 4.4 |
| Another camera model (not an A8 mini) | all of section 4, then section 5 |
| Pi, switch or cabling changed | 5.1, 5.2 |
| Node reinstalled with `--reconfigure` | 5.6 (the camera declaration is replaced by the bundle's) |
| After a crash or a hard landing | 5.4, 5.7, 5.8, 5.10; 5.5 if the lens was hit |

The lens calibration (5.5) comes **before** the pitch offset (5.8): the offset is computed with the lens numbers.
The declaration (5.6) comes before the gimbal check (5.7): the app refuses to publish while the node's declaration
and its own settings differ.

---

## 4. Once per camera model

These were done for the SIYI A8 mini on drone 1. Their results are in the template `deploy/config.siyi_a8.yaml`,
which the installer copies to every drone. For another A8 unit they are **assumed from drone 1**. Do them again
only for the reasons in section 3.

### 4.1 Stream settings

**Purpose.** The app must read the stream the camera really sends.

**Do** (Pi; the app stopped or running, this only reads):

```
/opt/swarm-payload/venv/bin/python -m swarm_payload.siyi_cli probe
```

**Expect.** Firmware versions, the hardware id, the gimbal mode and the main stream's configuration.

**Pass.** Main stream H.265, 1280 x 720. Origin: measured on drone 1, 2026-12-15 (firmware 0.3.7, gimbal 0.4.10;
about 1570 kbit/s). The stream's address is `rtsp://192.168.144.25:8554/main.264` (measured; `/video1` answers 404).

**Stored in.** `camera.rtsp.url`, `codec: h265`, `transport: tcp`, `transport_api: gstreamer`, `camera.width: 1280`,
`camera.height: 720`, `camera.fps: 25`.

**Honest notes.** The camera's own setting reports 30 frames a second; 25 were measured when the stream was read.
Which it is has not been settled. `transport: udp` is untested. Zoom must stay at 1x: zoom changes the lens
numbers (5.5).

**If it fails.** No answer: section 5.2. Another resolution or codec: do not edit the config to match; find out
who changed the camera, then redo 5.5 and 4.2 for the new picture.

### 4.2 Stream delay: the white flashing screen test

**Purpose.** A frame reaches the app some time after the camera took it. The app subtracts that delay to know
*when* the frame was taken, so that the node pairs it with the right drone position. This test measures the delay.

**The method.** A window on a screen turns white and black at random moments. The camera looks at it. The tool
times each switch to the first frame that shows it. It is called the **white flashing screen test**.

**Do.** Stop the app first (it holds the stream): `sudo systemctl stop swarm-payload`.

On the laptop (from this repository):

```
python3 tools/latency_screen.py --bind <laptop IP> --port 5700
```

On the Pi:

```
/opt/swarm-payload/venv/bin/python -m swarm_payload.latency \
    --config /etc/swarm-payload/config.yaml --screen <laptop IP>:5700 --aim-view 120 --json
```

`--aim-view 120` shows the camera's live picture in the window for up to 120 s. Turn the camera or the screen
until the window says `AIM GOOD`; the measurement then starts by itself (200 switches, about 4 minutes).
To check the aim only: add `--aim-only --snapshot /tmp/aim.jpg` and look at the picture.

Afterwards: `sudo systemctl start swarm-payload`.

**Expect.** One line `light found at ..., contrast ...: good`, then the result: the latency in ms and its 1-sigma.

**Pass.** At least 80 % of the switches seen (the tool refuses below that). Origin of the limit: the tool's own
rule. The number itself has no pass limit; the node accepts a `target_servo` lock with frames up to 200 ms old and
a capture sigma up to 25 ms (swarm-orchestrator `docs/api/guidance-stream.md`).

**The value in use: 132 ms, sigma 25 ms.** Measured on drone 1 on 2026-12-16 with this test (300 of 300 switches
seen, GStreamer, external 60 Hz monitor): 157 ms, sigma 27 ms, **with the monitor's own delay in it**. The monitor's
delay was not measured; 10 to 40 ms was assumed and 25 ms taken off: 132 ms. So 132 is measured less an assumed
correction. Every other A8 uses it as *assumed from drone 1*.

**Stored in.** `camera.rtsp.latency_ms: 132`, `latency_sigma_ms: 25`. `stream_clock_sigma_ms: 15` is the sigma sent
when the frame is timed by the stream's own clock; it stands for the uncertainty of the 132 itself (assumed; do
not lower it without a better measurement).

**If it fails.** `no light found`: aim again (`--aim-only`). Fewer than 80 % seen: darken the room, enlarge the
window (`--size WxH+X+Y`), check the network between Pi and laptop. A result far from 132 ms: do not change the
config on your own; record it and tell the owner.

**Honest notes.** A second route to the number (adding up measured savings) gave 91 ms; why the two differ by about
40 ms is not known. The tool can also switch a lamp on a GPIO pin (`--gpio N`), which would remove the monitor from
the figure; that has never been run.

### 4.3 Detector model

**Purpose.** The Hailo-8 must run the team's model, and exactly that file.

**Do.** Give the installer the model folder (5.3). Check: `sudo deploy/install.sh status`, lines `hailo` and `model`.

**Pass.** `hailo ok` (`/dev/hailo0` exists) and `model ok` (the file has the pinned checksum). Origin: the checksum
in `models/MODELS.md`.

**Stored in.** `detector.hailo.hef: /opt/swarm-payload/models/targets_rgb_640/best.hef`,
`detector.hailo.hef_sha256: c5e4e926...ac50e662`.

**If it fails.** `model FAIL`: the wrong file; copy the right folder and compare `sha256sum` with `models/MODELS.md`.
`hailo FAIL`: the Hailo driver (Raspberry Pi's AI Kit instructions) or its power (5.1). The stock model that finds
people (`yolov8s_h8.hef`) is refused on purpose.

### 4.4 Identity (colour) calibration

**Purpose.** When the app loses its target pad for a moment, it must take back the same one and not another object.
It compares colour and, for large boxes, grey structure. Where structure helps depends on the camera's resolution
and compression, so the thresholds are a camera setting.

**Do** (laptop; needs recordings of flights with this camera over a target pad):

```
python tools/identity_calibrate.py REC1.mkv REC2.mkv --colour red --other green --save evidence.json
```

Then paste the printed `camera.identity` block under `camera:` in the camera's config, and run `python -m pytest`.
Bad-end run: add `--jitter 0.1 --hue-drift 11.5`.

**Pass.** The tool prints the block and a table of false acceptance and recall per lock. There is no single pass
number; the owner reads the table. Origin of the values in use: measured on drone 1's recordings of 2026-12-08
(four locks), with the tool on 2026-12-18.

**Stored in.** `camera.identity` (`size_boundary_px`, `try_penalties`, `veto`, `hue_tolerance`, `source`).

**Honest notes.** Measured for **red** only, on one drone. Blue, yellow and green target pads were never locked in
the data: their thresholds are *assumed equal to red's*. The colour check cannot tell two target pads of the same
colour apart.

**If it fails.** Too few frames with a compact blob of the colour: use other recordings. Do not copy another
camera model's block.

### 4.5 Blind-camera thresholds

**Purpose.** When the stream breaks, the decoder fills frames with flat grey. The app must notice and say nothing
for those frames, instead of reporting "nothing seen".

**Do.** Nothing: it is on by default (`camera.blind.enabled: true`). To test thresholds on recordings (laptop):
`python tools/blind_scan.py REC*.mkv`.

**Pass.** The defaults flag exactly the 51 broken frames of drone 1's flight 3 (2026-12-18) and none of 55,498
others. Origin: measured, one event on one drone.

**Stored in.** `camera.blind` (code defaults; the template does not set it).

**Honest notes.** Not run on the Pi (cost per frame measured on a laptop only). One event is the whole evidence.

---

## 5. Once per drone, in this order

### 5.1 Power

**Purpose.** The Hailo-8 and the camera pull the Pi's 5 V down on a weak supply; the Pi then throttles or switches
off.

**Do** (laptop):

```
ssh pi@drone-N.local 'vcgencmd get_throttled; uptime'
ssh pi@drone-N.local 'ping -c 300 192.168.144.25 | tail -2'
```

**Pass.** `throttled=0x0` and 0 % packet loss over the 300 pings (5 minutes). Origin: measured on drone 1,
2026-12-15: on the drone's own regulator the Hailo alone gave 6 under-voltage events in 5 minutes and the full
chain switched the Pi off 3 times in 5 runs; on a 3 A wall supply, none in 10 minutes.

**Stored in.** The record sheet (which supply, the result).

**If it fails.** Change the battery or the supply; check the regulator and the connectors. Nothing else in this
guide means anything until this passes.

### 5.2 Network and Ethernet link

**Purpose.** The camera takes the Pi's only Ethernet port. The Pi needs an address on the camera's network.

**Do** (Pi, from the swarm-orchestrator bundle or checkout; this is the node repository's script):

```
sudo deployment/pi-network.sh setup --sysid N            # a drone with only the camera
sudo deployment/pi-network.sh setup --sysid N --switch   # drone 1: camera, Pi and HM30 on a switch
sudo deployment/pi-network.sh status
ping -c 5 192.168.144.25
```

**Pass.** The camera answers every ping. Origin: the camera's factory address, measured on drone 1 (2026-12-15).

**Stored in.** NetworkManager profile `swarm-eth0` on the Pi. Reasons and the address plan: swarm-orchestrator
`docs/operations/network-addresses.md`.

**If it fails.** On the Pi: `ip -br addr; ip neigh show 192.168.144.25; ethtool eth0`. Then plug the camera
straight into the Pi, then through the switch again. Check the camera has power (a jammed gimbal head after
transport also stops it: free the head by hand with the power off).

### 5.3 Install the app and the model

**Purpose.** Puts the app, its configuration for this camera and the model on the Pi.

**Do** (Pi, from this repository; the Pi needs the package archive for `--apply`):

```
deploy/host-setup.sh                    # lists what is missing; changes nothing   (drone 1: add --video)
sudo deploy/host-setup.sh --apply       # installs it                              (drone 1: add --video)
sudo deploy/install.sh --camera siyi-a8 --model /path/to/targets_rgb_640
#   drone 1 only: add  --video 192.168.144.30:5600
```

Then the app's token (the node knows the app by it). On the Pi, as the node's user:

```
python -m swarm.api.clients --file /opt/swarm-orchestrator/secrets/api-clients.yaml add --id payload --scope app
```

It prints the token once. Put it in `/etc/swarm-payload/token`, restart the node (never with the drone armed), and
run `sudo deploy/install.sh` again (it sets the file's owner and mode).

**Expect.** The installer prints a summary. It writes `/etc/swarm-payload/config.yaml` from
`deploy/config.siyi_a8.yaml` only when the Pi has none.

**Pass.** No error. Origin: the installer's own checks.

**Stored in.** `/etc/swarm-payload/config.yaml`, `/etc/swarm-payload/token`, `/opt/swarm-payload/`.

**If it fails.** The message says what is missing. An older configuration on the Pi is **kept**: compare it with
the template, and replace it only with the owner's yes (`--replace-config`; the old file stays beside it as
`config.yaml.before-<UTC time>`).

### 5.4 Camera answers (SDK)

**Purpose.** Proves the Pi can talk to the camera's control port (the SDK, UDP 37260), and records the firmware.

**Do** (Pi):

```
/opt/swarm-payload/venv/bin/python -m swarm_payload.siyi_cli probe --json
```

**Pass.** Exit status 0; hardware id starts with `73` (the A8 mini). Origin: measured on drone 1 (`7302254020`).

**Stored in.** The record sheet: camera and gimbal firmware versions.

**If it fails.** Exit 1 with a one-line reason: back to 5.2.

### 5.5 Lens calibration

**Purpose.** Measures this camera's lens (`fx fy cx cy` and the distortion) so that a pixel becomes the right
angle. Each A8 needs its own. The result is valid only for the picture it was made with: 1280 x 720, zoom 1x.

**The tool is swarm-vio's.** The calibration page and its recorder are part of the swarm-vio repository
(`deploy/calibrate-a8.sh`, `deploy/calibrate-rtsp.sh`, `swarm-vio-calib rtsp-record`). You need a copy of
swarm-vio on the Pi; it does not have to be installed, and the installed VIO is not touched. The tool's own
limits and options: swarm-vio `docs/rtsp-camera-calibration-tool.md`.

**Prepare.** The AprilGrid board, flat on a rigid backing. Measure one tag's black square with calipers, in metres
(for example `0.0601`). Even light, no glare on the board.

**Do** (Pi, in the copy of swarm-vio, over ssh from the laptop):

```
cd ~/swarm-vio           # wherever the copy is
deploy/calibrate-a8.sh 0.0601        # your measured tag size
```

It pauses the AI app (which reads the same camera), sets the camera level, starts the recorder and the page, and
prints an address (port 8091). Open it on the laptop. **Move the board, not the drone**: into every corner and
edge of the picture, at about 0.5, 0.8 and 1.2 m, tilted 30 to 40 degrees each way, still for a second in each
pose. Follow the page's big instruction until it says **Done**. Press Enter (the recording stops), read the
**Report** tab, press Enter again: the numbers are printed and saved under `~/a8-calibration/`.

**Expect.** A JSON result with `fx_px fy_px cx_px cy_px`, `distortion` (`k1 k2 p1 p2 0`), `rms_px`, `views_used`,
`verdict`.

**Pass.** `verdict: pass`: at least 20 views, all four corners covered, reprojection RMS 0.5 px or less (the page
warns up to 1.0 and fails above). Origin: the page's thresholds, which were set for the downward camera and are
*assumed* to suit the A8. Drone 1, 2026-12-16: 35 views, RMS 0.49 px, pass.

**Stored in.** The **node's** camera declaration, not this app's file (`camera.intrinsics.source: node`: the app
reads the lens from the node). In the fleet bundle's `cameras/node-N.yaml`:

```yaml
cameras:
  - id: front
    intrinsics:
      width_px: 1280
      height_px: 720
      hfov_deg: 83.86          # 2 * atan(width / (2 * fx)), in degrees
      vfov_deg: 53.63          # 2 * atan(height / (2 * fy))
      fx_px: 712.551           # drone 1's values, as an example: use this camera's own
      fy_px: 712.273
      cx_px: 639.427
      cy_px: 369.457
      distortion: [-0.117291, 0.084593, -0.000083, 0.001275, 0]
    calibration:
      date: '2026-12-16'
      method: swarm-vio calibration page, AprilGrid 6x6 60 mm
      rms_px: 0.49
      images: 35
      camera_model: SIYI A8 mini
```

Check and apply it with the node's tools (swarm-orchestrator `docs/operations/camera-setup.md` sections 6 and 8):

```
python -m swarm.deployment.camera check --fleet bundle/cameras/fleet.yaml --drone bundle/cameras/node-N.yaml --print
sudo deployment/install.sh camera --bundle ~/bundle        # on the Pi, the drone disarmed
```

**If it fails.** `warn`: read `reasons` on the Report tab. `fail`: record again (usual causes: a board that is not
flat, blur, corners not covered). If a sharp picture is always called blurred, see the tool's notes.

**Honest notes.** The script ends by pointing the camera with `~/gimbal 40` (fixed to the airframe, 40 degrees
down) **when the AI app was not running before**. That is the old set-up. So run it with the app running (the
app then points the camera itself when it starts again), or afterwards run `sudo systemctl start swarm-payload` or
`deploy/gimbal.sh follow 35`. Whether the A8 corrects distortion or crops inside the camera is not known.

### 5.6 The camera is declared in the node, and the app agrees

**Purpose.** The node turns the app's angles into directions on the ground with **its own** description of the
camera. The app compares that description with its own settings and publishes nothing while they differ. A wrong
declaration gives wrong positions with no error anywhere, so this check matters most.

**What must agree** (three places):

| What | Node: `cameras[front]` in `/opt/swarm-orchestrator/config/node-N.yaml` | App: `/etc/swarm-payload/config.yaml` |
|---|---|---|
| Camera id | `id: front` | `camera.camera_id: front` |
| Pitch | `mount.pitch_deg: -35` | `camera.mount.pitch_deg: -35` (within `tolerance_deg` 1.0) and `gimbal.pitch_deg: -35` (within 5) |
| Roll, yaw | `mount.roll_deg: 0`, `mount.yaw_deg: 0` | `camera.mount.roll_deg: 0`, `yaw_deg: 0` |
| How the gimbal holds it | `mount.stabilised: pitch_roll` | `gimbal.mode: follow` |
| Tilt follows the height | `mount.tilt` (on unless `dynamic: false`); limits `min_deg` 30, `max_deg` 55 | `gimbal.tilt.min_pitch_deg: -55`, `max_pitch_deg: -30` |
| Picture size | `intrinsics.width_px: 1280`, `height_px: 720` | `camera.width: 1280`, `camera.height: 720` |
| Lens | `intrinsics` (5.5) | `camera.intrinsics.source: node` |

The node's side (the full declaration with `pitch_offset_deg`, `follow_yaw` and `ray_gate`, how to write and apply
it) is in swarm-orchestrator `docs/operations/camera-checklist.md` and `docs/operations/camera-setup.md`.

**Do** (Pi):

```
grep -n -A14 '^cameras' /opt/swarm-orchestrator/config/node-N.yaml
grep -n -A6 'mount:' /etc/swarm-payload/config.yaml; grep -n -A3 '^gimbal:' /etc/swarm-payload/config.yaml
sudo systemctl restart swarm-payload; sleep 20; sudo cat /run/swarm-payload/status.json
```

**Pass.** `reasons` in the status has none of `camera-not-declared`, `camera-mount-mismatch`,
`camera-stabilisation-mismatch`, `camera-tilt-mismatch`. Origin: the app's own checks (`watcher.py`).

**The -35 degrees.** Owner's decision of 2026-12-18; drone 1 flew flights 2 and 3 of 2026-12-18 with it.

**If it fails.** Each reason names what differs. Change the three places together, with the drone disarmed, then
restart the node and the app. `follow` needs `stabilised: pitch_roll`; `fpv` needs no `stabilised`; `lock` cannot
be declared and publishes nothing.

### 5.7 Gimbal mode and pitch

**Purpose.** The app sets the gimbal's mode and pitch at start and re-checks them. This confirms it really did.

**Do** (Pi, the app running):

```
deploy/gimbal.sh status
sudo cat /run/swarm-payload/status.json
```

Tilt the drone by hand a few degrees nose down and read `deploy/gimbal.sh status` again.

**Expect.** Mode 1 (follow). Pitch near -35. In the status file, `gimbal.state: confirmed`.

**Pass.** Mode follow; pitch read back within 2 degrees of the configured one (`gimbal.tolerance_deg`); the pitch
stays when the drone is tilted (the gimbal holds the horizon). Origin: the tolerance is the app's default; the
gimbal held within 0.35 degree when drone 1's tail was raised (measured, 2026-12-17, standing still).

**Stored in.** `gimbal.mode: follow`, `gimbal.pitch_deg: -35`.

**If it fails.** `starting:gimbal` or `gimbal` in `reasons`: the camera does not answer (5.2, 5.4) or another
controller moves it. The flight controller must have no mount driver (`MNT1_TYPE` 0). `deploy/gimbal.sh follow 35`
sets it by hand for a test; the app puts its own setting back at its next re-check.

**Honest notes.** `gimbal.angle_check` works in fpv only. Whether the camera keeps its mode over its own power
cycle is not known; the app points it again whenever the stream had to be reopened.

### 5.8 Pitch offset: the pointing check on measured floor marks

**Purpose.** The camera does not look exactly where the gimbal says. The node must know the difference, or the
standoff flies too high or too low (in the simulator an undeclared 3 degree error moved the hover by 4 to 7 m).
This measures the camera's true pitch against marks on the floor at measured distances.

**Needs.** The lens numbers of 5.5. Follow mode (5.7).

**Do.** Drone on a table, lens at the table's edge. Three tape marks on the floor in a line straight ahead, at
0.80, 1.40 and 2.00 m from the point under the lens. Measure the lens height above the floor to 1 cm. Then follow
swarm-orchestrator `docs/operations/field-onboarding/gimbal-offset/README.md`: its scripts ask for 30, 40 and 45
degrees down twice each, take a picture, find the marks and solve the tilt. Wait about 5 s of video before each
picture.

**Expect.** The real angle for each asked angle, twice.

**Pass.** The two repeats agree within 0.2 degree, and the offset changes by no more than 1 degree across the
angles. Origin: the 0.2 is *assumed* (drone 1's repeats agreed within 0.1 degree, measured 2026-12-17); the
1 degree rule is from the tilt design note (swarm-orchestrator `docs/design/camera-dynamic-tilt.md` section 9).

**Stored in.** Node config `cameras[front].mount.pitch_offset_deg` = -(real angle down) - `pitch_deg`. A camera
that looks 1 degree lower than asked gets `-1.0`. Drone 1: `-1.0` (measured 0.7 at 30, 0.9 at 40, 1.0 at 45).

**If it fails.** Repeats that disagree: the picture was taken too early, or the drone moved. 1 cm of lens height
is about 0.2 degree: measure the height again.

**Honest notes.** Measured standing still only. Drone 1's flights suggested larger errors (up to 5 degrees) that
this does not explain. A **yaw offset** (the camera looking left or right of the nose) has **no measurement
procedure for the A8** and was never measured; the node declares `yaw_deg: 0`. The node's general mount check
(swarm-orchestrator `docs/operations/camera-setup.md` section 9) has not been run with a gimbal in follow mode.

### 5.9 The tilt follows the height

**Purpose.** In follow mode the node asks for a steeper tilt as the drone flies higher, so that the camera looks
the same distance ahead. The app moves the gimbal and states the pitch it read back with every sighting.

**Do** (Pi, app and node running): `sudo cat /run/swarm-payload/status.json` and read `tilt`.

**Pass.** No `camera-tilt-mismatch` and no `tilt:out-of-range` in `reasons`. Origin: the app's checks.

**Stored in.** Node: `cameras[front].mount.tilt` (`look_ahead_m`, default 30; drone 1 flew `43`; `min_deg` 30,
`max_deg` 55). App: `gimbal.tilt.min_pitch_deg: -55`, `max_pitch_deg: -30`, `poll_s: 1`. The two ranges must
cover each other. `-55` because drone 1's landing leg is in the picture at -60 (measured on drone 1; *assumed* for
other airframes).

**If it fails.** `tilt.held: node-static`: the node declares no tilt (`dynamic: false` or an older node); the
gimbal then stays at `gimbal.pitch_deg`, which is not a fault. `camera-tilt-mismatch`: the two ranges differ.

**Honest notes.** On the ground the tilt does not move (the node applies the rule above 5 m only), so the bench
cannot show a move. Drone 1's flights of 2026-12-18 show the node's `apps.camera_tilt` events; the bench list of
the design note (true pitch at -30, -45, -55) has no recorded result.

### 5.10 The airframe in the camera's view

**Purpose.** A camera tilted down sees the drone's own legs. Drone 1's left leg has a red band; the model called
it `red` at up to 93 % and the node turned it into bearings far from any target pad.

**Do.** Look at the camera's picture with the gimbal at -35 and at -55 (`deploy/gimbal.sh follow 55`, then back:
`deploy/gimbal.sh follow 35`). Lean the drone by hand. Note what of the airframe enters the picture.

Preferred fix: **cover any coloured part with matt black tape** (hardware; nothing to configure).

Only for a drone that cannot be taped: measure where its parts appear, from a recording and its detection log
(`python -m swarm_payload.replay --config CONFIG LOG.jsonl`), and set:

```yaml
reports:
  airframe_mask:
    - rect: [0.0, 0.63, 0.19, 1.0]   # drone 1's values: do not copy to another airframe
    - rect: [0.92, 0.90, 1.0, 1.0]
```

**Pass.** With a target pad out of view, no box sits on the airframe in the detection log (section 6.5).
Origin of drone 1's rects: measured on its recordings of 2026-12-18 (87 boxes of the leg, about 25 px of margin).

**Stored in.** `reports.airframe_mask` (default: none; the template has drone 1's rects commented out).

**Honest notes.** A mask is a position; in follow mode the leg moves with the drone's lean, and a real target pad
at the border sits in the same place. Drone 1's mask costs real sightings (276 boxes of other things in four
logs). The node has its own, separate zones (`ray_gate.airframe_zones_px`); drone 1's node zone and this mask
are not the same area (they overlap; open question in swarm-orchestrator `docs/operations/camera-checklist.md`).

### 5.11 Report settings

**Purpose.** Decides which detections become reports to the swarm.

**Do.** Read `reports:` in `/etc/swarm-payload/config.yaml`.

| Key | Template | What it does | Origin |
|---|---|---|---|
| `subjects` | `red`, `blue`, `yellow` | model label to the mission's subject id; must be the ids the mission names | the mission |
| `min_confidence` | `0.5` | boxes below it are not reported | measured, drone 1, 2026-12-18: the 1.5 m red sheet scores 0.62 to 0.92 within 45 m and 0.30 to 0.41 at 80 m |
| `ttl_s` | `60` | how long the swarm keeps a sighting | the node's fusion uses sightings up to 60 s old |
| `min_interval_s` | `2.0` | at most one report per subject this often | the radio carries about 0.76 reports a second |
| `min_height_m` | **off** (commented out) | nothing is published below this height above home | recommended `10` for drone 1 (README): on 2026-12-18 the home mat's red disc was published from the ground |

**Pass.** The values are the ones decided for this drone and written in its record.

**If it fails.** A value differs: change it only with the owner's yes, then `sudo systemctl restart swarm-payload`.

**Honest notes.** With `min_height_m` set, a drone standing on a bench publishes nothing: that is intended. Try
settings on a recorded flight first: `python -m swarm_payload.replay --config CONFIG LOG.jsonl --heights FILE`.

### 5.12 Guidance stream and ground gate

**Purpose.** The standoff over a target pad is flown on a live stream of measurements from this app. Without it a
standoff fails at once. The ground gate stops the app from taking back the wrong object after it lost its target
pad.

**Do.** `grep -n -A14 '^guidance:' /etc/swarm-payload/config.yaml`, then read `reasons` in the status file.

**Pass.** `guidance.enabled: true`, `guidance.ground_gate.enabled: true` (the template's values; owner,
2026-12-19) with `spacing_m: 25` and `ceiling_frac: 0.5` (owner, 2026-12-20), and no `guidance:*` reason. Origin:
the app's checks against the node's limits.

**Stored in.** `guidance.enabled`, `guidance.ground_gate` (`enabled`, `spacing_m`, `ceiling_frac`).

**What the two numbers mean.** A box found again more than 12.5 m on the ground (0.5 x 25 m) from where the
followed target pad was is not taken as that target pad. 25 m is the field lay-out's distance between target pads,
stated for this field: **lay the target pads at least 25 m apart, or change `spacing_m` with the owner's yes.** The
code has no default for it (without the key there is no ceiling).

**If it fails.** `guidance:unknown-camera`: 5.6. `guidance:frame-age`, `guidance:capture-sigma`, `guidance:low-rate`:
the camera does not meet the node's limits; check 4.1 and 4.2. `guidance:unreachable`, `guidance:forbidden`: the
node or the token (5.3).

**Honest notes.** The ground gate needs `guidance.ego_motion` (on by default). Every sigma of the ground gate is *assumed*. Its check was replayed on drone 1's flights of
2026-12-18; a lock on a real target pad with the real node has not been proven in flight with this release.

### 5.13 Recorder

**Purpose.** Saves the camera's raw video around every flight, for analysis afterwards. Separate from the AI app.

**Do** (Pi):

```
sudo deploy/install-recorder.sh           # install or update, start, check
sudo deploy/install-recorder.sh status
```

**Pass.** `WAITING: armed 0` on the ground; `RECORDING` once armed. Origin: the script's own check.

**Stored in.** `swarm-camera-recorder.service`; recordings in `/var/lib/swarm-camera/`.

**If it fails.** `NOT RUNNING`: `journalctl -u swarm-camera-recorder -n 20`. Disk full: copy the recordings to
the laptop (`deploy/pull-recordings.sh pi@drone-N.local`), which marks them as copied.

**Honest notes.** The record-only-around-flights version (2026-12-18) passed its tests on a laptop; it has not
been proven on a drone in flight.

### 5.14 Video to the ground (drone 1 only)

**Purpose.** Drone 1 carries the SIYI HM30 link. It sends the picture with the detections drawn on it to one
ground laptop, for demonstrations. No other drone sends video.

**Do.** Install with `--video 192.168.144.30:5600` (5.3). On the ground laptop, on the HM30 ground unit's
Ethernet with the address `192.168.144.30`: `python3 tools/demo_video.py`.

**Pass.** The picture with boxes on the laptop, its header's capture time (`cap HH:MM:SS.dZ`, UTC) ticking with the
laptop's clock; status `video_out.written` counting, `restarts` 0, `video_out.udp.receiver` `reachable` (or `refused`
before the viewer starts: the laptop is there, nothing listens yet). Origin: seen on drone 1 on the bench (2026-12-15:
10 minutes, no encoder restart). With the laptop off, `receiver` is `not_resolved` and `restarts` stays 0 (since
2026-12-22: before, the encoder was restarted about every 29 s with no ground station).

**Stored in.** `video_out` (`enabled`, `sink: udp`, `udp_target`). Change it only through `install.sh --video` or
`--no-video`: the installer also opens the unit's network sandbox for that one address.

**If it fails.** Red `NO VIDEO` card: the stream stopped; check the HM30 air unit has power and `install.sh status`
line `video`. Then `video_out.udp.receiver` in the status: `not_resolved` = the Pi gets no ARP answer from
`192.168.144.30` (the HM30 link or the laptop's address); `refused` = the laptop is there but nothing listens on
the port (start the viewer); `blocked` = the Pi's own firewall refuses the send (the service installed without
`--video` for that address); `reachable` with no picture = the laptop's firewall or the viewer's port.
`send_drops` counts what the Pi could not send, per error. A capture time on the picture far behind the laptop's
clock means a delay in the link (or a Pi clock not yet set from the GPS).

**Honest notes.** Not measured: the delay over the HM30, the link at range or in flight. The sender of 2026-12-22
was measured on drone 1 against a missing station and against a laptop over Wi-Fi (docs/bench-pi.md "Video out
over UDP"), not yet through the HM30 ground unit.

### 5.15 Final check and start

**Do** (Pi):

```
sudo deploy/install.sh status
sudo deploy/install.sh --start
sudo cat /run/swarm-payload/status.json
```

**Expect.** One line per check: `hailort`, `hold`, `unit` (three: the service and the AI accelerator helper's
`.service` and `.path`), `config`, `token`, `camera`, `gimbal`, `hailo`, `accel`, `model`, `node`, `video`,
`sandbox`, `service`.

**Pass.** No `FAIL`; after the start, `ready: true` in the status file within about a minute. Before the first
start `gimbal` may fail (the app sets the mode at start) and `service` warns that nothing runs; `accel` warns
until the helper's boot check has run once (at the next boot, or `sudo systemctl start
swarm-payload-accelerator.service`). `accel FAIL` or the reason `accelerator:failed`: the Hailo-8 was lost and
not recovered; reboot the Pi on the ground, disarmed (README "AI accelerator recovery").

**If it fails.** `--start` is refused while the check fails; the failing line says why. `sandbox FAIL`: an address
in the configuration changed; run the installer again.

---

## 6. Before every flight day

Run on the field, propellers off, before the first flight. Each line is one command.

| # | Do | Pass |
|---|---|---|
| 6.1 | `ssh pi@drone-N.local 'vcgencmd get_throttled; ping -c 300 192.168.144.25 \| tail -2'` | `throttled=0x0`, 0 % loss |
| 6.2 | `/opt/swarm-payload/venv/bin/python -m swarm_payload.siyi_cli probe` (Pi) | exit 0 |
| 6.3 | `sudo deploy/install.sh status` (Pi) | every line `ok` |
| 6.4 | `deploy/gimbal.sh status` (Pi) | mode 1 (follow), the configured pitch |
| 6.5 | Lay a target pad 10 to 20 m ahead in the camera's view; `tail -f /var/lib/swarm-payload/detections/$(ls -t /var/lib/swarm-payload/detections \| head -1)` | the target pad's colour detected steadily; no box on the drone's own parts |
| 6.6 | `sudo deploy/install-recorder.sh status` (Pi) | `WAITING: armed 0` |
| 6.7 | Drone 1: `python3 tools/demo_video.py` on the ground laptop | picture with boxes |

Also before every flight day, from swarm-orchestrator `docs/operations/camera-checklist.md`: the Pi's clock and the
node's own checks.

After the flights: `deploy/pull-recordings.sh pi@drone-N.local` (laptop) copies the recordings and the detection
log, compares every file, and marks them as copied on the drone.

6.5 informs, it does not block (owner, 2026-12-19): a misdetection is noted and the flight goes on as a
behaviour test.

---

## 7. In the next release (not in this one)

These exist on other branches. They are **not** in `release/2026-12-21`; do not look for their settings in this
release's configuration.

| Item | Where | What it will add to this guide |
|---|---|---|
| The gimbal's own angle stream (the A8 pushing its attitude many times a second), an earlier design | branch `feat/pose-and-gimbal-time` (`gimbal.angle_stream`: a store fed from the keeper's own socket, with a stated sigma). **It overlaps the stream below and the two are not reconciled: do not merge both as they are** (two settings and two requesters of one stream) | whichever design is kept |
| Pose stream from the node | the same branch | per-frame drone attitude for the app |

**On branch `feat/gimbal-attitude-stream` (2026-12-20; in this release only once that branch is merged): the
gimbal's angle stream, off by default** (`gimbal.attitude_stream`, README "Gimbal attitude stream"): the gimbal's
yaw, pitch and roll at each picture's capture time, recorded per picture and, once the bench test has decided the
yaw's frame and sign, stated to a node set to use it. It comes with the bench test
(`python -m swarm_payload.gimbal_bench`: does the A8 answer the request, at what rate, which way round is its yaw,
how late). **Simulated only:** whether the A8 honours the angle-push request (SDK command 0x25) on firmware 0.3.7
has not been tested on hardware.

With the stream off, or until it is proven, the camera's heading in a turn is **modelled** by the node from drone
1's flights (`cameras[].mount.follow_yaw`), not measured per frame.

---

## 8. What was never measured

Said plainly, so nobody takes them for facts:

- The stream delay on any drone but drone 1, and the monitor's own delay inside the 132 ms.
- The lens of any A8 but drone 1's.
- The pitch offset of any A8 but drone 1's, and any offset in flight.
- A yaw offset, on any drone.
- Whether the stream is 25 or 30 frames a second.
- Identity thresholds for blue, yellow or green target pads.
- The blind-camera check and the detection log's cost on the Pi.
- The gimbal's behaviour over the camera's own power cycle.
- The ground gate's sigmas.
- Video delay over the HM30.
- Anything on drones 2 to 6: as of 2026-12-20 the repositories record a forward camera on drone 1 only.
