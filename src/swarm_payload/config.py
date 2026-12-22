"""The one YAML configuration file, validated whole at start into frozen dataclasses.

Every key is known: an unknown or misspelt key is refused (never ignored), every number has a range.
There are no environment-variable overrides; the file is the configuration.
"""

from __future__ import annotations

import ipaddress
import itertools
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlsplit

import yaml

from .coco import COCO, STOCK_HEF

SUBJECT_RE = re.compile(r"^[a-z0-9_-]{1,16}$")  # API v2 subject and camera_id pattern
MAX_CONFIG_BYTES = 64 * 1024
MAX_SUBJECTS = 64  # API v2: mission subjects per node


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class NodeConfig:
    url: str = "http://127.0.0.1:5000"
    token_file: Path = Path("/etc/swarm-payload/token")
    timeout_s: float = 5.0
    # Our own budget, under API v2's per-client limits (reads 20/s, publishing 10/s): the node always
    # keeps headroom, and a retry storm is impossible by construction.
    requests_per_s: float = 4.0


@dataclass(frozen=True)
class MountConfig:
    """The detector camera's mounting in the body frame (FRD; Z-Y-X, as API v2 declares mounts).
    The node applies the mount it declares (GET /api/v2/self/cameras); this is what the installer says
    is fitted, and the app refuses to publish bearings while the two disagree."""

    roll_deg: float = 0.0
    pitch_deg: float = 0.0  # 0: looking along the nose (the front camera); -90 looks down
    yaw_deg: float = 0.0
    tolerance_deg: float = 1.0


@dataclass(frozen=True)
class IntrinsicsConfig:
    """Where pixel -> angle comes from: the node's declaration (API v2's rule, the default) or a
    calibration given here (pixels of width_px x height_px, OpenCV k1 k2 p1 p2 k3)."""

    source: Literal["node", "config"] = "node"
    width_px: int = 0
    height_px: int = 0
    fx_px: float = 0.0
    fy_px: float = 0.0
    cx_px: float = 0.0
    cy_px: float = 0.0
    distortion: tuple[float, ...] = ()


# What an RTSP URL may contain: no whitespace, quotes or "!" (the URL is placed in a GStreamer pipeline
# description, where those would end the value or start another element).
RTSP_URL_RE = re.compile(r"^rtsp://[A-Za-z0-9._~:/?#\[\]@%&=+,;*-]{1,500}$")
MAX_GSTREAMER_PIPELINE_CHARS = 2000


@dataclass(frozen=True)
class RtspConfig:
    """An Ethernet camera's RTSP stream (camera.backend: rtsp; the SIYI A8 mini), read through OpenCV.

    Such a camera gives no capture clock this app can trust, so the capture time is the frame's arrival
    on the monotonic clock minus `latency_ms`, with `latency_sigma_ms` as its 1-sigma. Both are measured
    on the bench (docs/camera-integration-2026-12-16.md W4) and have no default: a guessed latency would
    pair every sighting with the wrong pose without any error."""

    url: str  # may carry credentials: never logged (use `safe_url`)
    latency_ms: float  # capture -> decoded frame in this process, the measured mean
    latency_sigma_ms: float  # its measured 1-sigma, sent as the capture time's sigma
    transport: Literal["udp", "tcp"] = "udp"
    transport_api: Literal["ffmpeg", "gstreamer"] = "ffmpeg"  # which OpenCV VideoCapture backend opens it
    codec: Literal["h264", "h265"] = "h265"  # builds the GStreamer pipeline; FFmpeg reads it from the SDP
    stall_timeout_s: float = 3.0  # no decoded frame for this long: the stream is closed and reopened
    max_frame_age_ms: float = 200.0  # a decoded frame older than this when handed on is dropped, counted
    open_timeout_s: float = 5.0  # the bound on connecting (and on one network read, FFmpeg)
    # The hook for a pipeline this code does not build (hardware H.265 decode on the Pi 5, not attempted
    # yet): a complete GStreamer description ending in an appsink that delivers BGR. Used as given.
    gstreamer_pipeline: str | None = None
    # Set: the capture time comes from the stream's own timestamps (streamclock.py) and this is its 1-sigma,
    # latency_ms's own uncertainty included. Unset: from each frame's arrival, with latency_sigma_ms.
    stream_clock_sigma_ms: float | None = None

    @property
    def safe_url(self) -> str:
        """The URL without its credentials, for logs and error messages."""
        parts = urlsplit(self.url)
        if parts.username is None and parts.password is None:
            return self.url
        return parts._replace(netloc="***@" + parts.netloc.rpartition("@")[2]).geturl()


@dataclass(frozen=True)
class IdentityConfig:
    """How a template is told from a stranger, by the size of the box: numbers of THE CAMERA (its resolution, optics,
    compression), so they live in `camera.identity` and not in the code. The defaults were measured on the SIYI A8 mini
    at 1280 x 720 (drone 1, 2026-12-18, four recordings, round 6; deploy/config.siyi_a8.yaml says how); recalibrate for
    another camera with tools/identity_calibrate.py (README "A new camera"). Sizes are the box's NATIVE PIXELS (width
    times
    height in the camera's own picture): a measure of how much information the box holds, whatever the lens.

    - `size_boundary_px`: from this size up, grey structure is informative and identity is structure times colour;
      below it identity is colour (against the lock) and the position gate, and structure may only veto.
    - `try_penalties`: (box pixels below, penalty) pairs, ascending, the last limit None (no limit): what a turned or
      resized try pays (the measured median gain of the best of the tries over the direct one on ground strangers).
    - `veto`: below the boundary a box whose best grey correlation (before penalties) is under this is refused.
    - `hue_tolerance`: units (OpenCV hue, 2 degrees each) the box's hue may differ from the LOCK's: colour is always
      relative to the target pad at lock time, never an absolute hue, so white balance and camera do not matter.
    - `source`: where the numbers come from (free text, logged)."""

    size_boundary_px: float = 5000.0
    try_penalties: tuple[tuple[float | None, float], ...] = ((1200.0, 0.47), (2500.0, 0.39), (None, 0.29))
    veto: float = 0.15
    hue_tolerance: float = 15.0
    source: str = "SIYI A8 mini 1280x720, drone 1 recordings of 2026-12-18; recalibrate for another camera"


@dataclass(frozen=True)
class BlindConfig:
    """Corrupt and blank frames and stream gaps: streamhealth.py has the thresholds' evidence."""

    enabled: bool = True
    mid_value: int = 130  # the decoder's concealment fill in BGR (Y = U = V = 128 after the colour conversion)
    mid_tolerance: int = 3
    mid_fraction: float = 0.06  # grey, once in a spell: this share of the examined blocks flat at one exact mid value
    mid_enter_fraction: float = 0.5  # grey, to begin a spell (real: 0.72; smooth grey: 0.33 at most)
    solid_fraction: float = 0.90  # flat: this share flat at one exact value of any colour (a blank frame)
    block: int = 8  # the codec's block, pixels
    block_stride: int = 3  # every n-th block row and column is examined
    gap_ms: float = 250.0
    # A detection whose box holds less than this share of the concealment's blocks is proof the camera sees there
    # (streamhealth.blind_unless_seen): ground of exactly the decoder's grey flags the picture, a target on it is seen.
    seen_max_mid: float = 0.5
    # ... and holds real colour: this share (seen_chroma_share) of its pixels have a saturation, (max - min) / max of
    # their channels, of seen_chroma or more (pixels under value 30 never count as coloured and stay in the share's
    # denominator). The concealment is colourless, and
    # saturation does not fall with the light as a plain channel difference does (a shadow x0.35 took the real target
    # pad from 0.56 to 0.38 by difference, 0.59 to 0.52 by saturation). Measured on drone 1 (2026-12-18): the real
    # spell's boxes with under 0.5 concealment, 779,947 of them (32 to 96 px, frames 624..674): 0.35 at most (the
    # airframe's leg); the real target pad's box 0.59 (14 more found by colour in the flight recordings: 0.59 to 0.65),
    # 0.42 at 1.2 times the box, 0.28 at 1.5 times.
    seen_chroma: float = 0.35
    seen_chroma_share: float = 0.45


@dataclass(frozen=True)
class CameraConfig:
    backend: Literal["picamera2", "video", "rtsp", "synthetic"] = "synthetic"
    camera_id: str = "front"  # the API v2 camera (GET /api/v2/self/cameras) these frames come from
    # Which physical camera, by a stable identifier, never by enumeration order (which changes with
    # cabling and probe order): libcamera's camera Id, or else the sensor model (it must then be unique).
    sensor_id: str | None = None
    sensor_model: str | None = "imx477"
    # Cameras the detector must never open: the downward OV9281 belongs to the visual odometry.
    forbidden_models: tuple[str, ...] = ("ov9281",)
    forbidden_ids: tuple[str, ...] = ()
    mount: MountConfig = field(default_factory=MountConfig)
    intrinsics: IntrinsicsConfig = field(default_factory=IntrinsicsConfig)
    width: int = 1280
    height: int = 720
    fps: float = 10.0
    video_path: Path | None = None
    loop: bool = True  # video: start again at the end
    capture_sigma_us: int | None = None  # None: the API's default for the frame's basis
    # The rolling shutter's top-to-bottom readout of the output frame, measured on the bench (T2). Given,
    # each sighting is stamped at the mid-exposure of its own row (API basis mid_exposure_row, the node
    # assumes 1 ms); not given, at the mid-exposure of the first row with the frame-start sigma (20 ms),
    # because the row term is then unknown (docs/design: "Capture time").
    readout_us: int | None = None
    rtsp: RtspConfig | None = None  # required for the rtsp backend; checked, then unused, by the others
    # Corrupt and blank frames, and stream gaps (streamhealth.py: the thresholds and their evidence).
    blind: BlindConfig = field(default_factory=BlindConfig)
    # Template identity by box size (appearance.py): measured for the A8, to be recalibrated per camera.
    identity: IdentityConfig = field(default_factory=IdentityConfig)


@dataclass(frozen=True)
class HailoConfig:
    hef: Path = Path("/usr/share/hailo-models/yolov8s_h8.hef")
    labels: tuple[str, ...] = ()  # class names in model order; empty: metadata.yaml beside the HEF, or COCO
    score_threshold: float | None = None  # None: the model's nms_config.json nms_scores_th, else 0.4
    pad_value: int | None = None  # letterbox fill; None: the model's metadata.yaml letterbox_pad, else 114
    hef_sha256: str | None = None  # when set, a HEF whose SHA-256 differs is refused at open
    max_detections: int = 100  # per frame, the most confident kept; the rest are counted
    # The stock COCO model detects people, cars and dogs, not the mission's targets: refused unless this
    # is set, for a bench test only (never in flight).
    allow_stock_model: bool = False


@dataclass(frozen=True)
class MockConfig:
    label: str = "target"
    confidence: float = 0.9
    every_n: int = 1  # one detection every n frames


@dataclass(frozen=True)
class RecoveryConfig:
    """The AI accelerator's recovery (accelerator.py, README "AI accelerator recovery"): the app asks after
    `after_open_failures` failed opens in a row; the root helper (swarm-payload-accelerator.service) reloads
    the Hailo driver and re-enumerates the device on the PCIe bus, at most `max_attempts` times per boot, the
    n-th retry no sooner than backoff_s * 2^(n-1) (capped at backoff_max_s) after the one before. The helper
    reads these values from the same file; the app reads only `enabled` and `after_open_failures`. A driver held
    by another process is never reloaded; held through `max_busy` looks in a row, the helper says `failed`.

    Where the defaults come from (drone 1, 2026-12-21): every reopen failed once the device was lost (19 of
    19 and 8 of 8 in the two boots), so waiting longer buys nothing; 3 failures are the app's opens at 0, 1
    and 3 s (pipeline.Retry), which tells a lost device from one slow first open. One reload with a PCIe
    re-enumeration brought the device back at the first try; 3 attempts and 30 s (the app's own reopen
    cap) bound a device that keeps falling off. The step and device timeouts are bounds far above what was
    measured in that recovery's kernel log (the unload took 0.8 ms, the load to /dev/hailo0 0.17 s), so that
    only a step hung in the kernel reaches them; they were not tuned."""

    enabled: bool = True
    after_open_failures: int = 3
    max_attempts: int = 3
    backoff_s: float = 30.0
    backoff_max_s: float = 300.0
    step_timeout_s: float = 20.0  # one modprobe; a step still running then is taken as hung in the kernel
    device_wait_s: float = 10.0  # for /dev/hailo0 after the driver is loaded again
    # Looks in a row that find the driver held before the helper says `failed` (a reboot). Each look is one
    # app request, and the app asks at each failed open, its opens 1 s apart doubling to 30 s: from the 3rd
    # failed open the looks come 4, 8, 16 and 30 s apart, so 5 looks are a holder that stayed at least 58 s,
    # twice the helper's first reload backoff (backoff_s 30 s) and twice the app's reopen cap (30 s). A
    # passing holder (hailortcli, the doctor's check) holds for seconds (assumed, not measured); a smaller
    # value would fail on one, a larger one only delays the operator's reboot while the drone is blind.
    max_busy: int = 5
    # After the helper found the device opening (the app's open fails for another reason), the same kind of
    # error asks it again only after this long: one helper start per 5 minutes, far under the unit's start
    # limit (30 per 300 s), while a device that dropped meanwhile is still looked at (another kind asks at once).
    reask_after_s: float = 300.0


@dataclass(frozen=True)
class DetectorConfig:
    backend: Literal["hailo", "mock"] = "mock"
    hailo: HailoConfig = field(default_factory=HailoConfig)
    mock: MockConfig = field(default_factory=MockConfig)
    failure_streak: int = 5  # consecutive failures that make the detector degraded and reopen it
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)


@dataclass(frozen=True)
class PipelineConfig:
    queue_size: int = 4
    max_frame_age_s: float = 0.5  # a frame waiting longer than this (receipt time) is dropped, counted


MAX_MASK_REGIONS = 8


@dataclass(frozen=True)
class MaskRegion:
    """One part of the picture where the camera sees its own airframe (a landing leg, a propeller guard): a
    detection whose box centre lies in it is never reported (filters.py, counted `ignored:airframe`).

    `rect` is x0, y0, x1, y1 as fractions of the picture (0, 0: top left; 1, 1: bottom right), so it holds at any
    stream size. The pitch bounds limit the region to the camera pitches at which the part is in view (the
    configured `gimbal.pitch_deg`, else `camera.mount.pitch_deg`; negative is down): both None, always."""

    rect: tuple[float, float, float, float]
    pitch_min_deg: float | None = None
    pitch_max_deg: float | None = None
    # True: only a box that also touches the picture's border (within reports.EDGE_PX) is ignored. An airframe
    # part enters from the border, a target fully in view does not touch it: narrower, and it keeps such targets.
    touching_edge: bool = False


@dataclass(frozen=True)
class ConfirmConfig:
    """A sighting is passed to the publisher only when the same subject was also detected in `count - 1` other
    pictures of the `window_s` before it, each within `gate` frame widths of it (filters.Confirmation, counted
    `ignored:unconfirmed`). count 1 (the default): off, every sighting passes."""

    count: int = 1
    window_s: float = 1.0
    gate: float = 0.1


@dataclass(frozen=True)
class ReportsConfig:
    kind: str = "bearing_sighting.v1"
    subjects: dict[str, str] = field(default_factory=dict)  # detector label -> mission subject
    # targets_rgb_640 in the flights of 2026-12-18 (README "Which detections are reported"): the 1.5 m sheet scored
    # 0.62-0.92 within 45 m slant range and 0.30-0.41 at 80 m (about 10 px wide); boxes that were no target scored
    # 0.30-0.45 and some more. 0.5 keeps the first; a lower floor reaches further and publishes more that is
    # no target.
    min_confidence: float = 0.5
    # How long the swarm keeps a sighting. 60: the node's own default (API v2 section 5.1) and the age up to which
    # its fusion uses a sighting (swarm/scenarios/landing_pads/fusion.py max_age_s). It was 20 until 2026-12-18:
    # a decision taken later than that after the last sighting found none left.
    ttl_s: int = 60
    # API v2 §5.4: a subject reaches the radio about every 4 s; publishing faster only replaces the
    # queued version. 2 s is the procedure's recommended cadence.
    min_interval_s: float = 2.0
    # How long after the capture time the pose is asked for. The node interpolates only between samples
    # and waits at most 60 ms for the one after the capture (swarm/observations/pose.py MAX_WAIT_S), so
    # this must cover one attitude period plus the FC link's delivery latency, less those 60 ms. At the
    # node's default 5 Hz ATTITUDE: 200 ms + up to ~90 ms serial burst - 60 ms = 230 ms; 300 ms leaves
    # margin. With attitude_hz 25 on the node, 100 ms is enough.
    pose_wait_ms: int = 300
    max_age_s: float = 5.0  # a sighting older than this (capture time) is never published
    max_retry_s: float = 15.0
    # Where the camera sees its own airframe: detections there are not reported. Empty (the default): no mask.
    airframe_mask: tuple[MaskRegion, ...] = ()
    # No sighting is published while the node's pose at the capture time is below this height above home
    # (GET /api/v2/pose `position.alt_rel_home_m`): on the ground before take-off and after landing, low in the
    # climb. None (the default): off. Only publishing: detection, video out, the detection log and the guidance
    # stream do not look at it, so a bench test still shows every detection.
    min_height_m: float | None = None
    confirm: ConfirmConfig = field(default_factory=ConfirmConfig)


@dataclass(frozen=True)
class StatusConfig:
    path: Path | None = Path("/run/swarm-payload/status.json")
    interval_s: float = 2.0
    min_free_mb: int = 8  # free-space floor of the status file's filesystem
    hang_timeout_s: float = 30.0  # a worker silent this long stops the systemd watchdog pings


@dataclass(frozen=True)
class VideoOutConfig:
    """The picture with the detections drawn on it, encoded by an `ffmpeg` child process (videoout.py).
    Off by default: only the demo drone has a video link (the SIYI HM30). Used by the service and by
    `python -m swarm_payload.preview` alike (videofeed.py)."""

    enabled: bool = False
    sink: Literal["rtsp", "file", "udp"] = "rtsp"
    # rtsp: published to an RTSP server on this Pi (MediaMTX, deploy/mediamtx.swarm-payload.yml). Loopback
    # only: the server, not this app, is what the ground side reaches.
    url: str = "rtsp://127.0.0.1:8554/ai"
    path: Path | None = None  # file: an absolute .ts (MPEG-TS) or .mp4 path, for the bench
    # udp: MPEG-TS sent straight to one ground station, "<IPv4>:<port>". No server on this Pi and nothing
    # listens here: the viewer opens the port on its side. One viewer; the address is the ground station's.
    udp_target: str | None = None
    width: int = 1280
    height: int = 720
    fps: int = 15
    bitrate_kbps: int = 2000
    overlay: bool = True  # false: the camera's picture as it came, no boxes and no header line
    # Detections that are found but not reported (in the airframe mask, under the confidence floor, a class
    # that is not a subject) are drawn too, thin and dimmed, with the reason. false: only the reported ones,
    # as before 2026-12-18.
    show_ignored: bool = True
    max_file_mb: int = 512  # file: the encoder stops a file at this size (and the disk keeps this much free)
    # udp: the sender in this process (udpsend.py) between the encoder and the network. The encoder writes
    # MPEG-TS to a pipe and never waits for the network; these shape what leaves.
    # Datagrams are paced at this multiple of bitrate_kbps, never faster: the HM30 loses bursts (measured
    # 2026-12-15 on drone 1, see videoout.ffmpeg_argv); 1.5 is the rate that was measured to arrive whole.
    udp_pace_factor: float = 1.5
    # Video waits in the sender at most this many milliseconds: an older datagram is dropped, not sent, and the
    # queue holds at most what the paced rate sends in this time (the oldest dropped first when full). Both are
    # counted. A quarter of a second, the encoder's rate buffer: a whole key picture fits and leaves in time.
    udp_queue_ms: int = 250
    udp_burst_datagrams: int = 2  # back to back at most (the token bucket's depth), the measured HM30 rule
    # The socket's send buffer asked of the kernel. 0: twice the interface's neighbour queue
    # (/proc/sys/net/ipv4/neigh/<dev>/unres_qlen_bytes), or 1 MiB when that cannot be read. The kernel caps
    # it at net.core.wmem_max (an unprivileged service cannot go beyond); the value it took is in the status.
    udp_sndbuf_bytes: int = 0
    # While the ground station's address is not resolved (no ARP answer), no video is handed to the kernel
    # (it would be queued and delivered late when the station appears); one MPEG-TS null packet is sent this
    # often instead, which keeps the kernel asking for the address and is discarded by any viewer.
    udp_probe_ms: int = 500


GIMBAL_MODES = ("lock", "follow", "fpv")  # siyi.GIMBAL_MODE_FUNCTION (tests/test_config.py keeps them equal)
GIMBAL_ANGLE_CHECKS = ("off", "warn", "enforce")
GIMBAL_CONFIRM_YAW = ("judge", "ignore")
# How far camera.mount.pitch_deg may be from gimbal.pitch_deg in fpv: the mount is the calibrated angle
# (plan W6), the gimbal's the nominal one, so they differ by the calibration's correction, not by more.
GIMBAL_MOUNT_MARGIN_DEG = 5.0


# What `gimbal.tilt.dynamic` is for a gimbal whose configuration does not state it and whose pitch can follow the
# node (mode follow, `pitch_deg` inside the tilt's bounds). Any other gimbal is never dynamic unless asked.
# ON: the operator's decision of 2026-12-18.
TILT_DYNAMIC_BY_DEFAULT = True


@dataclass(frozen=True)
class GimbalTiltConfig:
    """`gimbal.tilt`: the pitch follows what the node asks for (tilt.py; the node works it out from the drone's
    height, swarm-orchestrator docs/design/camera-dynamic-tilt.md).

    `dynamic` not stated in the file: TILT_DYNAMIC_BY_DEFAULT for a gimbal kept in follow whose `pitch_deg` lies
    inside the bounds below, and off for every other gimbal (fpv, lock, a pitch outside the
    bounds: `inactive` says why for a follow gimbal), which is then kept exactly as before. `dynamic: false` is
    the one switch that turns it off: `gimbal.pitch_deg` is then the one pitch the service keeps. `dynamic: true`
    where it cannot work is refused at start. On, `gimbal.pitch_deg` is the pitch to start at and the one kept
    whenever the node declares no dynamic tilt or asks for nothing usable.

    The bounds are this drone's own (the gimbal's range, the airframe in the picture): a pitch asked for outside
    them is never commanded. Negative is down, so `min_pitch_deg` is the steepest."""

    dynamic: bool = False
    min_pitch_deg: float = -55.0  # drone 1: its own landing leg is in the picture at -60
    max_pitch_deg: float = -30.0
    poll_s: float = 1.0  # how often the node is asked what it wants
    inactive: str = ""  # why a follow gimbal's tilt is not dynamic although the file does not turn it off


@dataclass(frozen=True)
class GimbalAttitudeStreamConfig:
    """`gimbal.attitude_stream` (gimbal_stream.py): the gimbal's attitude pushed by the camera (SIYI SDK 0x25) and
    looked up at each picture's capture time. OFF by default: off, the service never sends 0x25 and behaves as before.

    Everything about the real A8 here is from SIYI's SDK document or assumed, NOT measured (the 0x25 stream had never
    run on the real unit when this was written). The bench test (`python -m swarm_payload.gimbal_bench`) decides
    `yaw_frame` and `yaw_positive`, which is why neither has a default and both are required as soon as the angles
    are used (`record_only: false`).

    - `record_only` (default true): the stream is recorded (detection log) and shown in the status, and nothing uses
      it: no measurement and no report carries it.
    - `rate_hz`: one of siyi.STREAM_FREQUENCY_HZ's rates (the SDK document's set).
    - `latency_ms`: how long after the instant it describes a sample arrives here (the gimbal's reporting delay plus
      the link's). NOT MEASURED: 0 by default, i.e. a sample is taken to describe its receipt instant.
    - `yaw_frame`: what the SDK's yaw is measured against. `base`: the gimbal's base, i.e. the airframe's nose (0 =
      looking along the nose). `earth`: the gimbal's own inertial frame, an arbitrary and possibly drifting zero (the
      node then subtracts its own heading at the capture time and a tracked offset).
    - `yaw_positive`: which way the SDK's yaw grows seen from above: `right` (clockwise) or `left`."""

    enabled: bool = False
    record_only: bool = True
    rate_hz: int = 50
    latency_ms: float = 0.0
    yaw_frame: Literal["base", "earth"] | None = None
    yaw_positive: Literal["right", "left"] | None = None
    stale_after_s: float = 1.0  # no sample for this long: the stream is stale (readiness `gimbal-stream`), re-requested
    history_s: float = 4.0  # how much is kept: a picture is looked up ~0.15-0.4 s after its capture
    max_gap_ms: float = 250.0  # two samples further apart than this are not interpolated between (a gap in the stream)
    max_extrapolation_ms: float = 60.0  # past the newest (or before the oldest) sample by at most this, else no value
    record_raw: bool = True  # every sample also goes to the detection log, batched once a second (`t: gs`)


@dataclass(frozen=True)
class GimbalConfig:
    """The SIYI gimbal as the service keeps it (gimbal.py): the mode and the pitch it sets at start and
    vouches for afterwards. No `gimbal:` section: the service never talks to the gimbal.

    `pitch_deg` is the camera SDK's and the mount's sign: negative is down (-40 looks 40 degrees down).
    In fpv it is against the airframe, which is what a fixed `camera.mount` describes."""

    mode: Literal["lock", "follow", "fpv"]
    pitch_deg: float
    host: str = "192.168.144.25"  # the camera's SDK address (an IPv4 literal: no resolver in flight)
    port: int = 37260
    bind: str | None = None  # the local source address; None: the route's
    timeout_s: float = 1.0  # per try of one request
    retries: int = 2  # resends after a silent wait
    settle_s: float = 5.0  # the bound on each wait for a read-back or for the gimbal to stop moving
    tolerance_deg: float = 2.0  # lock and follow: how near the read-back must be (fpv is not judged)
    recheck_s: float = 30.0  # mode and angle are read back this often; 0: only at start and after a stream reopen
    # fpv only: the read pitch against the one the node's airframe attitude implies (gimbal.py). warn: status,
    # log, and pointed again a bounded number of times; enforce: pointed again and not vouched for until right.
    angle_check: Literal["off", "warn", "enforce"] = "warn"
    angle_tolerance_deg: float = 5.0
    # Whether a pointing (start, re-point, a new pitch of gimbal.tilt.dynamic) waits for the YAW's read-back too.
    # judge: pitch and yaw within tolerance_deg (lock). ignore (follow only, and follow's default when the file does
    # not state it): the pitch alone; the yaw is read, kept in the status and logged, not judged. In follow the
    # yaw trails the drone's turn by seconds, which held every pitch step while the drone turned (flight r000275,
    # 2026-12-21). The pitch is never vouched for before it reads back, either way.
    confirm_yaw: Literal["judge", "ignore"] = "judge"
    tilt: GimbalTiltConfig = field(default_factory=GimbalTiltConfig)
    attitude_stream: GimbalAttitudeStreamConfig = field(default_factory=GimbalAttitudeStreamConfig)


@dataclass(frozen=True)
class GroundGateConfig:
    """`guidance.ground_gate` (groundgate.py): a ground-distance check on top of the pixel gate, for a re-acquisition
    and an association. OFF by default: off is exactly the pixel gate of before. On, a box is also compared with the
    followed target pad's predicted place in metres on the ground (along the line of sight from the height and the
    camera's depression, sideways from the pixel offset), and refused when it is further than the chi-square gate
    allows (or than a ceiling in metres, only when one is stated: below). Without a fresh
    height, a depression, a ray that meets the ground, or a place carried through a camera motion that was measured
    on every frame since the last detection (`guidance.ego_motion`, which this option needs: the pair
    `ground_gate.enabled: true`, `ego_motion: false` is refused) the pixel gate alone decides, counted
    `ground-gate-unavailable:<why>`: it never accepts blindly and never refuses blindly.

    Every sigma is an ASSUMED value (README "Ground-distance gate" says which were measured): the height is the
    node's height above HOME, not above ground, so on sloping ground it is wrong by the slope times the distance
    from home.

    **No assumed distance between target pads (owner, 2026-12-20).** `spacing_m` is not stated by default and there is
    then NO ceiling: the chi-square test alone decides. Until that day the code assumed 25 m (one site's layout) and
    refused anything further than half of it, whatever the covariance said; a mission states no such distance, so the
    software must not. A file that does state `spacing_m` (the distance to the nearest other object of the colour, as
    the operator knows it for the site) gets the ceiling `ceiling_frac` times it (`ceiling_m`), exactly as before;
    `ceiling_frac` without `spacing_m` is refused. Without the ceiling the gate is weaker, most of all at a low height
    (README "Ground-distance gate": at 10 m the chi-square test refuses nothing inside the picture)."""

    enabled: bool = False
    chi2: float = 13.8  # two degrees of freedom, 99.9 %
    spacing_m: float | None = None  # not stated: no ceiling
    ceiling_frac: float = 0.5  # of `spacing_m`, when that is stated
    sigma_height_m: float = 3.0  # assumed: height above home on sloping ground
    climb_mps: float = 2.0  # assumed: how fast the height may change while the reading ages
    sigma_pitch_deg: float = 2.0  # assumed: the gimbal's earth-frame pitch (follow), read back or kept
    sigma_pitch_body_deg: float = 8.0  # assumed: the camera fixed to the airframe (fpv): the drone's own pitch unknown
    sigma_roll_deg: float = 2.0  # assumed
    pitch_drift_dps: float = 0.1  # assumed: how far the read-back's pitch may have moved per second of its age
    pitch_max_age_s: float = 60.0  # a read-back older than this (rechecked every recheck_s, 30) is not used
    min_depression_deg: float = 8.0  # a ray this near the horizon (or above it) is not placed on the ground
    height_poll_s: float = 1.0  # one node pose lookup this often (height_source in app.py)
    height_max_age_s: float = 3.0
    source: str = "assumed sigmas; replay of drone 1's flights of 2026-12-18 (README Ground-distance gate)"

    @property
    def ceiling_m(self) -> float | None:
        """The hard limit in metres this file states, None when it states no spacing (no ceiling)."""
        return None if self.spacing_m is None else self.spacing_m * self.ceiling_frac


@dataclass(frozen=True)
class GuidanceConfig:
    """The node's local target stream (guidance.py, guidance_link.py), which a standoff is steered on. Off by
    default. The address and the token are `node.url` and `node.token_file`; every limit is the node's."""

    enabled: bool = False
    # The association (track.py, README "Lock continuity"): a constant-velocity Kalman filter in the image plane,
    # gated nearest neighbour in the Mahalanobis distance at `gate_probability` (chi-square, 2 dof), never
    # further than `association_gate` frame widths from the predicted or last measured position. The noise
    # model was measured on drone 1's flights of 2026-12-18.
    association_gate: float = 0.15
    gate_probability: float = 0.999
    accel_sigma: float = 1.0  # frame widths/s^2
    measurement_sigma: float = 0.003  # frame widths
    velocity_sigma: float = 0.2  # frame widths/s, a new track's
    # Looked-at frames in a row without it after which an UNLOCKED track is over (25: one second at 25 fps).
    # A locked track coasts until the node's lost-after (welcome limits.lost_after_ms, else lost_after_s).
    max_missed_frames: int = 25
    lost_after_s: float = 3.0
    # After a lock was LOST (the node's lost / stale-stream), the next acquire's track of its subject is the detection
    # nearest the old track's prediction, within relock_gate frame widths, for relock_window_s; one outside the gate
    # is refused. Any other end leaves nothing to follow. The velocity is believed for velocity_horizon_s only;
    # past it the position is held and the gate grows by drift_sigma frame widths per second.
    relock_gate: float = 0.15
    relock_window_s: float = 15.0
    velocity_horizon_s: float = 0.3
    drift_sigma: float = 0.05
    # A new track is proposed (and a relock taken) once seen in confirm_hits of the last confirm_window frames.
    confirm_hits: int = 3
    confirm_window: int = 5
    # The camera's own motion measured from the picture (egomotion.py) carries every track through a turn. On when
    # OpenCV is there; frames without pixels (the synthetic source) have none.
    ego_motion: bool = True
    # The picture is reduced to this before its motion is measured (cost ~ scale^2): 0.25 with 100 features measured
    # 4.3 to 5.3 ms median on a laptop core, 6.25 ms on the Pi 5 (measured on drone 1's bench, 4 threads; 8.2 ms with
    # one), p95 error 2.0 px against 1.7 at 0.4 / 200 (8 to 11 ms laptop, 9.8 Pi 5 with 4 threads, 16.0 with one).
    ego_scale: float = 0.25
    ego_max_features: int = 100
    # Regions (fractions x0, y0, x1, y1) kept out of the motion measure's features: the airframe, which does not move
    # with the background. None: the regions of `reports.airframe_mask`. Drone 1's zone is not agreed yet.
    ego_mask: tuple[tuple[float, float, float, float], ...] | None = None
    # A measure that has used this much between two of its stages gives no result for the frame (counted): a call
    # cannot be cut short, so one slow stage costs its own time and the rest is not spent. Pi 5: p99 8 ms, max 41.
    ego_budget_ms: float = 25.0
    # OpenCV's thread count for the whole process (cv2.setNumThreads): the app shares the Pi with the VIO and the node.
    opencv_threads: int = 1
    # Identity by appearance (appearance.py): a grey template of the followed target, compared with candidates;
    # a re-acquisition needs `reacquire_min_similarity` (when the box was compared) and a box whose width is within
    # `size_ratio_max` times the old track's, either way; and where the detector gave nothing, the template is
    # looked for near the expected place for at most `bridge_s` seconds (0: never).
    appearance: bool = True
    reacquire_min_similarity: float = 0.45
    size_ratio_max: float = 2.5
    template_alpha: float = 0.3
    bridge_s: float = 1.0
    bridge_min_similarity: float = 0.6
    # The share of the frame's period that the template comparisons of one frame may take together (guidance_link.py
    # `_compare`; the nearest box is always compared). Was the constant COMPARE_BUDGET_FRAC (0.3) until 2026-12-21.
    compare_budget_frac: float = 0.3
    # A measurement or candidate sent with less than this many ms left before the node's max_frame_age is counted
    # `guidance:sent-near-age-limit` (0: off). A warning only: the limit and what is sent do not change.
    frame_age_warn_ms: float = 20.0
    ground_gate: GroundGateConfig = field(default_factory=GroundGateConfig)


@dataclass(frozen=True)
class Config:
    node: NodeConfig = field(default_factory=NodeConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    reports: ReportsConfig = field(default_factory=ReportsConfig)
    status: StatusConfig = field(default_factory=StatusConfig)
    video_out: VideoOutConfig = field(default_factory=VideoOutConfig)
    gimbal: GimbalConfig | None = None
    guidance: GuidanceConfig = field(default_factory=GuidanceConfig)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class _Section:
    """Reads one mapping of the YAML, refusing unknown keys and out-of-range values."""

    def __init__(self, data: object, where: str) -> None:
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ConfigError(f"{where}: must be a mapping")
        self.data: dict[str, Any] = data
        self.where = where
        self.used: set[str] = set()

    def _get(self, key: str) -> Any:
        self.used.add(key)
        return self.data.get(key)

    def section(self, key: str) -> _Section:
        return _Section(self._get(key), f"{self.where}.{key}")

    def num(self, key: str, default: float, lo: float, hi: float, integer: bool = False) -> Any:
        value = self._get(key)
        if value is None:
            return default
        if isinstance(value, bool) or not isinstance(value, int | float) or (integer and not isinstance(value, int)):
            raise ConfigError(f"{self.where}.{key}: must be {'an integer' if integer else 'a number'}")
        if not lo <= value <= hi:
            raise ConfigError(f"{self.where}.{key}: must be within {lo:g}..{hi:g}")
        return value

    def opt_int(self, key: str, lo: int, hi: int) -> int | None:
        self.used.add(key)
        return None if self.data.get(key) is None else cast(int, self.num(key, 0, lo, hi, integer=True))

    def text(self, key: str, default: str, choices: tuple[str, ...] = (),
             pattern: re.Pattern[str] | None = None) -> str:
        value = self._get(key)
        if value is None:
            return default
        if not isinstance(value, str) or not value:
            raise ConfigError(f"{self.where}.{key}: must be a non-empty string")
        if choices and value not in choices:
            raise ConfigError(f"{self.where}.{key}: must be one of {', '.join(choices)}")
        if pattern and not pattern.match(value):
            raise ConfigError(f"{self.where}.{key}: must match {pattern.pattern}")
        return value

    def path(self, key: str, default: Path | None) -> Path | None:
        value = self._get(key)
        if value is None:
            return default
        if not isinstance(value, str) or not value.startswith("/"):
            raise ConfigError(f"{self.where}.{key}: must be an absolute path")
        return Path(value)

    def flag(self, key: str, default: bool) -> bool:
        value = self._get(key)
        if value is None:
            return default
        if not isinstance(value, bool):
            raise ConfigError(f"{self.where}.{key}: must be true or false")
        return value

    def done(self) -> None:
        unknown = sorted(set(self.data) - self.used)
        if unknown:
            raise ConfigError(f"{self.where}: unknown key(s) {', '.join(map(str, unknown))}")


def _node(s: _Section) -> NodeConfig:
    url = s.text("url", NodeConfig.url)
    parts = urlsplit(url)
    # Loopback only: the app's token must never travel off the Pi, and API v2 binds 127.0.0.1.
    if parts.scheme != "http" or parts.hostname not in ("127.0.0.1", "localhost", "::1") or parts.path not in ("", "/"):
        raise ConfigError(f"{s.where}.url: must be http://127.0.0.1:<port> (the node's loopback API)")
    token = s.path("token_file", NodeConfig.token_file)
    out = NodeConfig(url, cast(Path, token), s.num("timeout_s", 5.0, 0.5, 30.0), s.num("requests_per_s", 4.0, 0.5, 8.0))
    s.done()
    return out


def _blind(s: _Section) -> BlindConfig:
    out = BlindConfig(
        enabled=s.flag("enabled", BlindConfig.enabled),
        mid_value=s.num("mid_value", BlindConfig.mid_value, 0, 255, integer=True),
        mid_tolerance=s.num("mid_tolerance", BlindConfig.mid_tolerance, 0, 32, integer=True),
        mid_fraction=float(s.num("mid_fraction", BlindConfig.mid_fraction, 0.005, 1.0)),
        mid_enter_fraction=float(s.num("mid_enter_fraction", BlindConfig.mid_enter_fraction, 0.005, 1.0)),
        solid_fraction=float(s.num("solid_fraction", BlindConfig.solid_fraction, 0.1, 1.0)),
        block=s.num("block", BlindConfig.block, 4, 32, integer=True),
        block_stride=s.num("block_stride", BlindConfig.block_stride, 1, 16, integer=True),
        gap_ms=float(s.num("gap_ms", BlindConfig.gap_ms, 20.0, 10_000.0)),
        seen_max_mid=float(s.num("seen_max_mid", BlindConfig.seen_max_mid, 0.0, 1.0)),
        seen_chroma=float(s.num("seen_chroma", BlindConfig.seen_chroma, 0.05, 1.0)),
        seen_chroma_share=float(s.num("seen_chroma_share", BlindConfig.seen_chroma_share, 0.01, 1.0)),
    )
    s.done()
    return out


def _identity(s: _Section) -> IdentityConfig:
    raw = s._get("try_penalties")
    where = f"{s.where}.try_penalties"
    penalties = IdentityConfig.try_penalties
    if raw is not None:
        if not isinstance(raw, list) or not 1 <= len(raw) <= 8:
            raise ConfigError(f"{where}: a list of 1 to 8 [box pixels below, penalty] pairs")
        pairs: list[tuple[float | None, float]] = []
        for n, item in enumerate(raw):
            if (not isinstance(item, list) or len(item) != 2 or isinstance(item[1], bool)
                    or not isinstance(item[1], int | float) or not 0.0 <= item[1] <= 1.0
                    or not (item[0] is None or (isinstance(item[0], int | float) and not isinstance(item[0], bool)
                                                and item[0] > 0))):
                raise ConfigError(f"{where}[{n}]: [pixels below (a number, or null for no limit), penalty 0..1]")
            pairs.append((None if item[0] is None else float(item[0]), float(item[1])))
        finite = [p[0] for p in pairs[:-1]]
        if pairs[-1][0] is not None or any(x is None for x in finite):
            raise ConfigError(f"{where}: only the last limit may (and must) be null, meaning no limit")
        bounds = [x for x in finite if x is not None]
        if any(a >= b for a, b in itertools.pairwise(bounds)):
            raise ConfigError(f"{where}: limits must ascend")
        penalties = tuple(pairs)
    out = IdentityConfig(
        size_boundary_px=float(s.num("size_boundary_px", IdentityConfig.size_boundary_px, 0.0, 1e7)),
        try_penalties=penalties,
        veto=float(s.num("veto", IdentityConfig.veto, -1.0, 1.0)),
        hue_tolerance=float(s.num("hue_tolerance", IdentityConfig.hue_tolerance, 1.0, 45.0)),
        source=s.text("source", IdentityConfig.source)[:300],
    )
    s.done()
    return out


def _camera(s: _Section) -> CameraConfig:
    backend = s.text("backend", "synthetic", ("picamera2", "video", "rtsp", "synthetic"))
    out = CameraConfig(
        backend=cast(Any, backend),
        camera_id=s.text("camera_id", "front", pattern=SUBJECT_RE),
        sensor_id=s.text("sensor_id", "") or None,
        sensor_model=s.text("sensor_model", "") or None,
        forbidden_models=_names(s, "forbidden_models", ("ov9281",)),
        forbidden_ids=_names(s, "forbidden_ids", ()),
        mount=_mount(s.section("mount")),
        intrinsics=_intrinsics(s.section("intrinsics")),
        width=s.num("width", 1280, 64, 4056, integer=True),
        height=s.num("height", 720, 64, 3040, integer=True),
        fps=s.num("fps", 10.0, 0.5, 60.0),
        video_path=s.path("video_path", None),
        loop=s.flag("loop", True),
        capture_sigma_us=s.opt_int("capture_sigma_us", 0, 1_000_000),
        readout_us=s.opt_int("readout_us", 1, 200_000),
        # Like the detector's blocks, checked whenever it is written, whichever backend is selected.
        rtsp=_rtsp(s.section("rtsp")) if s.data.get("rtsp") is not None else None,
        blind=_blind(s.section("blind")),
        identity=_identity(s.section("identity")),
    )
    s.used.add("rtsp")
    if out.sensor_id is None and out.sensor_model is None:
        out = replace(out, sensor_model=CameraConfig.sensor_model)
    if out.sensor_id is not None and "sensor_model" in s.data:
        raise ConfigError(f"{s.where}: give sensor_id or sensor_model, not both")
    if out.sensor_id is not None:
        out = replace(out, sensor_model=None)
    # sensor_id, sensor_model and the forbidden lists name libcamera cameras: an RTSP camera is named by
    # its URL, so they neither select nor refuse it.
    if out.backend != "rtsp" and ((out.sensor_model or "").lower() in {m.lower() for m in out.forbidden_models} or (
            out.sensor_id is not None and out.sensor_id in out.forbidden_ids)):
        raise ConfigError(f"{s.where}: the configured camera is one the detector must never open")
    if out.width % 2 or out.height % 2:
        # picamera2 aligns sizes to even numbers (align_stream); an odd size would silently become another.
        raise ConfigError(f"{s.where}: width and height must be even")
    if out.backend == "video" and out.video_path is None:
        raise ConfigError(f"{s.where}.video_path: required for the video backend")
    if out.backend == "rtsp" and out.rtsp is None:
        raise ConfigError(f"{s.where}.rtsp: required for the rtsp backend (url, latency_ms, latency_sigma_ms)")
    if out.backend == "rtsp" and out.capture_sigma_us is not None:
        # The configured sigma replaces a source's own in every report: two declared sigmas for one
        # capture time would leave the measured one silently unused.
        raise ConfigError(f"{s.where}.capture_sigma_us: not with the rtsp backend "
                          "(rtsp.latency_sigma_ms is the capture time's sigma)")
    s.done()
    return out


def _rtsp(s: _Section) -> RtspConfig:
    for key in ("url", "latency_ms", "latency_sigma_ms"):
        if s.data.get(key) is None:
            hint = "" if key == "url" else " (measured on the bench, W4: there is no default)"
            raise ConfigError(f"{s.where}.{key}: required{hint}")
    url = s.text("url", "")
    # The messages never repeat the URL: it may carry credentials.
    if not RTSP_URL_RE.match(url):
        raise ConfigError(f"{s.where}.url: must be rtsp://<host>[:port]/<path> without spaces, quotes or '!'")
    try:
        parts = urlsplit(url)
        host, _port = parts.hostname, parts.port  # .port raises on a port that is not 0..65535
    except ValueError:
        raise ConfigError(f"{s.where}.url: not a valid URL (host or port)") from None
    if not host:
        raise ConfigError(f"{s.where}.url: must name the camera's host")
    api = s.text("transport_api", "ffmpeg", ("ffmpeg", "gstreamer"))
    pipeline = s.text("gstreamer_pipeline", "") or None
    if pipeline is not None:
        if api != "gstreamer":
            raise ConfigError(f"{s.where}.gstreamer_pipeline: only with transport_api: gstreamer")
        if len(pipeline) > MAX_GSTREAMER_PIPELINE_CHARS or "appsink" not in pipeline or not pipeline.isprintable():
            raise ConfigError(f"{s.where}.gstreamer_pipeline: one line of at most {MAX_GSTREAMER_PIPELINE_CHARS} "
                              "characters that ends in an appsink")
    out = RtspConfig(
        url=url,
        latency_ms=float(s.num("latency_ms", 0.0, 0.0, 2000.0)),
        # The API's bound on a capture sigma is 1 s (swarm/apps/reports.py MAX_CAPTURE_SIGMA_US); zero
        # would claim a network camera's time is exact.
        latency_sigma_ms=float(s.num("latency_sigma_ms", 0.0, 1.0, 1000.0)),
        transport=cast(Any, s.text("transport", "udp", ("udp", "tcp"))),
        transport_api=cast(Any, api),
        codec=cast(Any, s.text("codec", "h265", ("h264", "h265"))),
        stall_timeout_s=float(s.num("stall_timeout_s", 3.0, 0.5, 30.0)),
        max_frame_age_ms=float(s.num("max_frame_age_ms", 200.0, 10.0, 5000.0)),
        open_timeout_s=float(s.num("open_timeout_s", 5.0, 1.0, 30.0)),
        gstreamer_pipeline=pipeline,
        stream_clock_sigma_ms=(None if s.data.get("stream_clock_sigma_ms") is None
                               else float(s.num("stream_clock_sigma_ms", 0.0, 1.0, 1000.0))),
    )
    if out.stream_clock_sigma_ms is not None and out.stream_clock_sigma_ms > out.latency_sigma_ms:
        raise ConfigError(f"{s.where}.stream_clock_sigma_ms: must not be above latency_sigma_ms "
                          "(the arrival's sigma is this one plus the arrival jitter)")
    s.done()
    return out


def _names(s: _Section, key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    value = s._get(key)
    if value is None:
        return default
    if not isinstance(value, list) or not all(isinstance(x, str) and x for x in value) or len(value) > 16:
        raise ConfigError(f"{s.where}.{key}: must be a list of names")
    return tuple(value)


def _mount(s: _Section) -> MountConfig:
    out = MountConfig(s.num("roll_deg", 0.0, -180.0, 180.0), s.num("pitch_deg", 0.0, -90.0, 90.0),
                      s.num("yaw_deg", 0.0, -180.0, 180.0), s.num("tolerance_deg", 1.0, 0.1, 10.0))
    s.done()
    return out


def _intrinsics(s: _Section) -> IntrinsicsConfig:
    source = s.text("source", "node", ("node", "config"))
    if source == "node":
        s.done()
        return IntrinsicsConfig()
    dist = s._get("distortion") or []
    if not isinstance(dist, list) or len(dist) not in (0, 4, 5) or not all(
            isinstance(v, int | float) and not isinstance(v, bool) for v in dist):
        raise ConfigError(f"{s.where}.distortion: 4 or 5 numbers (k1 k2 p1 p2 [k3])")
    out = IntrinsicsConfig(
        "config", s.num("width_px", 0, 64, 10_000, integer=True), s.num("height_px", 0, 64, 10_000, integer=True),
        s.num("fx_px", 0.0, 1.0, 1e5), s.num("fy_px", 0.0, 1.0, 1e5),
        s.num("cx_px", 0.0, 0.0, 1e4), s.num("cy_px", 0.0, 0.0, 1e4), tuple(float(v) for v in dist))
    if not all(k in s.data for k in ("width_px", "height_px", "fx_px", "fy_px", "cx_px", "cy_px")):
        raise ConfigError(f"{s.where}: source config needs width_px, height_px, fx_px, fy_px, cx_px, cy_px")
    s.done()
    return out


def _detector(s: _Section) -> DetectorConfig:
    backend = s.text("backend", "mock", ("hailo", "mock"))
    h = s.section("hailo")
    labels = h._get("labels") or []
    if not isinstance(labels, list) or not all(isinstance(x, str) and x for x in labels) or len(labels) > 1000:
        raise ConfigError(f"{h.where}.labels: must be a list of class names")
    if len(set(labels)) != len(labels):
        raise ConfigError(f"{h.where}.labels: a class name is repeated")
    hef = cast(Path, h.path("hef", HailoConfig.hef))
    score = None if h.data.get("score_threshold") is None else h.num("score_threshold", 0.4, 0.01, 1.0)
    h.used.add("score_threshold")
    pin = h.text("hef_sha256", "") or None
    if pin is not None and not re.fullmatch(r"[0-9a-f]{64}", pin):
        raise ConfigError(f"{h.where}.hef_sha256: 64 lower-case hex digits (sha256sum of the .hef)")
    hailo = HailoConfig(hef, tuple(labels), score, h.opt_int("pad_value", 0, 255), pin,
                        h.num("max_detections", 100, 1, 1000, integer=True), h.flag("allow_stock_model", False))
    h.done()
    m = s.section("mock")
    mock = MockConfig(m.text("label", "target"), m.num("confidence", 0.9, 0.0, 1.0),
                      m.num("every_n", 1, 1, 1000, integer=True))
    m.done()
    out = DetectorConfig(cast(Any, backend), hailo, mock, s.num("failure_streak", 5, 1, 1000, integer=True),
                         _recovery(s.section("recovery")))
    s.done()
    return out


def _recovery(s: _Section) -> RecoveryConfig:
    d = RecoveryConfig()
    out = RecoveryConfig(
        s.flag("enabled", d.enabled),
        s.num("after_open_failures", d.after_open_failures, 1, 100, integer=True),
        s.num("max_attempts", d.max_attempts, 1, 10, integer=True),
        float(s.num("backoff_s", d.backoff_s, 1.0, 3600.0)),
        float(s.num("backoff_max_s", d.backoff_max_s, 1.0, 86400.0)),
        float(s.num("step_timeout_s", d.step_timeout_s, 1.0, 120.0)),
        float(s.num("device_wait_s", d.device_wait_s, 0.5, 120.0)),
        s.num("max_busy", d.max_busy, 1, 100, integer=True),
        float(s.num("reask_after_s", d.reask_after_s, 30.0, 3600.0)),
    )
    s.done()
    if out.backoff_max_s < out.backoff_s:
        raise ConfigError(f"{s.where}.backoff_max_s: must not be below backoff_s ({out.backoff_s:g})")
    return out


def _reports(s: _Section) -> ReportsConfig:
    # Only kinds API v2 already defines; the mapping module implements bearing_sighting.v1.
    kind = s.text("kind", "bearing_sighting.v1", ("bearing_sighting.v1",))
    raw = s._get("subjects") or {}
    if not isinstance(raw, dict) or not raw or len(raw) > MAX_SUBJECTS:
        raise ConfigError(f"{s.where}.subjects: map each detector label to a mission subject (1..{MAX_SUBJECTS})")
    for label, subject in raw.items():
        if not isinstance(label, str) or not label or not isinstance(subject, str) or not SUBJECT_RE.match(subject):
            raise ConfigError(f"{s.where}.subjects: {label!r} -> {subject!r}: subjects match {SUBJECT_RE.pattern}")
    c = s.section("confirm")
    confirm = ConfirmConfig(count=c.num("count", ConfirmConfig.count, 1, 10, integer=True),
                            window_s=float(c.num("window_s", ConfirmConfig.window_s, 0.1, 10.0)),
                            gate=float(c.num("gate", ConfirmConfig.gate, 0.01, 1.0)))
    c.done()
    out = ReportsConfig(
        kind=kind,
        subjects=dict(raw),
        min_confidence=s.num("min_confidence", ReportsConfig.min_confidence, 0.0, 1.0),
        ttl_s=s.num("ttl_s", ReportsConfig.ttl_s, 1, 255, integer=True),
        min_interval_s=s.num("min_interval_s", 2.0, 0.5, 60.0),
        pose_wait_ms=s.num("pose_wait_ms", ReportsConfig.pose_wait_ms, 0, 2000, integer=True),
        max_age_s=s.num("max_age_s", 5.0, 0.5, 60.0),
        max_retry_s=s.num("max_retry_s", 15.0, 1.0, 255.0),
        airframe_mask=_airframe_mask(s),
        confirm=confirm,
        min_height_m=None if s.data.get("min_height_m") is None else float(s.num("min_height_m", 0.0, 0.0, 500.0)),
    )
    s.used.add("min_height_m")
    s.done()
    return out


def _rects(raw: object, where: str) -> tuple[tuple[float, float, float, float], ...] | None:
    """A list of [x0, y0, x1, y1] fractions of the picture, or None when not given."""
    if raw is None:
        return None
    if not isinstance(raw, list) or len(raw) > MAX_MASK_REGIONS:
        raise ConfigError(f"{where}: must be a list of at most {MAX_MASK_REGIONS} rectangles")
    out = []
    for n, rect in enumerate(raw):
        if (not isinstance(rect, list) or len(rect) != 4
                or not all(isinstance(v, int | float) and not isinstance(v, bool) for v in rect)
                or not (0.0 <= rect[0] < rect[2] <= 1.0 and 0.0 <= rect[1] < rect[3] <= 1.0)):
            raise ConfigError(f"{where}[{n}]: [x0, y0, x1, y1] as fractions of the picture, "
                              "0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
        out.append((float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])))
    return tuple(out)


def _airframe_mask(s: _Section) -> tuple[MaskRegion, ...]:
    raw = s._get("airframe_mask") or []
    where = f"{s.where}.airframe_mask"
    if not isinstance(raw, list) or len(raw) > MAX_MASK_REGIONS:
        raise ConfigError(f"{where}: must be a list of at most {MAX_MASK_REGIONS} regions")
    out = []
    for n, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ConfigError(f"{where}[{n}]: must be a mapping with `rect`")
        r = _Section(item, f"{where}[{n}]")
        rect = r._get("rect")
        if (not isinstance(rect, list) or len(rect) != 4
                or not all(isinstance(v, int | float) and not isinstance(v, bool) for v in rect)
                or not (0.0 <= rect[0] < rect[2] <= 1.0 and 0.0 <= rect[1] < rect[3] <= 1.0)):
            raise ConfigError(f"{r.where}.rect: [x0, y0, x1, y1] as fractions of the picture, "
                              "0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
        lo = None if r.data.get("pitch_min_deg") is None else float(r.num("pitch_min_deg", 0.0, -90.0, 90.0))
        hi = None if r.data.get("pitch_max_deg") is None else float(r.num("pitch_max_deg", 0.0, -90.0, 90.0))
        r.used.update(("pitch_min_deg", "pitch_max_deg"))
        if lo is not None and hi is not None and lo > hi:
            raise ConfigError(f"{r.where}: pitch_min_deg is above pitch_max_deg")
        out.append(MaskRegion((float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])), lo, hi,
                              r.flag("touching_edge", False)))
        r.done()
    return tuple(out)


VIDEO_FILE_SUFFIXES = (".ts", ".mp4")


def _udp_target(s: _Section) -> str | None:
    """`<IPv4>:<port>` of the one ground station, or None. A unicast address only: a broadcast or multicast
    target would put the video on every port of the link, and a name would need a resolver in flight."""
    value = s.text("udp_target", "")
    if not value:
        return None
    host, sep, port_text = value.rpartition(":")
    try:
        address = ipaddress.IPv4Address(host)
        port = int(port_text) if sep and port_text.isdecimal() else -1
    except ValueError:
        raise ConfigError(f"{s.where}.udp_target: must be <IPv4 address>:<port>") from None
    if not 1024 <= port <= 65535:
        raise ConfigError(f"{s.where}.udp_target: must be <IPv4 address>:<port>, port 1024..65535")
    if address.is_multicast or address.is_unspecified or address.is_reserved or value.endswith(".255:" + port_text):
        raise ConfigError(f"{s.where}.udp_target: must be one station's unicast address")
    return f"{address}:{port}"


def _video_out(s: _Section) -> VideoOutConfig:
    """Checked whole whenever the block is written, enabled or not (a typo must not wait for the demo)."""
    sink = s.text("sink", "rtsp", ("rtsp", "file", "udp"))
    url = s.text("url", VideoOutConfig.url)
    try:
        parts = urlsplit(url)
        host, _port = parts.hostname, parts.port  # .port raises on a port that is not 0..65535
    except ValueError:
        raise ConfigError(f"{s.where}.url: not a valid URL (host or port)") from None
    # Loopback only, and no credentials (the URL is on the encoder's command line, which `ps` shows): the
    # RTSP server on this Pi is what the video link reaches, and it decides who may read.
    if (not RTSP_URL_RE.match(url) or host not in ("127.0.0.1", "localhost", "::1") or parts.username is not None
            or parts.password is not None or parts.path in ("", "/")):
        raise ConfigError(f"{s.where}.url: must be rtsp://127.0.0.1:<port>/<path> (the RTSP server on this Pi), "
                          "without credentials")
    path = s.path("path", None)
    if path is not None and (path.suffix not in VIDEO_FILE_SUFFIXES or not str(path).isprintable()):
        raise ConfigError(f"{s.where}.path: must end in {' or '.join(VIDEO_FILE_SUFFIXES)}")
    if sink == "file" and path is None:
        raise ConfigError(f"{s.where}.path: required for the file sink")
    udp_target = _udp_target(s)
    if sink == "udp" and udp_target is None:
        raise ConfigError(f"{s.where}.udp_target: required for the udp sink")
    out = VideoOutConfig(
        enabled=s.flag("enabled", False),
        sink=cast(Any, sink),
        url=url,
        path=path,
        udp_target=udp_target,
        width=s.num("width", 1280, 64, 1920, integer=True),
        height=s.num("height", 720, 64, 1080, integer=True),
        fps=s.num("fps", 15, 5, 30, integer=True),
        bitrate_kbps=s.num("bitrate_kbps", 2000, 300, 6000, integer=True),
        overlay=s.flag("overlay", True),
        show_ignored=s.flag("show_ignored", True),
        max_file_mb=s.num("max_file_mb", 512, 1, 4096, integer=True),
        udp_pace_factor=float(s.num("udp_pace_factor", 1.5, 1.1, 4.0)),
        udp_queue_ms=s.num("udp_queue_ms", 250, 50, 2000, integer=True),
        udp_burst_datagrams=s.num("udp_burst_datagrams", 2, 1, 16, integer=True),
        udp_sndbuf_bytes=s.num("udp_sndbuf_bytes", 0, 0, 16 * 1024 * 1024, integer=True),
        udp_probe_ms=s.num("udp_probe_ms", 500, 100, 5000, integer=True),
    )
    # The encoder's rate buffer (a quarter second of bitrate, videoout.ffmpeg_argv) must drain at the paced rate
    # within the age bound, with MPEG-TS overhead and margin (x 1.3): otherwise every key picture is cut.
    need_ms = math.ceil(1.3 * 250 / out.udp_pace_factor)
    if out.udp_queue_ms < need_ms:
        raise ConfigError(f"{s.where}.udp_queue_ms: at least {need_ms} with udp_pace_factor {out.udp_pace_factor:g} "
                          "(a key picture must leave within the bound)")
    if 0 < out.udp_sndbuf_bytes < 65536:
        raise ConfigError(f"{s.where}.udp_sndbuf_bytes: 0 (automatic) or at least 65536")
    if out.width % 2 or out.height % 2:
        raise ConfigError(f"{s.where}: width and height must be even (H.264 4:2:0)")
    s.done()
    return out


def _ipv4(s: _Section, key: str, default: str | None) -> str | None:
    """One station's IPv4 address as a literal, or the default."""
    value = s.text(key, "")
    if not value:
        return default
    try:
        address = ipaddress.IPv4Address(value)
    except ValueError:
        raise ConfigError(f"{s.where}.{key}: must be an IPv4 address") from None
    if address.is_multicast or address.is_unspecified or address.is_reserved:
        raise ConfigError(f"{s.where}.{key}: must be one station's unicast address")
    return str(address)


def _gimbal(s: _Section, camera: CameraConfig) -> GimbalConfig:
    for key in ("mode", "pitch_deg"):
        if s.data.get(key) is None:
            raise ConfigError(f"{s.where}.{key}: required (remove the gimbal section to leave the gimbal alone)")
    recheck = float(s.num("recheck_s", GimbalConfig.recheck_s, 0.0, 600.0))
    if 0.0 < recheck < 5.0:
        raise ConfigError(f"{s.where}.recheck_s: 0 (off) or 5..600")
    out = GimbalConfig(
        mode=cast(Any, s.text("mode", "", GIMBAL_MODES)),
        # The A8 mini's mechanical range (siyi.PITCH_MIN_DEG..PITCH_MAX_DEG).
        pitch_deg=float(s.num("pitch_deg", 0.0, -90.0, 25.0)),
        host=cast(str, _ipv4(s, "host", GimbalConfig.host)),
        port=s.num("port", GimbalConfig.port, 1, 65535, integer=True),
        bind=_ipv4(s, "bind", None),
        timeout_s=float(s.num("timeout_s", GimbalConfig.timeout_s, 0.1, 5.0)),
        retries=s.num("retries", GimbalConfig.retries, 0, 5, integer=True),
        settle_s=float(s.num("settle_s", GimbalConfig.settle_s, 1.0, 15.0)),
        tolerance_deg=float(s.num("tolerance_deg", GimbalConfig.tolerance_deg, 0.5, 10.0)),
        recheck_s=recheck,
        angle_check=cast(Any, s.text("angle_check", GimbalConfig.angle_check, GIMBAL_ANGLE_CHECKS)),
        angle_tolerance_deg=float(s.num("angle_tolerance_deg", GimbalConfig.angle_tolerance_deg, 2.0, 20.0)),
        # Not stated: resolved below from the mode (ignore in follow, judge otherwise).
        confirm_yaw=cast(Any, s.text("confirm_yaw", "", GIMBAL_CONFIRM_YAW)),
        tilt=_gimbal_tilt(s.section("tilt")),
        attitude_stream=_gimbal_attitude_stream(s.section("attitude_stream")),
    )
    s.done()
    if not out.confirm_yaw:
        out = replace(out, confirm_yaw="ignore" if out.mode == "follow" else "judge")
    elif out.confirm_yaw == "ignore" and out.mode != "follow":
        # In lock the yaw is held against the earth and is part of where the camera looks; in fpv nothing is judged.
        raise ConfigError(f"{s.where}.confirm_yaw: ignore needs mode follow, not {out.mode}")
    tilt, stated = out.tilt, (s.data.get("tilt") or {}).get("dynamic")
    problem = ""
    if out.mode != "follow":
        # Only in follow is the pitch against the horizon and its read-back a confirmation (siyi_pointing.py);
        # the node turns a tilting camera's bearings only for one it declares stabilised.
        problem = f"{s.where}.tilt.dynamic: needs mode follow, not {out.mode}"
    elif not tilt.min_pitch_deg <= out.pitch_deg <= tilt.max_pitch_deg:
        problem = (f"{s.where}.pitch_deg: {out.pitch_deg:g} is outside tilt.min_pitch_deg..max_pitch_deg "
                   f"({tilt.min_pitch_deg:g}..{tilt.max_pitch_deg:g}): it is the pitch to start at and to fall back to")
    if stated is True and problem:
        raise ConfigError(problem)
    if stated is None:
        # Not stated: on where it can work, and a gimbal it cannot work for is kept as it always was (no file
        # needs editing after an update). A follow gimbal left static says why (the start log, the status file).
        on = TILT_DYNAMIC_BY_DEFAULT
        out = replace(out, tilt=replace(tilt, dynamic=on and not problem,
                                        inactive=problem if on and out.mode == "follow" else ""))
    if out.attitude_stream.enabled and not out.attitude_stream.record_only and out.mode != "follow":
        # The node turns only a camera it declares stabilised (follow) with a measured yaw; fpv is fixed to the nose.
        raise ConfigError(f"{s.where}.attitude_stream.record_only: false needs mode follow, not {out.mode}")
    mount = camera.mount
    if out.mode in ("fpv", "follow") and abs(mount.pitch_deg - out.pitch_deg) > GIMBAL_MOUNT_MARGIN_DEG:
        # In fpv the camera is fixed to the airframe at the gimbal's pitch; in follow the gimbal holds that pitch
        # against the horizon and the node must declare the mount as stabilised (gimbal_stabilisation). Either
        # way the mount is what the node turns every bearing with: the two describing different angles is a
        # wrong bearing without an error.
        raise ConfigError(f"{s.where}.pitch_deg: {out.pitch_deg:g} but camera.mount.pitch_deg is "
                          f"{mount.pitch_deg:g}: in {out.mode} the gimbal's pitch is the camera's mount pitch (within "
                          f"{GIMBAL_MOUNT_MARGIN_DEG:g} deg)")
    return out


GIMBAL_STREAM_RATES_HZ = (2, 4, 5, 10, 20, 50, 100)  # siyi.STREAM_FREQUENCY_HZ without 0 (tests keep them equal)


def _gimbal_attitude_stream(s: _Section) -> GimbalAttitudeStreamConfig:
    d = GimbalAttitudeStreamConfig
    rate = s.num("rate_hz", d.rate_hz, 2, 100, integer=True)
    if rate not in GIMBAL_STREAM_RATES_HZ:
        raise ConfigError(f"{s.where}.rate_hz: one of {', '.join(str(r) for r in GIMBAL_STREAM_RATES_HZ)} "
                          "(the SIYI SDK document's 0x25 rates)")
    out = GimbalAttitudeStreamConfig(
        enabled=s.flag("enabled", d.enabled),
        record_only=s.flag("record_only", d.record_only),
        rate_hz=rate,
        latency_ms=float(s.num("latency_ms", d.latency_ms, 0.0, 500.0)),
        yaw_frame=cast(Any, s.text("yaw_frame", "", ("base", "earth")) or None),
        yaw_positive=cast(Any, s.text("yaw_positive", "", ("right", "left")) or None),
        stale_after_s=float(s.num("stale_after_s", d.stale_after_s, 0.2, 30.0)),
        history_s=float(s.num("history_s", d.history_s, 1.0, 30.0)),
        max_gap_ms=float(s.num("max_gap_ms", d.max_gap_ms, 10.0, 2000.0)),
        max_extrapolation_ms=float(s.num("max_extrapolation_ms", d.max_extrapolation_ms, 0.0, 500.0)),
        record_raw=s.flag("record_raw", d.record_raw),
    )
    s.done()
    if out.stale_after_s * out.rate_hz < 3.0:
        raise ConfigError(f"{s.where}.stale_after_s: at least three sample periods ({3.0 / out.rate_hz:g} s at "
                          f"{out.rate_hz} Hz)")
    if out.enabled and not out.record_only:
        # Neither is guessed: a wrong frame or sign is a wrong bearing without any error.
        for key in ("yaw_frame", "yaw_positive"):
            if getattr(out, key) is None:
                raise ConfigError(f"{s.where}.{key}: required with record_only: false (the bench test decides it: "
                                  "tools/gimbal_stream_bench.py; nothing is assumed about the real gimbal)")
    return out


def _gimbal_tilt(s: _Section) -> GimbalTiltConfig:
    out = GimbalTiltConfig(
        dynamic=s.flag("dynamic", False),  # the default when not stated is decided in _gimbal (it needs the mode)
        # Inside the A8 mini's mechanical range, and looking down: a tilt at or above the horizon finds no ground.
        min_pitch_deg=float(s.num("min_pitch_deg", GimbalTiltConfig.min_pitch_deg, -85.0, -5.0)),
        max_pitch_deg=float(s.num("max_pitch_deg", GimbalTiltConfig.max_pitch_deg, -85.0, -5.0)),
        poll_s=float(s.num("poll_s", GimbalTiltConfig.poll_s, 0.2, 10.0)),
    )
    s.done()
    if not out.min_pitch_deg < out.max_pitch_deg:
        raise ConfigError(f"{s.where}: min_pitch_deg (the steepest, e.g. -55) must be below max_pitch_deg (e.g. -30)")
    return out


def gimbal_tilt_dynamic(gimbal: GimbalConfig | None) -> bool:
    """Whether the node must declare this camera's `mount.tilt` (its tilt follows the height): the two must agree,
    or one side tilts a camera the other believes fixed (watcher.py refuses to publish then)."""
    return gimbal is not None and gimbal.tilt.dynamic


def gimbal_stabilisation(gimbal: GimbalConfig | None) -> str:
    """What the node must declare as this camera's `mount.stabilised` (GET /api/v2/self/cameras) for its bearings to
    be right with the gimbal as this service keeps it.

    - no `gimbal:` section, or `fpv`: "none", the camera is fixed to the airframe (the node's default);
    - `follow`: "pitch_roll", pitch and roll are held against the horizon and the heading follows the airframe;
    - `lock`: "lock", which no node declares: the gimbal also holds its heading against the earth, the node cannot
      know where the camera points, so no bearing is published in that mode (video and detection carry on)."""
    if gimbal is None or gimbal.mode == "fpv":
        return "none"
    return "pitch_roll" if gimbal.mode == "follow" else "lock"


MAX_GUIDANCE_LABELS = 32  # the stream's bound on hello.labels


def _ground_gate(s: _Section) -> GroundGateConfig:
    d = GroundGateConfig
    spacing_stated = s.data.get("spacing_m") is not None
    if s.data.get("ceiling_frac") is not None and not spacing_stated:
        raise ConfigError(f"{s.where}.ceiling_frac: only with {s.where}.spacing_m (there is no ceiling without a "
                          "stated spacing, and no spacing is assumed)")
    out = GroundGateConfig(
        enabled=s.flag("enabled", d.enabled),
        chi2=float(s.num("chi2", d.chi2, 1.0, 100.0)),
        # Optional, no default: stated, it is validated as it always was; not stated (or null), there is no ceiling.
        spacing_m=float(s.num("spacing_m", 1.0, 1.0, 1000.0)) if spacing_stated else s._get("spacing_m"),
        ceiling_frac=float(s.num("ceiling_frac", d.ceiling_frac, 0.05, 2.0)),
        sigma_height_m=float(s.num("sigma_height_m", d.sigma_height_m, 0.0, 50.0)),
        climb_mps=float(s.num("climb_mps", d.climb_mps, 0.0, 20.0)),
        sigma_pitch_deg=float(s.num("sigma_pitch_deg", d.sigma_pitch_deg, 0.0, 30.0)),
        sigma_pitch_body_deg=float(s.num("sigma_pitch_body_deg", d.sigma_pitch_body_deg, 0.0, 45.0)),
        sigma_roll_deg=float(s.num("sigma_roll_deg", d.sigma_roll_deg, 0.0, 30.0)),
        pitch_drift_dps=float(s.num("pitch_drift_dps", d.pitch_drift_dps, 0.0, 30.0)),
        pitch_max_age_s=float(s.num("pitch_max_age_s", d.pitch_max_age_s, 1.0, 600.0)),
        min_depression_deg=float(s.num("min_depression_deg", d.min_depression_deg, 1.0, 60.0)),
        height_poll_s=float(s.num("height_poll_s", d.height_poll_s, 0.2, 60.0)),
        height_max_age_s=float(s.num("height_max_age_s", d.height_max_age_s, 0.5, 60.0)),
        source=s.text("source", d.source)[:300],
    )
    s.done()
    return out


def _guidance(s: _Section, reports: ReportsConfig) -> GuidanceConfig:
    out = GuidanceConfig(
        enabled=s.flag("enabled", False),
        association_gate=float(s.num("association_gate", GuidanceConfig.association_gate, 0.01, 1.0)),
        max_missed_frames=s.num("max_missed_frames", GuidanceConfig.max_missed_frames, 0, 300, integer=True),
        gate_probability=float(s.num("gate_probability", GuidanceConfig.gate_probability, 0.5, 0.999999)),
        accel_sigma=float(s.num("accel_sigma", GuidanceConfig.accel_sigma, 0.001, 100.0)),
        measurement_sigma=float(s.num("measurement_sigma", GuidanceConfig.measurement_sigma, 0.0001, 0.1)),
        velocity_sigma=float(s.num("velocity_sigma", GuidanceConfig.velocity_sigma, 0.001, 10.0)),
        lost_after_s=float(s.num("lost_after_s", GuidanceConfig.lost_after_s, 0.1, 30.0)),
        relock_gate=float(s.num("relock_gate", GuidanceConfig.relock_gate, 0.01, 1.0)),
        relock_window_s=float(s.num("relock_window_s", GuidanceConfig.relock_window_s, 0.0, 120.0)),
        velocity_horizon_s=float(s.num("velocity_horizon_s", GuidanceConfig.velocity_horizon_s, 0.0, 2.0)),
        drift_sigma=float(s.num("drift_sigma", GuidanceConfig.drift_sigma, 0.0, 1.0)),
        ego_motion=s.flag("ego_motion", GuidanceConfig.ego_motion),
        ego_scale=float(s.num("ego_scale", GuidanceConfig.ego_scale, 0.1, 1.0)),
        ego_max_features=s.num("ego_max_features", GuidanceConfig.ego_max_features, 30, 1000, integer=True),
        ego_mask=_rects(s._get("ego_mask"), f"{s.where}.ego_mask"),
        ego_budget_ms=float(s.num("ego_budget_ms", GuidanceConfig.ego_budget_ms, 0.0, 200.0)),
        opencv_threads=s.num("opencv_threads", GuidanceConfig.opencv_threads, 1, 16, integer=True),
        appearance=s.flag("appearance", GuidanceConfig.appearance),
        reacquire_min_similarity=float(s.num("reacquire_min_similarity", GuidanceConfig.reacquire_min_similarity,
                                             -1.0, 1.0)),
        size_ratio_max=float(s.num("size_ratio_max", GuidanceConfig.size_ratio_max, 1.0, 100.0)),
        template_alpha=float(s.num("template_alpha", GuidanceConfig.template_alpha, 0.01, 1.0)),
        bridge_s=float(s.num("bridge_s", GuidanceConfig.bridge_s, 0.0, 5.0)),
        bridge_min_similarity=float(s.num("bridge_min_similarity", GuidanceConfig.bridge_min_similarity, 0.0, 1.0)),
        compare_budget_frac=float(s.num("compare_budget_frac", GuidanceConfig.compare_budget_frac, 0.0, 1.0)),
        frame_age_warn_ms=float(s.num("frame_age_warn_ms", GuidanceConfig.frame_age_warn_ms, 0.0, 100.0)),
        confirm_hits=s.num("confirm_hits", GuidanceConfig.confirm_hits, 1, 10, integer=True),
        confirm_window=s.num("confirm_window", GuidanceConfig.confirm_window, 1, 20, integer=True),
        ground_gate=_ground_gate(s.section("ground_gate")),
    )
    s.done()
    if out.confirm_hits > out.confirm_window:
        raise ConfigError(f"{s.where}.confirm_hits: {out.confirm_hits} cannot be more than confirm_window "
                          f"({out.confirm_window})")
    if out.enabled and len(set(reports.subjects.values())) > MAX_GUIDANCE_LABELS:
        raise ConfigError(f"{s.where}.enabled: the stream takes at most {MAX_GUIDANCE_LABELS} different subjects "
                          "(reports.subjects)")
    if out.ground_gate.enabled and not out.ego_motion:
        # A dependent option, refused like `gimbal.tilt.dynamic` without follow: the ground check judges a box against
        # the place the measured camera motion carried the track to; with the measure off it has no prior and could
        # only ever answer "unavailable" (before 2026-12-20 it refused the true target pad instead).
        raise ConfigError(f"{s.where}.ground_gate.enabled: needs {s.where}.ego_motion (the ground check compares a box "
                          "with the place the camera's measured motion carried the target pad to)")
    return out


def parse(data: object) -> Config:
    root = _Section(data, "config")
    camera = _camera(root.section("camera"))
    p = root.section("pipeline")
    pipeline = PipelineConfig(p.num("queue_size", 4, 1, 64, integer=True), p.num("max_frame_age_s", 0.5, 0.05, 10.0))
    p.done()
    st = root.section("status")
    status = StatusConfig(
        # An explicit `path: null` turns the status file off; a missing key keeps the default.
        st.path("path", None) if "path" in st.data else StatusConfig.path,
        st.num("interval_s", 2.0, 0.5, 60.0),
        st.num("min_free_mb", 8, 1, 10_000, integer=True),
        st.num("hang_timeout_s", 30.0, 5.0, 600.0),
    )
    st.done()
    reports = _reports(root.section("reports"))
    config = Config(
        node=_node(root.section("node")),
        camera=camera,
        detector=_detector(root.section("detector")),
        pipeline=pipeline,
        reports=reports,
        status=status,
        video_out=_video_out(root.section("video_out")),
        gimbal=_gimbal(root.section("gimbal"), camera) if root.data.get("gimbal") is not None else None,
        guidance=_guidance(root.section("guidance"), reports),
        log_level=cast(Any, root.text("log_level", "INFO", ("DEBUG", "INFO", "WARNING", "ERROR"))),
    )
    root.used.add("gimbal")
    root.done()
    _refuse_stock_model(config)
    return config


def _refuse_stock_model(config: Config) -> None:
    """The stock COCO model on a drone: a person or a car would be published as a landing pad. Refused at
    `--check` and at start (exit 2), unless the config says it is a bench test (allow_stock_model).

    Only the stock model is refused, by its path or file name, or a configured label set that is COCO's 80
    classes: a partner's own model may well have classes named person, car or boat. (The stock HEF's
    sha256 is not pinned here: it was not available to verify.) The Hailo backend refuses at open what
    the config cannot see: a model whose labels resolve to COCO (an 80-class HEF without metadata.yaml),
    and the stock HEF renamed, by its content (hailo.stock_signature)."""
    d = config.detector
    if d.backend != "hailo" or d.hailo.allow_stock_model:
        return
    hint = ("set detector.hailo.hef to the team's model (deploy/config.targets_rgb_640.yaml); "
            "detector.hailo.allow_stock_model: true is for a bench test only")
    if d.hailo.hef == STOCK_HEF or d.hailo.hef.name == STOCK_HEF.name:
        raise ConfigError(f"config.detector.hailo.hef: {d.hailo.hef} is the stock COCO model, "
                          f"not a target detector: {hint}")
    if tuple(d.hailo.labels) == COCO:
        raise ConfigError(f"config.detector.hailo.labels: the 80 COCO classes (people, vehicles, animals) are "
                          f"never the mission's targets: {hint}")


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that refuses a repeated key (PyYAML keeps the last one silently)."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise ConfigError(f"duplicate key {key!r} (line {key_node.start_mark.line + 1})")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def load(path: Path) -> Config:
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise ConfigError(f"{path}: {error.strerror}") from None
    if len(raw) > MAX_CONFIG_BYTES:
        raise ConfigError(f"{path}: larger than {MAX_CONFIG_BYTES} bytes")
    try:
        data = yaml.load(raw, Loader=_StrictLoader)  # a SafeLoader subclass
    except yaml.YAMLError as error:
        raise ConfigError(f"{path}: not valid YAML ({error})") from None
    return parse(data)
