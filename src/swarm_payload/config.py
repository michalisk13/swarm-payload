"""The one YAML configuration file, validated whole at start into frozen dataclasses.

Every key is known: an unknown or misspelt key is refused (never ignored), every number has a range.
There are no environment-variable overrides; the file is the configuration.
"""

from __future__ import annotations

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


@dataclass(frozen=True)
class CameraConfig:
    backend: Literal["picamera2", "video", "synthetic"] = "synthetic"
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
class DetectorConfig:
    backend: Literal["hailo", "mock"] = "mock"
    hailo: HailoConfig = field(default_factory=HailoConfig)
    mock: MockConfig = field(default_factory=MockConfig)
    failure_streak: int = 5  # consecutive failures that make the detector degraded and reopen it


@dataclass(frozen=True)
class PipelineConfig:
    queue_size: int = 4
    max_frame_age_s: float = 0.5  # a frame waiting longer than this (receipt time) is dropped, counted


@dataclass(frozen=True)
class ReportsConfig:
    kind: str = "bearing_sighting.v1"
    subjects: dict[str, str] = field(default_factory=dict)  # detector label -> mission subject
    min_confidence: float = 0.5
    ttl_s: int = 20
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


@dataclass(frozen=True)
class StatusConfig:
    path: Path | None = Path("/run/swarm-payload/status.json")
    interval_s: float = 2.0
    min_free_mb: int = 8  # free-space floor of the status file's filesystem
    hang_timeout_s: float = 30.0  # a worker silent this long stops the systemd watchdog pings


@dataclass(frozen=True)
class Config:
    node: NodeConfig = field(default_factory=NodeConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    reports: ReportsConfig = field(default_factory=ReportsConfig)
    status: StatusConfig = field(default_factory=StatusConfig)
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


def _camera(s: _Section) -> CameraConfig:
    backend = s.text("backend", "synthetic", ("picamera2", "video", "synthetic"))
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
    )
    if out.sensor_id is None and out.sensor_model is None:
        out = replace(out, sensor_model=CameraConfig.sensor_model)
    if out.sensor_id is not None and "sensor_model" in s.data:
        raise ConfigError(f"{s.where}: give sensor_id or sensor_model, not both")
    if out.sensor_id is not None:
        out = replace(out, sensor_model=None)
    if (out.sensor_model or "").lower() in {m.lower() for m in out.forbidden_models} or (
            out.sensor_id is not None and out.sensor_id in out.forbidden_ids):
        raise ConfigError(f"{s.where}: the configured camera is one the detector must never open")
    if out.width % 2 or out.height % 2:
        # picamera2 aligns sizes to even numbers (align_stream); an odd size would silently become another.
        raise ConfigError(f"{s.where}: width and height must be even")
    if out.backend == "video" and out.video_path is None:
        raise ConfigError(f"{s.where}.video_path: required for the video backend")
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
    out = DetectorConfig(cast(Any, backend), hailo, mock, s.num("failure_streak", 5, 1, 1000, integer=True))
    s.done()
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
    out = ReportsConfig(
        kind=kind,
        subjects=dict(raw),
        min_confidence=s.num("min_confidence", 0.5, 0.0, 1.0),
        ttl_s=s.num("ttl_s", 20, 1, 255, integer=True),
        min_interval_s=s.num("min_interval_s", 2.0, 0.5, 60.0),
        pose_wait_ms=s.num("pose_wait_ms", ReportsConfig.pose_wait_ms, 0, 2000, integer=True),
        max_age_s=s.num("max_age_s", 5.0, 0.5, 60.0),
        max_retry_s=s.num("max_retry_s", 15.0, 1.0, 255.0),
    )
    s.done()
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
    config = Config(
        node=_node(root.section("node")),
        camera=camera,
        detector=_detector(root.section("detector")),
        pipeline=pipeline,
        reports=_reports(root.section("reports")),
        status=status,
        log_level=cast(Any, root.text("log_level", "INFO", ("DEBUG", "INFO", "WARNING", "ERROR"))),
    )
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
