"""YOLOv8 on the Hailo-8 through HailoRT 4.23 (`hailo_platform`, Raspberry Pi OS package python3-hailort).

Hardware facts this relies on (measured with `hailortcli parse-hef` on the drones, HailoRT 4.23): the
stock `yolov8s_h8.hef` takes UINT8 NHWC 640x640x3 RGB and has NMS on the chip (`yolov8_nms_postprocess`,
FLOAT32, NMS by class, 80 COCO classes); the team's `targets_rgb_640` has the same output with its own
classes. A row is [y_min, x_min, y_max, x_max, score] in 0..1 of the network input, **y first**.

Who knows what (as the prototype that flew settled it, live/apps/yolo.py):

- how many classes: the HEF (`nms_shape.number_of_classes`), the binary that actually runs;
- what they are called: `metadata.yaml` beside the HEF (the Ultralytics export's `names`), or the
  config's `labels`, which must then agree with it; the HEF holds no names;
- the score the chip already cut at: `nms_config.json` beside the HEF (`nms_scores_th`), the host
  threshold unless the config sets one;
- the letterbox fill: 114, the Ultralytics convention the weights were trained with (the prototype's
  PAD_VALUE), unless the config or `metadata.yaml` `letterbox_pad` says otherwise.

HailoRT 4.23 specifics, from its Python source (pyhailort.py):

- `VDevice()` defaults to the ROUND_ROBIN scheduler (hailort_defaults.cpp). Under the scheduler,
  `ConfiguredNetwork.activate()` is deprecated, does nothing and warns "On future versions this call will
  raise an error"; InferVStreams runs scheduled without it. So activate() is called only when the
  VDevice was created with scheduling NONE.
- `InferVStreams.infer` returns, per NMS output, a list (batch) of lists (classes) of (n, 5) arrays,
  empty classes as (0, 5) (`output_raw_buffer_to_nms_format`). Wrapped as numpy arrays the ragged lists
  become dtype=object arrays; a single-class model measured on the Pi gives [batch][class]. All of
  these are accepted (`nms_rows`); anything else is refused, never guessed.

NOT YET RUN ON HARDWARE from this repository: bench tests T3 (the .hef on 4.23) and T4 (parity with the
prototype) verify it on a Pi with /dev/hailo0.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .coco import COCO, STOCK_HEF, STOCK_INPUT, STOCK_NETWORK_GROUP
from .config import HailoConfig
from .logs import log
from .model import Detection, Frame

LOG = logging.getLogger("swarm_payload.hailo")

SUPPORTED_HAILORT = "4.23.0"
PAD_VALUE = 114
DEFAULT_SCORE = 0.4
NORM_MAX = 1.5  # a normalised box never exceeds this: above it the output is in network pixels
MAX_SIDECAR_BYTES = 1024 * 1024

Row = tuple[int, float, float, float, float, float]  # class id, y_min, x_min, y_max, x_max, score


class ModelFileError(ValueError):
    """The model's files are inconsistent with each other or with the config: refused at open."""


# --- letterbox -------------------------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Letterbox:
    """Frame (w x h) -> network canvas (net_w x net_h), aspect kept, centred: the frame's w x h pixels are
    resized onto nw x nh canvas pixels at (dx, dy). The inverse takes the padding off first and the
    scale second: x = (x_net - dx) * w / nw."""

    w: int
    h: int
    net_w: int
    net_h: int
    nw: int
    nh: int
    dx: int
    dy: int


def letterbox(w: int, h: int, net_w: int, net_h: int) -> Letterbox:
    if min(w, h, net_w, net_h) <= 0:
        raise ValueError(f"bad letterbox sizes {w}x{h} -> {net_w}x{net_h}")
    scale = min(net_w / w, net_h / h)
    nw, nh = min(net_w, max(1, round(w * scale))), min(net_h, max(1, round(h * scale)))
    return Letterbox(w, h, net_w, net_h, nw, nh, (net_w - nw) // 2, (net_h - nh) // 2)


def to_frame_box(lb: Letterbox, y0: float, x0: float, y1: float, x1: float) -> tuple[float, float, float, float] | None:
    """A normalised network box (y first) -> (x_min, y_min, x_max, y_max) in frame pixels, clipped to the
    frame; None when not finite or empty after clipping (a box inside the padding)."""
    if not all(math.isfinite(v) for v in (y0, x0, y1, x1)):
        return None
    # Per axis the exact inverse of the resize is w / nw (not 1 / scale: nw is scale * w rounded).
    kx, ky = lb.w / lb.nw, lb.h / lb.nh
    xa, xb = sorted(((x0 * lb.net_w - lb.dx) * kx, (x1 * lb.net_w - lb.dx) * kx))
    ya, yb = sorted(((y0 * lb.net_h - lb.dy) * ky, (y1 * lb.net_h - lb.dy) * ky))
    box = (min(max(xa, 0.0), lb.w), min(max(ya, 0.0), lb.h), min(max(xb, 0.0), lb.w), min(max(yb, 0.0), lb.h))
    return box if box[2] > box[0] and box[3] > box[1] else None


# --- NMS output --------------------------------------------------------------------------------------------

def _length(o: Any) -> int | None:
    if isinstance(o, str | bytes):
        return None
    try:
        return len(o)
    except (TypeError, ValueError):
        return None


def _class_block(x: Any) -> Any:
    """One class' boxes as an (n, 5) float array, or None when `x` is not one."""
    import numpy as np  # noqa: PLC0415

    if isinstance(x, list | tuple) and len(x) == 0:
        return np.empty((0, 5), dtype=np.float32)
    if not isinstance(x, np.ndarray) or x.dtype == object or not np.issubdtype(x.dtype, np.number):
        return None
    if x.size == 0:
        return np.empty((0, 5), dtype=np.float32)
    if x.ndim == 2 and x.shape[1] == 5:
        return x
    if x.ndim == 1 and x.size % 5 == 0:
        return x.reshape(-1, 5)
    return None


def nms_rows(output: Any, classes: int) -> list[Row]:
    """HailoRT's NMS-by-class output for one frame -> rows (class id, y_min, x_min, y_max, x_max, score).

    Accepted, as HailoRT 4.23 and the prototype define them: a sequence of `classes` blocks, each (n, 5)
    or a flat multiple of 5 or empty; the same inside batch wrappers of length 1 (lists, or dtype=object
    arrays of the ragged blocks); a padded (classes, max_boxes, 5) array; for a single-class model the
    [batch][class] double wrapper (measured on the Pi) and a bare (n, 5) block. Empty is not an error
    (nothing in view). Anything else raises ValueError, never a guessed box."""
    import numpy as np  # noqa: PLC0415

    if classes < 1:
        raise ValueError("the model has no classes")
    obj = output
    for _ in range(4):  # peel batch wrappers of length 1 (a length-1 sequence of a 1-class model is ambiguous)
        if isinstance(obj, np.ndarray) and obj.dtype != object and obj.size == 0:
            return []
        if classes == 1 and _class_block(obj) is not None:
            obj = [obj]  # a bare block of the one class
            break
        n = _length(obj)
        if n == 1 and (classes != 1 or _class_block(obj[0]) is None):
            inner = obj[0]
            if _length(inner) is None:
                break
            obj = inner
            continue
        break
    if isinstance(obj, np.ndarray) and obj.dtype != object and obj.ndim == 3 and obj.shape[0] == classes \
            and obj.shape[2] == 5:
        obj = list(obj)  # padded (classes, max_boxes, 5): empty slots have score 0 and are filtered later
    if _length(obj) != classes:
        raise ValueError(f"unrecognised NMS output: {type(obj).__name__} {getattr(obj, 'shape', '')} "
                         f"of length {_length(obj)}, expected {classes} classes")
    rows: list[Row] = []
    for class_id in range(classes):
        block = _class_block(obj[class_id])
        if block is None:
            raise ValueError(f"unrecognised NMS block for class {class_id}: "
                             f"{type(obj[class_id]).__name__} {getattr(obj[class_id], 'shape', '')}")
        for y0, x0, y1, x1, score in block.tolist():
            rows.append((class_id, y0, x0, y1, x1, score))
    return rows


# --- the model's own files ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelFiles:
    names: tuple[str, ...] | None  # metadata.yaml `names`, index == class id
    declared_classes: int | None  # nms_config.json `classes`
    onchip_score: float | None  # nms_config.json `nms_scores_th`
    pad_value: int | None  # metadata.yaml `letterbox_pad` (our key: the partner states the fill)
    found: tuple[str, ...]  # which files were there


def _read_small(path: Path) -> str | None:
    try:
        with path.open("rb") as f:
            data = f.read(MAX_SIDECAR_BYTES + 1)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise ModelFileError(f"{path}: {error.strerror}") from None
    if len(data) > MAX_SIDECAR_BYTES:
        raise ModelFileError(f"{path}: larger than {MAX_SIDECAR_BYTES} bytes")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise ModelFileError(f"{path}: not UTF-8 text") from None


def _names(raw: Any, where: Path) -> tuple[str, ...]:
    """Ultralytics `names`: {0: a, 1: b} or [a, b]. Ids must be exactly 0..n-1; nothing is guessed."""
    if isinstance(raw, list) and raw and all(isinstance(n, str) and n for n in raw):
        names = tuple(raw)
    elif isinstance(raw, dict) and raw and all(isinstance(k, int) and not isinstance(k, bool) for k in raw) \
            and all(isinstance(v, str) and v for v in raw.values()):
        if sorted(raw) != list(range(len(raw))):
            raise ModelFileError(f"{where}: names ids are not 0..{len(raw) - 1}")
        names = tuple(raw[i] for i in range(len(raw)))
    else:
        raise ModelFileError(f"{where}: `names` is not a list or an id -> name mapping")
    if len(set(names)) != len(names):
        raise ModelFileError(f"{where}: a class name is repeated")
    return names


def read_model_files(hef: Path) -> ModelFiles:
    """metadata.yaml and nms_config.json beside the HEF, when there. Missing is fine (the stock HEF has
    neither); present but malformed is refused (a half-read file is worse than none)."""
    found: list[str] = []
    names: tuple[str, ...] | None = None
    pad: int | None = None
    declared: int | None = None
    onchip: float | None = None
    meta_path, nms_path = hef.with_name("metadata.yaml"), hef.with_name("nms_config.json")
    text = _read_small(meta_path)
    if text is not None:
        found.append(meta_path.name)
        try:
            meta = yaml.safe_load(text)
        except yaml.YAMLError as error:
            raise ModelFileError(f"{meta_path}: not valid YAML ({error})") from None
        if not isinstance(meta, dict):
            raise ModelFileError(f"{meta_path}: not a mapping")
        if "names" in meta:
            names = _names(meta["names"], meta_path)
        if "letterbox_pad" in meta:
            value = meta["letterbox_pad"]
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255:
                raise ModelFileError(f"{meta_path}: letterbox_pad must be 0..255")
            pad = value
    text = _read_small(nms_path)
    if text is not None:
        found.append(nms_path.name)
        try:
            nms = json.loads(text)
        except ValueError as error:
            raise ModelFileError(f"{nms_path}: not valid JSON ({error})") from None
        if not isinstance(nms, dict):
            raise ModelFileError(f"{nms_path}: not an object")
        if "classes" in nms:
            value = nms["classes"]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ModelFileError(f"{nms_path}: classes must be a positive integer")
            declared = value
        if "nms_scores_th" in nms:
            th = nms["nms_scores_th"]
            if isinstance(th, bool) or not isinstance(th, int | float) or not 0.0 <= th <= 1.0:
                raise ModelFileError(f"{nms_path}: nms_scores_th must be within 0..1")
            onchip = float(th)
    if names is not None and declared is not None and len(names) != declared:
        raise ModelFileError(f"{nms_path.name} declares {declared} classes but {meta_path.name} names "
                             f"{len(names)}: which is right cannot be guessed")
    return ModelFiles(names, declared, onchip, pad, tuple(found))


def resolve_labels(configured: tuple[str, ...], files: ModelFiles, hef_classes: int,
                   hef: Path) -> tuple[tuple[str, ...], str]:
    """The class names in model order and where they came from; refuses any disagreement."""
    if configured and files.names is not None and configured != files.names:
        raise ModelFileError(f"detector.hailo.labels {list(configured)[:8]} disagree with metadata.yaml "
                             f"{list(files.names)[:8]} (order matters: class id = position)")
    if configured:
        labels, source = configured, "config"
    elif files.names is not None:
        labels, source = files.names, "metadata.yaml"
    elif hef_classes == len(COCO):
        labels, source = COCO, "coco-80 (stock HEF)" if hef == STOCK_HEF else "coco-80 (assumed: no metadata.yaml)"
    else:
        # Known how many, not what they are called: numbered names, never COCO on a custom model.
        labels, source = tuple(f"class_{i}" for i in range(max(1, hef_classes))), "numbered (no metadata.yaml)"
    if hef_classes and hef_classes != len(labels):
        raise ModelFileError(f"the HEF has {hef_classes} classes but the labels ({source}) are {len(labels)}")
    return labels, source


def stock_signature(groups: list[str], classes: int, input_shape: tuple[int, ...]) -> bool:
    """The stock COCO model by its content (coco.STOCK_NETWORK_GROUP): its network group name, 80 NMS
    classes and a 640x640x3 input, all three. The name alone is not enough: a team model compiled from the
    same yolov8s recipe keeps the name but has its own classes, and must not be refused."""
    return STOCK_NETWORK_GROUP in groups and classes == len(COCO) and tuple(input_shape) == STOCK_INPUT


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- the detector ------------------------------------------------------------------------------------------

class HailoDetector:
    name = "hailo"

    def __init__(self, cfg: HailoConfig) -> None:
        self.cfg = cfg
        self._stack: contextlib.ExitStack | None = None
        self._pipeline: Any = None
        self.labels: tuple[str, ...] = cfg.labels
        self.net_w = self.net_h = 0
        self._classes = 0
        self.score_threshold = cfg.score_threshold or DEFAULT_SCORE
        self.pad_value = PAD_VALUE
        self._input = ""
        self._canvas: Any = None
        self._lb: Letterbox | None = None
        self.last_infer_s: float | None = None  # the inference call alone, last frame (the bench reads it)
        self.info: dict[str, Any] | None = None  # the model's identity, shown in the status file

    def open(self) -> None:
        hef_path = self.cfg.hef
        if not hef_path.is_file():
            raise FileNotFoundError(f"HEF not found: {hef_path} (stock: apt install hailo-models)")
        files = read_model_files(hef_path)
        digest = sha256_file(hef_path)
        if self.cfg.hef_sha256 is not None and digest != self.cfg.hef_sha256:
            raise ModelFileError(f"{hef_path} has sha256 {digest}, not the pinned {self.cfg.hef_sha256}")
        import cv2  # noqa: F401, PLC0415  (fail at open, not on the first frame)
        import hailo_platform  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
        from hailo_platform import (  # noqa: PLC0415
            HEF,
            ConfigureParams,
            FormatType,
            HailoSchedulingAlgorithm,
            HailoStreamInterface,
            InferVStreams,
            InputVStreamParams,
            OutputVStreamParams,
            VDevice,
        )

        version = str(getattr(hailo_platform, "__version__", "unknown"))
        stack = contextlib.ExitStack()
        try:
            hef = HEF(str(hef_path))
            inputs, outputs = hef.get_input_vstream_infos(), hef.get_output_vstream_infos()
            if len(inputs) != 1 or len(outputs) != 1:
                raise ModelFileError(f"expected one input and one NMS output, got {len(inputs)} and {len(outputs)}")
            self._input = inputs[0].name
            self.net_h, self.net_w = (int(v) for v in tuple(inputs[0].shape)[:2])
            classes = int(getattr(getattr(outputs[0], "nms_shape", None), "number_of_classes", 0) or 0)
            if not classes:
                raise ModelFileError("the HEF's output is not NMS by class (no nms_shape.number_of_classes)")
            groups = [str(g) for g in hef.get_network_group_names()]
            if stock_signature(groups, classes, tuple(inputs[0].shape)) and not self.cfg.allow_stock_model:
                # The config check sees only the path and file name, and metadata.yaml or the config's
                # labels can give this model 80 other names: its content still says what it is.
                raise ModelFileError(f"{hef_path} is the stock COCO model by its content (network group "
                                     f"{STOCK_NETWORK_GROUP!r}, 80 NMS classes, 640x640x3 input), whatever "
                                     "it is called: not a target detector (detector.hailo.allow_stock_model: "
                                     "true is for a bench test only)")
            labels_source, score_source = self._settings(files, classes)
            # VDevice is held for the whole session: re-creating it per frame costs tens of ms, and a
            # VDevice left open after an error makes the next open fail "device in use", so every
            # piece is entered on the ExitStack that close() (or the except below) unwinds.
            params = VDevice.create_params()
            scheduled = params.scheduling_algorithm != HailoSchedulingAlgorithm.NONE
            device = stack.enter_context(VDevice(params))
            configure = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
            group = device.configure(hef, configure)[0]
            in_params = InputVStreamParams.make(group, format_type=FormatType.UINT8)
            out_params = OutputVStreamParams.make(group, format_type=FormatType.FLOAT32)
            if not scheduled:  # with the scheduler (the default) activation is HailoRT's, not ours
                stack.enter_context(group.activate(group.create_params()))
            self._pipeline = stack.enter_context(InferVStreams(group, in_params, out_params))
        except BaseException:
            stack.close()
            self._pipeline = None
            raise
        self._stack = stack
        self._classes = classes
        self._canvas = np.full((self.net_h, self.net_w, 3), self.pad_value, dtype=np.uint8)
        self._lb = None
        self.info = {
            "hef": str(hef_path), "hef_sha256": digest, "hef_pinned": self.cfg.hef_sha256 is not None,
            "network_groups": groups,
            "hailort_version": version, "hailort_supported": version == SUPPORTED_HAILORT,
            "scheduler": "round-robin" if scheduled else "none", "input": [self.net_w, self.net_h],
            "classes": classes, "labels": list(self.labels)[:100], "labels_source": labels_source,
            "score_threshold": self.score_threshold, "score_source": score_source,
            "onchip_score": files.onchip_score, "pad_value": self.pad_value, "model_files": list(files.found),
            "over_cap_detections": 0, "pixel_scale_outputs": 0,
        }
        level = logging.INFO if version == SUPPORTED_HAILORT else logging.WARNING
        log(LOG, level, "hailo-open", **{k: v for k, v in self.info.items() if k != "labels"},
            labels=list(self.labels)[:20])

    def _settings(self, files: ModelFiles, classes: int) -> tuple[str, str]:
        """Labels, score threshold and pad value: the config first, then the model's files, then defaults."""
        self.labels, labels_source = resolve_labels(self.cfg.labels, files, classes, self.cfg.hef)
        if self.labels == COCO and not self.cfg.allow_stock_model:
            # The config cannot see this: an 80-class HEF without metadata.yaml (or with COCO's names) is
            # the COCO detector whatever its file is called, and its people and cars are no mission targets.
            raise ModelFileError(f"{self.cfg.hef} resolves to the 80 COCO classes ({labels_source}): not a target "
                                 "detector (detector.hailo.allow_stock_model: true is for a bench test only)")
        if self.cfg.score_threshold is not None:
            self.score_threshold, score_source = self.cfg.score_threshold, "config"
        elif files.onchip_score is not None:
            self.score_threshold, score_source = files.onchip_score, "nms_config.json"
        else:
            self.score_threshold, score_source = DEFAULT_SCORE, "default"
        self.pad_value = next(v for v in (self.cfg.pad_value, files.pad_value, PAD_VALUE) if v is not None)
        return labels_source, score_source

    def _prepare(self, image: Any) -> Letterbox:
        """Letterbox `image` (BGR) into the reused RGB canvas. The padding is filled once per geometry; each
        frame writes only the image region (one resize, one channel-reversing copy: no other buffer)."""
        import cv2  # noqa: PLC0415

        h, w = image.shape[:2]
        lb = self._lb
        if lb is None or (lb.w, lb.h) != (w, h):
            lb = self._lb = letterbox(w, h, self.net_w, self.net_h)
            self._canvas[:] = self.pad_value
        resized = cv2.resize(image, (lb.nw, lb.nh), interpolation=cv2.INTER_LINEAR)
        self._canvas[lb.dy:lb.dy + lb.nh, lb.dx:lb.dx + lb.nw] = resized[:, :, ::-1]  # B,G,R -> R,G,B
        return lb

    def detect(self, frame: Frame) -> list[Detection]:
        if self._pipeline is None or self._canvas is None:
            raise RuntimeError("hailo detector is closed")
        import numpy as np  # noqa: PLC0415

        image = frame.image
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError(f"expected an HxWx3 uint8 BGR frame, got {getattr(image, 'shape', type(image))}")
        lb = self._prepare(image)
        t0 = time.perf_counter()
        raw = self._pipeline.infer({self._input: self._canvas[np.newaxis]})
        self.last_infer_s = time.perf_counter() - t0
        if not isinstance(raw, dict) or len(raw) != 1:
            raise ValueError(f"expected one NMS output, got {type(raw).__name__} of {_length(raw)}")
        rows = nms_rows(next(iter(raw.values())), self._classes)
        info = self.info if self.info is not None else {}
        if rows and max(max(r[1:5]) for r in rows) > NORM_MAX:
            # Some HailoRT builds hand back network pixels instead of 0..1 (the prototype met both).
            info["pixel_scale_outputs"] = info.get("pixel_scale_outputs", 0) + 1
            rows = [(c, y0 / self.net_h, x0 / self.net_w, y1 / self.net_h, x1 / self.net_w, s)
                    for c, y0, x0, y1, x1, s in rows]
        out: list[Detection] = []
        for class_id, y0, x0, y1, x1, score in rows:
            if not (math.isfinite(score) and self.score_threshold <= score <= 1.0):
                continue
            box = to_frame_box(lb, y0, x0, y1, x1)
            if box is not None:
                out.append(Detection(self.labels[class_id], float(score), *box))
        if len(out) > self.cfg.max_detections:
            out.sort(key=lambda d: d.confidence, reverse=True)
            info["over_cap_detections"] = info.get("over_cap_detections", 0) + len(out) - self.cfg.max_detections
            del out[self.cfg.max_detections:]
        return out

    def close(self) -> None:
        stack, self._stack, self._pipeline = self._stack, None, None
        if stack is not None:
            stack.close()
