"""YOLOv8 on the Hailo-8 through HailoRT (`hailo_platform`, Raspberry Pi OS package python3-hailort).

Hardware facts this relies on (measured with `hailortcli parse-hef` on the drones, HailoRT 4.23):
the stock `yolov8s_h8.hef` takes UINT8 NHWC 640x640x3 RGB and has NMS on the chip
(`yolov8_nms_postprocess`, FLOAT32, NMS by class, 80 COCO classes); the team's `targets_rgb_640` has
the same output with its own classes. A row is [y_min, x_min, y_max, x_max, score] in 0..1 of the
network input, **y first**. The input size and class count come from the HEF; the class names do not
(the HEF knows how many, not what they are called), so they come from the config, and a count that
disagrees is refused at open rather than mislabelling every box.

NOT YET RUN ON HARDWARE from this repository: the call sequence follows HailoRT's 4.x Python API as
the prototype used it on the drones. Phase 2 verifies it on a Pi with /dev/hailo0.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any

from .config import HailoConfig
from .logs import log
from .model import Detection, Frame

LOG = logging.getLogger("swarm_payload.hailo")

COCO = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic_light",
    "fire_hydrant", "stop_sign", "parking_meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports_ball", "kite", "baseball_bat", "baseball_glove", "skateboard", "surfboard",
    "tennis_racket", "bottle", "wine_glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot_dog", "pizza", "donut", "cake", "chair", "couch",
    "potted_plant", "bed", "dining_table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell_phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy_bear", "hair_drier", "toothbrush",
)


class HailoDetector:
    name = "hailo"

    def __init__(self, cfg: HailoConfig) -> None:
        self.cfg = cfg
        self._stack: contextlib.ExitStack | None = None
        self._pipeline: Any = None
        self.labels: tuple[str, ...] = cfg.labels
        self.net_w = self.net_h = 0
        self._input = ""

    def open(self) -> None:
        if not self.cfg.hef.is_file():
            raise FileNotFoundError(f"HEF not found: {self.cfg.hef} (stock: apt install hailo-models)")
        import cv2  # noqa: F401, PLC0415  (fail at open, not on the first frame)
        from hailo_platform import (  # noqa: PLC0415
            HEF,
            ConfigureParams,
            FormatType,
            HailoStreamInterface,
            InferVStreams,
            InputVStreamParams,
            OutputVStreamParams,
            VDevice,
        )

        stack = contextlib.ExitStack()
        try:
            hef = HEF(str(self.cfg.hef))
            inputs, outputs = hef.get_input_vstream_infos(), hef.get_output_vstream_infos()
            if len(inputs) != 1 or len(outputs) != 1:
                raise RuntimeError(f"expected one input and one NMS output, got {len(inputs)} and {len(outputs)}")
            self._input = inputs[0].name
            self.net_h, self.net_w = (int(v) for v in tuple(inputs[0].shape)[:2])
            classes = int(getattr(getattr(outputs[0], "nms_shape", None), "number_of_classes", 0) or 0)
            if not self.labels:
                self.labels = tuple(COCO) if classes in (0, len(COCO)) else ()
            if classes and classes != len(self.labels):
                raise RuntimeError(f"the HEF has {classes} classes but {len(self.labels)} labels are configured")
            # VDevice is held for the whole session: re-creating it per frame costs tens of ms, and a
            # VDevice left open after an error makes the next open fail "device in use", so every
            # piece is entered on the ExitStack that close() (or the except below) unwinds.
            device = stack.enter_context(VDevice())
            params = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
            group = device.configure(hef, params)[0]
            in_params = InputVStreamParams.make(group, format_type=FormatType.UINT8)
            out_params = OutputVStreamParams.make(group, format_type=FormatType.FLOAT32)
            stack.enter_context(group.activate(group.create_params()))
            self._pipeline = stack.enter_context(InferVStreams(group, in_params, out_params))
        except BaseException:
            stack.close()
            raise
        self._stack = stack
        log(LOG, logging.INFO, "hailo-open", hef=str(self.cfg.hef), input=[self.net_w, self.net_h],
            classes=len(self.labels))

    def detect(self, frame: Frame) -> list[Detection]:
        if self._pipeline is None:
            raise RuntimeError("hailo detector is closed")
        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        image = frame.image
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"expected an HxWx3 BGR frame, got {getattr(image, 'shape', type(image))}")
        # Letterbox: keep the aspect ratio, pad to the network input, and remember how to undo it.
        h, w = image.shape[:2]
        scale = min(self.net_w / w, self.net_h / h)
        nw, nh = round(w * scale), round(h * scale)
        dx, dy = (self.net_w - nw) // 2, (self.net_h - nh) // 2
        canvas = np.zeros((self.net_h, self.net_w, 3), dtype=np.uint8)
        canvas[dy:dy + nh, dx:dx + nw] = cv2.cvtColor(cv2.resize(image, (nw, nh)), cv2.COLOR_BGR2RGB)
        raw = self._pipeline.infer({self._input: canvas[np.newaxis]})
        out: list[Detection] = []
        for class_id, rows in enumerate(_per_class(next(iter(raw.values())), len(self.labels))):
            for y0, x0, y1, x1, score in rows:
                if score < self.cfg.score_threshold:
                    continue
                box = (
                    min(max((x0 * self.net_w - dx) / scale, 0.0), w),
                    min(max((y0 * self.net_h - dy) / scale, 0.0), h),
                    min(max((x1 * self.net_w - dx) / scale, 0.0), w),
                    min(max((y1 * self.net_h - dy) / scale, 0.0), h),
                )
                if box[2] > box[0] and box[3] > box[1]:
                    out.append(Detection(self.labels[class_id], float(score), *box))
        return out

    def close(self) -> None:
        stack, self._stack, self._pipeline = self._stack, None, None
        if stack is not None:
            stack.close()


def _per_class(output: Any, classes: int) -> list[list[tuple[float, float, float, float, float]]]:
    """HailoRT's NMS-by-class output, as a list (one per class) of rows. HailoRT versions wrap it in a
    batch list of one; anything else is refused loudly (the detector worker counts the failure)."""
    if isinstance(output, list) and len(output) == 1 and isinstance(output[0], list):
        output = output[0]  # the batch of one
    if not isinstance(output, list) or len(output) != classes:
        raise ValueError(f"unrecognised NMS output ({type(output).__name__}, expected {classes} classes)")
    result = []
    for rows in output:
        shape = getattr(rows, "shape", None)
        if shape is None or (len(shape) == 2 and shape[1] != 5) or (len(shape) == 1 and shape[0] % 5):
            raise ValueError(f"unrecognised NMS rows {shape}")
        result.append([tuple(float(v) for v in row) for row in rows.reshape(-1, 5)])
    return result  # type: ignore[return-value]
