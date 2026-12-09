"""The Hailo backend without a Hailo: the letterbox and its inverse, NMS output shapes, the model's own
files, and the open path against a stand-in hailo_platform modelled on HailoRT 4.23 (fake_hailo.py)."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import fake_hailo
import numpy as np
import pytest

from swarm_payload.config import HailoConfig
from swarm_payload.hailo import (
    COCO,
    PAD_VALUE,
    HailoDetector,
    ModelFileError,
    ModelFiles,
    letterbox,
    nms_rows,
    read_model_files,
    resolve_labels,
    to_frame_box,
)
from swarm_payload.model import Frame

GEOMETRIES = [(1280, 720, 640, 640), (640, 480, 640, 640), (1920, 1080, 640, 640), (720, 1280, 640, 640),
              (4056, 3040, 640, 640), (97, 61, 640, 640), (1280, 720, 640, 384), (640, 640, 640, 640)]


# --- letterbox -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("w, h, net_w, net_h", GEOMETRIES)
def test_the_letterbox_inverse_round_trips_boxes_within_half_a_pixel(w: int, h: int, net_w: int, net_h: int) -> None:
    lb = letterbox(w, h, net_w, net_h)
    assert lb.nw <= net_w and lb.nh <= net_h and (lb.nw == net_w or lb.nh == net_h)
    rng = random.Random(f"{w}x{h}")
    worst = 0.0
    for _ in range(500):
        x0, x1 = sorted(rng.uniform(0, w) for _ in range(2))
        y0, y1 = sorted(rng.uniform(0, h) for _ in range(2))
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        # Forward, as the resize places the frame on the canvas: x_net = x * nw / w + dx, normalised.
        fwd = [((y * lb.nh / h) + lb.dy) / net_h if i % 2 == 0 else ((y * lb.nw / w) + lb.dx) / net_w
               for i, y in enumerate((y0, x0, y1, x1))]
        box = to_frame_box(lb, *fwd)
        assert box is not None
        worst = max(worst, *(abs(a - b) for a, b in zip(box, (x0, y0, x1, y1), strict=True)))
    assert worst < 0.5, worst


def test_the_letterbox_places_real_pixels_where_the_inverse_says() -> None:
    """A self-consistent round trip passes even when both halves are wrong; this goes through the real
    preprocess: a bright square in a 1280x720 BGR frame is found in the canvas and mapped back."""
    det = HailoDetector(HailoConfig())
    det.net_w = det.net_h = 640
    det._canvas = np.full((640, 640, 3), 0, np.uint8)
    image = np.zeros((720, 1280, 3), np.uint8)
    image[300:380, 500:620] = (10, 50, 200)  # B, G, R: a red square
    lb = det._prepare(image)
    red = np.argwhere(det._canvas[:, :, 0] > 150)  # canvas is R, G, B: red is channel 0 (pad is 114)
    (ny0, nx0), (ny1, nx1) = red.min(axis=0), red.max(axis=0) + 1
    box = to_frame_box(lb, ny0 / 640, nx0 / 640, ny1 / 640, nx1 / 640)
    assert box is not None
    assert all(abs(a - b) <= 2.0 for a, b in zip(box, (500, 300, 620, 380), strict=True)), box
    centre = det._canvas[(ny0 + ny1) // 2, (nx0 + nx1) // 2]
    assert abs(int(centre[0]) - 200) <= 2 and abs(int(centre[2]) - 10) <= 2  # B,G,R in, R,G,B on the canvas


def test_the_padding_is_114_and_only_outside_the_image() -> None:
    det = HailoDetector(HailoConfig())
    det.net_w = det.net_h = 640
    det._canvas = np.full((640, 640, 3), PAD_VALUE, np.uint8)
    lb = det._prepare(np.zeros((720, 1280, 3), np.uint8))
    assert (lb.dx, lb.dy, lb.nw, lb.nh) == (0, 140, 640, 360)
    assert (det._canvas[:140] == 114).all() and (det._canvas[500:] == 114).all()
    assert (det._canvas[140:500] == 0).all()
    det._prepare(np.zeros((480, 640, 3), np.uint8))  # a new geometry refills the padding
    assert (det._canvas[:80] == 114).all() and (det._canvas[80:560] == 0).all()


@pytest.mark.parametrize("coords", [(float("nan"), 0.1, 0.2, 0.3), (0.0, 0.0, 0.1, 0.1), (0.95, 0.1, 0.99, 0.3),
                                    (0.3, float("inf"), 0.4, 0.5)])
def test_boxes_in_the_padding_or_not_finite_are_dropped(coords: tuple[float, ...]) -> None:
    lb = letterbox(1280, 720, 640, 640)  # padding: canvas rows 0-139 and 500-639
    assert to_frame_box(lb, *coords) is None


def test_inverted_corners_are_sorted_and_clipped() -> None:
    box = to_frame_box(letterbox(1280, 720, 640, 640), 0.7, 1.1, 0.3, -0.2)
    assert box is not None and box[0] == 0.0 and box[2] == 1280.0 and box[1] < box[3]


# --- NMS output ------------------------------------------------------------------------------------------

BOXES = {0: [[0.1, 0.2, 0.3, 0.4, 0.9], [0.5, 0.5, 0.6, 0.6, 0.8]], 2: [[0.2, 0.2, 0.4, 0.4, 0.7]]}
EXPECTED = [(0, 0.1, 0.2, 0.3, 0.4, 0.9), (0, 0.5, 0.5, 0.6, 0.6, 0.8), (2, 0.2, 0.2, 0.4, 0.4, 0.7)]


def by_class(classes: int = 3, dtype: Any = np.float32) -> list[Any]:
    return [np.array(BOXES[c], dtype) if c in BOXES else np.empty((0, 5), dtype) for c in range(classes)]


def object_array(items: list[Any]) -> Any:
    out = np.empty(len(items), dtype=object)
    for i, x in enumerate(items):
        out[i] = x
    return out


def padded() -> Any:
    out = np.zeros((3, 4, 5), np.float32)
    for c, rows in BOXES.items():
        out[c, :len(rows)] = rows
    return out


@pytest.mark.parametrize("shape", ["list", "batch-list", "object", "batch-object", "flat-blocks", "padded",
                                   "batch-padded", "float64"])
def test_nms_by_class_in_every_wrapping_gives_the_same_rows(shape: str) -> None:
    output = {
        "list": by_class(),
        "batch-list": [by_class()],  # what HailoRT 4.23 InferVStreams.infer returns
        "object": object_array(by_class()),  # the ragged lists as a numpy array: dtype=object
        "batch-object": object_array([object_array(by_class())]),
        "flat-blocks": [b.reshape(-1) for b in by_class()],
        "padded": padded(),
        "batch-padded": padded()[np.newaxis],
        "float64": [by_class(dtype=np.float64)],
    }[shape]
    rows = [r for r in nms_rows(output, 3) if r[5] > 0]  # padded slots are zero-score
    assert [tuple(round(v, 6) for v in r) for r in rows] == [tuple(round(v, 6) for v in e) for e in EXPECTED]


@pytest.mark.parametrize("output", [np.empty((0,)), np.empty((0, 5)), [[], [], []], [np.empty((0, 5))] * 3,
                                    [[np.empty((0, 5))] * 3], object_array([np.empty((0, 5))] * 3)])
def test_an_empty_frame_is_not_an_error(output: Any) -> None:
    assert nms_rows(output, 3) == []


@pytest.mark.parametrize("output", [np.zeros((7, 9)), object(), [9999.0], object_array([np.zeros((2, 5))] * 2),
                                    np.array(["a", "b", "c"]), [np.zeros((2, 4))] * 3, [[1, 2]] * 3, "abc"])
def test_garbage_is_refused_never_turned_into_boxes(output: Any) -> None:
    with pytest.raises(ValueError):
        nms_rows(output, 3)


@pytest.mark.parametrize("wrap", ["measured", "class-list", "bare", "batch-array", "object"])
def test_a_single_class_model_in_every_wrapping(wrap: str) -> None:
    block = np.array([[0.1, 0.2, 0.3, 0.4, 0.9], [0.5, 0.5, 0.6, 0.6, 0.8]], np.float32)
    output = {"measured": [[block]], "class-list": [block], "bare": block, "batch-array": block[np.newaxis, np.newaxis],
              "object": object_array([object_array([block])])}[wrap]
    rows = nms_rows(output, 1)
    assert len(rows) == 2 and {r[0] for r in rows} == {0} and round(rows[0][1], 6) == 0.1


# --- the model's own files -------------------------------------------------------------------------------

def hef_dir(tmp_path: Path, meta: str | None = None, nms: dict[str, Any] | str | None = None) -> Path:
    hef = tmp_path / "best.hef"
    hef.write_bytes(b"HEF\x00fake model bytes")
    if meta is not None:
        (tmp_path / "metadata.yaml").write_text(meta)
    if nms is not None:
        (tmp_path / "nms_config.json").write_text(nms if isinstance(nms, str) else json.dumps(nms))
    return hef


@pytest.mark.parametrize("meta", ["names:\n  0: red_pad\n  1: blue_pad\n  2: tank\n",
                                  "names: {0: red_pad, 1: blue_pad, 2: tank}\n",
                                  "names:\n- red_pad\n- blue_pad\n- tank\nimgsz: [640, 640]\n"])
def test_names_come_from_metadata_yaml_in_each_export_form(tmp_path: Path, meta: str) -> None:
    files = read_model_files(hef_dir(tmp_path, meta, {"classes": 3, "nms_scores_th": 0.25}))
    assert files.names == ("red_pad", "blue_pad", "tank") and files.onchip_score == 0.25
    assert resolve_labels((), files, 3, tmp_path / "best.hef") == (("red_pad", "blue_pad", "tank"), "metadata.yaml")


@pytest.mark.parametrize("meta, nms, match", [
    ("names: {0: a, 2: b}\n", None, "not 0..1"),
    ("names: {0: a, 1: a}\n", None, "repeated"),
    ("names: 7\n", None, "not a list"),
    ("names: [a, b\n", None, "not valid YAML"),
    ("names: [a, b]\n", {"classes": 3}, "declares 3 classes"),
    (None, "{not json", "not valid JSON"),
    (None, {"nms_scores_th": 1.5}, "within 0..1"),
    ("letterbox_pad: 300\n", None, "0..255"),
])
def test_inconsistent_model_files_are_refused(tmp_path: Path, meta: str | None, nms: Any, match: str) -> None:
    with pytest.raises(ModelFileError, match=match):
        read_model_files(hef_dir(tmp_path, meta, nms))


def test_labels_given_in_the_config_must_match_the_model_in_order() -> None:
    files = ModelFiles(("red", "blue"), 2, None, None, ("metadata.yaml",))
    assert resolve_labels(("red", "blue"), files, 2, Path("/m/x.hef"))[1] == "config"
    with pytest.raises(ModelFileError, match="order matters"):
        resolve_labels(("blue", "red"), files, 2, Path("/m/x.hef"))
    with pytest.raises(ModelFileError, match="HEF has 3 classes"):
        resolve_labels(("red", "blue"), ModelFiles(None, None, None, None, ()), 3, Path("/m/x.hef"))


def test_a_custom_model_without_names_gets_numbered_labels_never_coco() -> None:
    none = ModelFiles(None, None, None, None, ())
    assert resolve_labels((), none, 3, Path("/m/x.hef")) == (("class_0", "class_1", "class_2"),
                                                             "numbered (no metadata.yaml)")
    assert resolve_labels((), none, 80, Path("/usr/share/hailo-models/yolov8s_h8.hef")) == (COCO, "coco-80 (stock HEF)")


# --- open and detect against the stand-in HailoRT ----------------------------------------------------------

@pytest.fixture
def hailo(monkeypatch: pytest.MonkeyPatch) -> Iterator[fake_hailo.State]:
    fake_hailo.STATE = state = fake_hailo.State()
    monkeypatch.setitem(sys.modules, "hailo_platform", fake_hailo.module())
    yield state
    assert state.vdevice_open == 0 and state.infer_open == 0, "a VDevice or vstream was left open"


def detector(hef: Path, **cfg: Any) -> HailoDetector:
    return HailoDetector(HailoConfig(hef=hef, **cfg))


def bgr(h: int = 720, w: int = 1280) -> Frame:
    return Frame(1, 1, 2, "frame_start", w, h, np.zeros((h, w, 3), np.uint8))


def test_open_uses_the_scheduler_without_the_deprecated_activate(tmp_path: Path, hailo: fake_hailo.State) -> None:
    hef = hef_dir(tmp_path, "names: [red, blue, tank]\n", {"classes": 3, "nms_scores_th": 0.25})
    det = detector(hef)
    det.open()
    try:
        assert hailo.deprecated_activate_calls == 0 and hailo.vdevice_open == 1
        info = det.info or {}
        assert info["hef_sha256"] == hashlib.sha256(hef.read_bytes()).hexdigest()
        assert info["hailort_version"] == "4.23.0" and info["hailort_supported"] and info["scheduler"] == "round-robin"
        assert info["labels"] == ["red", "blue", "tank"] and info["score_threshold"] == 0.25
        assert info["score_source"] == "nms_config.json" and info["pad_value"] == 114
    finally:
        det.close()


def test_without_the_scheduler_the_network_group_is_activated(tmp_path: Path, hailo: fake_hailo.State,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    def no_scheduler() -> Any:
        params = fake_hailo._Params()
        params.scheduling_algorithm = fake_hailo.HailoSchedulingAlgorithm.NONE
        return params

    monkeypatch.setattr(fake_hailo.VDevice, "create_params", staticmethod(no_scheduler))
    det = detector(hef_dir(tmp_path, "names: [a, b, c]\n"))
    det.open()
    assert hailo.activations == 1 and (det.info or {})["scheduler"] == "none"
    det.close()
    assert hailo.activations == 0


def test_a_hef_that_does_not_match_its_pin_is_refused_before_the_device(tmp_path: Path,
                                                                        hailo: fake_hailo.State) -> None:
    det = detector(hef_dir(tmp_path, "names: [a, b, c]\n"), hef_sha256="0" * 64)
    with pytest.raises(ModelFileError, match="not the pinned"):
        det.open()
    assert hailo.vdevices == 0


def test_a_failed_open_releases_the_vdevice(tmp_path: Path, hailo: fake_hailo.State) -> None:
    hailo.fail_infer_vstreams = True
    det = detector(hef_dir(tmp_path, "names: [a, b, c]\n"))
    with pytest.raises(RuntimeError, match="OUT_OF_PHYSICAL"):
        det.open()
    assert hailo.vdevices == 1  # the fixture asserts it was exited


def test_detect_maps_boxes_back_to_the_frame_with_the_models_threshold(tmp_path: Path, hailo: fake_hailo.State) -> None:
    det = detector(hef_dir(tmp_path, "names: [red, blue, tank]\n", {"nms_scores_th": 0.3}))
    det.open()
    # Canvas rows 140..500 hold the frame: a box at canvas y 0.25..0.5, x 0.25..0.5 (normalised).
    hailo.output = [[np.array([[0.25, 0.25, 0.5, 0.5, 0.9], [0.25, 0.25, 0.5, 0.5, 0.29]], np.float32),
                     np.empty((0, 5), np.float32), np.array([[0.3, 0.3, 0.4, 0.4, float("nan")]], np.float32)]]
    (d,) = det.detect(bgr())
    assert d.label == "red" and d.confidence == pytest.approx(0.9)
    assert (d.x_min, d.y_min, d.x_max, d.y_max) == pytest.approx((320.0, 40.0, 640.0, 360.0))
    assert (hailo.infer_calls[-1][0, 0] == 114).all()  # the padding row the network saw
    assert det.last_infer_s is not None
    det.close()


def test_detections_over_the_cap_keep_the_most_confident(tmp_path: Path, hailo: fake_hailo.State) -> None:
    det = detector(hef_dir(tmp_path, "names: [a, b, c]\n"), max_detections=5)
    det.open()
    rows = np.array([[0.3, 0.1 * i / 10, 0.4, 0.1 * i / 10 + 0.05, 0.5 + i / 100] for i in range(20)], np.float32)
    hailo.output = [[rows, np.empty((0, 5)), np.empty((0, 5))]]
    out = det.detect(bgr())
    assert len(out) == 5 and min(d.confidence for d in out) == pytest.approx(0.65)
    assert (det.info or {})["over_cap_detections"] == 15
    det.close()


def test_pixel_scale_output_is_normalised(tmp_path: Path, hailo: fake_hailo.State) -> None:
    det = detector(hef_dir(tmp_path, "names: [a, b, c]\n"))
    det.open()
    hailo.output = [[np.array([[160.0, 160.0, 320.0, 320.0, 0.9]], np.float32), np.empty((0, 5)), np.empty((0, 5))]]
    (d,) = det.detect(bgr())
    assert (d.x_min, d.y_min, d.x_max, d.y_max) == pytest.approx((320.0, 40.0, 640.0, 360.0))
    assert (det.info or {})["pixel_scale_outputs"] == 1
    det.close()


@pytest.mark.parametrize("image", [None, np.zeros((720, 1280)), np.zeros((720, 1280, 4), np.uint8),
                                   np.zeros((720, 1280, 3), np.float32)])
def test_a_frame_that_is_not_bgr_uint8_is_refused(tmp_path: Path, hailo: fake_hailo.State, image: Any) -> None:
    det = detector(hef_dir(tmp_path, "names: [a, b, c]\n"))
    det.open()
    with pytest.raises(ValueError, match="BGR"):
        det.detect(Frame(1, 1, 2, "frame_start", 1280, 720, image))
    det.close()


def test_an_80_class_model_that_resolves_to_coco_is_refused_at_open(tmp_path: Path, hailo: fake_hailo.State) -> None:
    """The config cannot see it: an 80-class HEF without metadata.yaml is taken as COCO, the stock detector."""
    hailo.classes = 80
    det = detector(hef_dir(tmp_path))
    with pytest.raises(ModelFileError, match="80 COCO classes"):
        det.open()
    bench = detector(hef_dir(tmp_path), allow_stock_model=True)
    bench.open()
    assert (bench.info or {})["labels"][0] == "person"
    bench.close()


CUSTOM_80 = "names: [" + ", ".join(f"pad_{i}" for i in range(80)) + "]\n"


def test_a_renamed_stock_hef_is_refused_by_its_content_whatever_its_labels(tmp_path: Path,
                                                                           hailo: fake_hailo.State) -> None:
    """The config check sees only the path and file name, and metadata.yaml (or the config's labels) can
    give the stock COCO model 80 innocent names. The HEF's own network group name, with its 80-class NMS
    output and 640x640 input, is the stock model's signature, read from the binary that actually runs."""
    hailo.classes, hailo.network_group = 80, "yolov8s"
    hef = hef_dir(tmp_path, CUSTOM_80)  # the stock HEF copied to best.hef, with 80 made-up names beside it
    with pytest.raises(ModelFileError, match="stock COCO model"):
        detector(hef).open()
    assert hailo.vdevices == 0  # refused before the device was opened
    bench = detector(hef, allow_stock_model=True)
    bench.open()
    assert (bench.info or {})["network_groups"] == ["yolov8s"]
    bench.close()


@pytest.mark.parametrize("group, classes, shape", [("best", 80, (640, 640, 3)), ("yolov8s", 3, (640, 640, 3)),
                                                   ("yolov8s", 80, (736, 736, 3))])
def test_a_model_without_the_whole_stock_signature_is_not_refused(tmp_path: Path, hailo: fake_hailo.State,
                                                                  group: str, classes: int,
                                                                  shape: tuple[int, int, int]) -> None:
    """A team model compiled from the yolov8s recipe keeps the name "yolov8s" but has its own classes."""
    hailo.network_group, hailo.classes, hailo.input_shape = group, classes, shape
    names = CUSTOM_80 if classes == 80 else "names: [red, blue, tank]\n"
    det = detector(hef_dir(tmp_path, names))
    det.open()
    assert (det.info or {})["network_groups"] == [group]
    det.close()
