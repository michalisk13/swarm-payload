"""A stand-in `hailo_platform` modelled on HailoRT 4.23's Python binding (pyhailort.py), for the open path.

Kept from the real source: `VDevice.create_params()` defaults to the ROUND_ROBIN scheduler
(hailort_defaults.cpp); `ConfiguredNetwork.activate()` under the scheduler warns that it is deprecated
("On future versions this call will raise an error") and returns an empty context manager;
`InferVStreams` is a context manager whose `infer` returns {output name: [batch][class] (n, 5) arrays}
(`output_raw_buffer_to_nms_format`), empty classes as (0, 5). VDevice and InferVStreams count their
enters and exits so a test can assert that a failed open released everything.
"""

from __future__ import annotations

import enum
import types
from typing import Any

import numpy as np

__version__ = "4.23.0"


class HailoSchedulingAlgorithm(enum.Enum):
    NONE = 0
    ROUND_ROBIN = 1


class FormatType(enum.Enum):
    UINT8 = 0
    FLOAT32 = 1


class HailoStreamInterface(enum.Enum):
    PCIe = 0


class State:
    """What the fake device saw; reset per test."""

    def __init__(self) -> None:
        self.vdevice_open = 0
        self.vdevices = 0
        self.activations = 0
        self.deprecated_activate_calls = 0
        self.infer_open = 0
        self.infer_calls: list[Any] = []
        self.output: Any = None  # what infer() returns for the NMS output (per frame, batch included)
        self.fail_infer_vstreams = False
        self.classes = 3
        self.input_shape = (640, 640, 3)
        # HEF.get_network_group_names() (pyhailort.py; a list of str): the compiled model's own name, also
        # the prefix of its vstream names (hailortcli parse-hef: "yolov8s/input_layer1" on the stock HEF).
        self.network_group = "yolov8"


STATE = State()


class _Params:
    def __init__(self) -> None:
        self.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN


class HEF:
    def __init__(self, path: str) -> None:
        self.path = path

    def get_network_group_names(self) -> list[str]:
        return [STATE.network_group]

    def get_input_vstream_infos(self) -> list[Any]:
        return [types.SimpleNamespace(name=f"{STATE.network_group}/input_layer1", shape=STATE.input_shape)]

    def get_output_vstream_infos(self) -> list[Any]:
        return [types.SimpleNamespace(name=f"{STATE.network_group}/yolov8_nms_postprocess",
                                      nms_shape=types.SimpleNamespace(number_of_classes=STATE.classes))]


class ConfigureParams:
    @staticmethod
    def create_from_hef(hef: HEF, interface: Any) -> dict[str, Any]:
        return {}


class _Empty:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None


class _Activated:
    def __enter__(self) -> _Activated:
        STATE.activations += 1
        return self

    def __exit__(self, *args: Any) -> None:
        STATE.activations -= 1


class ConfiguredNetwork:
    def __init__(self, scheduled: bool) -> None:
        self.scheduled = scheduled
        self.name = "yolov8"

    def create_params(self) -> object:
        return object()

    def activate(self, params: Any = None) -> Any:
        if self.scheduled:  # pyhailort.py ConfiguredNetwork.activate
            STATE.deprecated_activate_calls += 1
            return _Empty()
        return _Activated()


class VDevice:
    def __init__(self, params: _Params | None = None) -> None:
        self.params = params or VDevice.create_params()
        STATE.vdevices += 1

    @staticmethod
    def create_params() -> _Params:
        return _Params()

    def __enter__(self) -> VDevice:
        STATE.vdevice_open += 1
        return self

    def __exit__(self, *args: Any) -> None:
        STATE.vdevice_open -= 1

    def configure(self, hef: HEF, params: Any) -> list[ConfiguredNetwork]:
        return [ConfiguredNetwork(self.params.scheduling_algorithm != HailoSchedulingAlgorithm.NONE)]


class InputVStreamParams:
    @staticmethod
    def make(group: Any, format_type: Any) -> dict[str, Any]:
        return {"format": format_type}


OutputVStreamParams = InputVStreamParams


class InferVStreams:
    def __init__(self, group: ConfiguredNetwork, inp: Any, out: Any) -> None:
        self.group = group

    def __enter__(self) -> InferVStreams:
        if STATE.fail_infer_vstreams:
            raise RuntimeError("HAILO_OUT_OF_PHYSICAL_DEVICES")
        if not self.group.scheduled and STATE.activations < 1:
            raise RuntimeError("network group not activated")  # without the scheduler, activation is ours
        STATE.infer_open += 1
        return self

    def __exit__(self, *args: Any) -> None:
        STATE.infer_open -= 1

    def infer(self, data: dict[str, Any]) -> dict[str, Any]:
        (frame,) = data.values()
        assert frame.shape == (1, *STATE.input_shape) and frame.dtype == np.uint8
        STATE.infer_calls.append(frame.copy())
        out = STATE.output
        if out is None:
            out = [[np.empty((0, 5), dtype=np.float32) for _ in range(STATE.classes)]]
        return {"yolov8/yolov8_nms_postprocess": out}


def module() -> types.ModuleType:
    """This file as the `hailo_platform` module (sys.modules injection)."""
    import sys  # noqa: PLC0415

    return sys.modules[__name__]
