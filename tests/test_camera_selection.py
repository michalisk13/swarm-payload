"""Camera selection: by stable libcamera Id or sensor model, never by index; the VIO camera is refused."""

from __future__ import annotations

import pytest
from conftest import make_config

from swarm_payload.cameras import CameraSelectionError, select_camera

DOWN = {"Model": "ov9281", "Id": "/base/axi/pcie@120000/rp1/i2c@88000/ov9281@60", "Num": 0}
FRONT = {"Model": "imx477", "Id": "/base/axi/pcie@120000/rp1/i2c@80000/imx477@1a", "Num": 1}


def test_default_selects_the_front_camera_whatever_the_order() -> None:
    cfg = make_config().camera
    assert select_camera([DOWN, FRONT], cfg) == 1
    assert select_camera([{**FRONT, "Num": 0}, {**DOWN, "Num": 1}], cfg) == 0


def test_selection_by_camera_id() -> None:
    cfg = make_config(camera={"sensor_id": FRONT["Id"]}).camera
    assert select_camera([DOWN, FRONT], cfg) == 1


def test_absent_front_camera_fails_clearly() -> None:
    with pytest.raises(CameraSelectionError, match=r"not found; cameras present: ov9281"):
        select_camera([DOWN], make_config().camera)
    with pytest.raises(CameraSelectionError, match="none"):
        select_camera([], make_config().camera)


def test_the_downward_camera_is_refused_even_by_id() -> None:
    cfg = make_config(camera={"sensor_id": DOWN["Id"]}).camera
    with pytest.raises(CameraSelectionError, match="must never open"):
        select_camera([DOWN, FRONT], cfg)


def test_a_forbidden_id_is_refused() -> None:
    cfg = make_config(camera={"sensor_model": "imx708", "forbidden_ids": ["/x/imx708@1a"]}).camera
    with pytest.raises(CameraSelectionError, match="must never open"):
        select_camera([{"Model": "imx708", "Id": "/x/imx708@1a", "Num": 0}], cfg)


def test_an_ambiguous_model_asks_for_the_id() -> None:
    twin = {**FRONT, "Id": "/other/imx477@1a", "Num": 2}
    with pytest.raises(CameraSelectionError, match="sensor_id"):
        select_camera([DOWN, FRONT, twin], make_config().camera)
