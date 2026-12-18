"""Identity by appearance: a template of the target, normalised correlation, a bounded search."""

from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from swarm_payload.appearance import Appearance, to_grey  # noqa: E402

W, H = 1280, 720
RNG = np.random.default_rng(5)


def background() -> np.ndarray:
    base = RNG.integers(60, 190, (H // 10, W // 10, 3), dtype=np.uint8)
    return cv2.resize(base, (W, H), interpolation=cv2.INTER_CUBIC)


def checker_pad(img: np.ndarray, cx: int, cy: int, size: int = 80, bgr: tuple[int, int, int] = (30, 30, 220)) -> None:
    """A red target pad with a dark cross: what the first object looks like."""
    x0, y0 = cx - size // 2, cy - size // 2
    img[y0:y0 + size, x0:x0 + size] = bgr
    img[cy - 6:cy + 6, x0:x0 + size] = (20, 20, 90)
    img[y0:y0 + size, cx - 6:cx + 6] = (20, 20, 90)


def striped_red(img: np.ndarray, cx: int, cy: int, size: int = 80) -> None:
    """Another red thing: the same colour and size, a different look (diagonal stripes)."""
    x0, y0 = cx - size // 2, cy - size // 2
    yy, xx = np.mgrid[0:size, 0:size]
    stripes = ((xx + yy) // 8) % 2
    patch = np.where(stripes[..., None] == 1, (30, 30, 220), (150, 150, 255)).astype(np.uint8)
    img[y0:y0 + size, x0:x0 + size] = patch


def test_the_same_target_matches_and_another_red_object_does_not() -> None:
    a = background()
    checker_pad(a, 640, 360)
    app = Appearance(to_grey(a), (600, 320, 680, 400))
    moved = background()
    checker_pad(moved, 700, 380, 84)  # a little larger, elsewhere, in other light: still the target
    moved = cv2.convertScaleAbs(moved, alpha=0.8, beta=-10)
    assert app.similarity(to_grey(moved), (658, 338, 742, 422)) > 0.8
    other = background()
    striped_red(other, 700, 380)
    assert app.similarity(to_grey(other), (660, 340, 740, 420)) < 0.45  # the re-acquisition bar
    assert app.similarity(to_grey(a), (0, 0, 2, 2)) is None  # no content to compare


def test_the_template_follows_slowly_and_one_wrong_box_cannot_take_it_over() -> None:
    a = background()
    checker_pad(a, 640, 360)
    app = Appearance(to_grey(a), (600, 320, 680, 400))
    wrong = background()
    striped_red(wrong, 640, 360)
    app.update(to_grey(wrong), (600, 320, 680, 400), 0.3)
    assert app.similarity(to_grey(a), (600, 320, 680, 400)) > 0.6  # still mostly the first target
    for _ in range(40):
        app.update(to_grey(wrong), (600, 320, 680, 400), 0.3)
    assert app.similarity(to_grey(wrong), (600, 320, 680, 400)) > 0.9  # many boxes of it: it has become that


def test_the_search_finds_the_target_near_the_expected_place_and_only_there() -> None:
    a = background()
    checker_pad(a, 640, 360)
    app = Appearance(to_grey(a), (600, 320, 680, 400))
    scene = background()
    checker_pad(scene, 665, 372)  # 25 px right, 12 down of where it was expected
    x, y, score = app.search(to_grey(scene), (640, 360), (80, 80), 60) or (0, 0, 0)
    assert abs(x - 665) < 3 and abs(y - 372) < 3 and score > 0.9
    far = background()
    checker_pad(far, 1000, 360)
    found = app.search(to_grey(far), (640, 360), (80, 80), 60)
    assert found is None or found[2] < 0.6  # outside the radius it is not there to find
    assert app.search(to_grey(scene), (5, 5), (80, 80), 2) is None  # nothing inside the picture to search


def test_a_copy_is_independent() -> None:
    a = background()
    checker_pad(a, 640, 360)
    app = Appearance(to_grey(a), (600, 320, 680, 400))
    twin = app.copy()
    wrong = background()
    striped_red(wrong, 640, 360)
    twin.update(to_grey(wrong), (600, 320, 680, 400), 1.0)
    assert app.similarity(to_grey(a), (600, 320, 680, 400)) > 0.95
