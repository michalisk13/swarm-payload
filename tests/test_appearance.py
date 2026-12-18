"""Identity by appearance: a template of the target, normalised correlation, a bounded search."""

from __future__ import annotations

from typing import Any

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


def test_one_wrong_box_of_another_shape_moves_the_template_by_alpha_only() -> None:
    """Regression (review 2): a rounded shape of 80x79 against 80x80 replaced the template outright, after which
    the wrong object matched at 1.0 and the target at about 0."""
    rng = np.random.default_rng(0)
    grey = rng.integers(0, 255, (720, 1280), dtype=np.uint8)
    target, other = (100, 100, 180, 180), (600, 300, 680, 379)
    a = Appearance(grey, target)
    assert a.update(grey, other, 0.3)
    assert a.template.shape == (48, 48)
    assert a.similarity(grey, target) > 0.8 > a.similarity(grey, other)


def test_a_box_that_does_not_look_like_the_template_is_not_learnt() -> None:
    rng = np.random.default_rng(1)
    grey = rng.integers(0, 255, (720, 1280), dtype=np.uint8)
    a = Appearance(grey, (100, 100, 180, 180))
    before = a.template.copy()
    assert not a.update(grey, (600, 300, 680, 379), 0.3, 0.45)
    assert np.array_equal(a.template, before)
    assert a.update(grey, (100, 100, 180, 180), 0.3, 0.45)  # the target itself is learnt


def _scene(target_at: tuple[int, int], pattern: Any, seed: int = 5) -> Any:
    """A textured 720 x 1280 grey picture with the 80 x 80 `pattern` pasted with its top-left at `target_at`; a
    pattern partly outside the picture is cut by the border."""
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.integers(40, 200, (72, 128), dtype=np.uint8), (1280, 720), interpolation=cv2.INTER_CUBIC)
    x, y = target_at
    sx, sy = max(0, -x), max(0, -y)
    part = pattern[sy:, sx:][:720 - max(y, 0), :1280 - max(x, 0)]
    base[max(y, 0):max(y, 0) + part.shape[0], max(x, 0):max(x, 0) + part.shape[1]] = part
    return base


def _pattern(seed: int) -> Any:
    rng = np.random.default_rng(seed)
    return cv2.resize(rng.integers(0, 255, (8, 8), dtype=np.uint8), (80, 80), interpolation=cv2.INTER_CUBIC)


def test_the_same_target_is_recognised_off_by_a_few_pixels_and_cut_by_the_border() -> None:
    """Review 2 (a): 0.465 for a 10 px cut, 0.21 for 25 px and 0.25 for a 10 px offset, on flight 3's frames, against
    the 0.45 a re-acquisition needs. The visible part is compared for a box the border cut, and the best match is
    searched within a few pixels."""
    target, other = _pattern(1), _pattern(2)
    a = Appearance(_scene((600, 300), target), (600, 300, 680, 380))
    full = (80.0, 80.0)
    assert a.similarity(_scene((600, 300), target), (600, 300, 680, 380), full) > 0.95
    shifted = _scene((610, 306), target)
    assert a.similarity(shifted, (610, 306, 690, 386), full) > 0.9
    assert a.similarity(shifted, (600, 300, 680, 380), full) > 0.7  # the detector's box 10 px off the target pad
    for cut in (10, 25, 40):  # the left border cuts `cut` px off the target pad
        picture = _scene((-cut, 300), target)
        assert a.similarity(picture, (0, 300, 80 - cut, 380), full) > 0.8, cut
    # another object of the same size stays far below the 0.45, offset search or border cut included
    stranger = _scene((600, 300), other)
    assert a.similarity(stranger, (600, 300, 680, 380), full) < 0.3
    assert a.similarity(_scene((-25, 300), other), (0, 300, 55, 380), full) < 0.4
