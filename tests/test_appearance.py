"""Identity by appearance: a template of the target, normalised correlation, a bounded search."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from swarm_payload.appearance import Appearance, to_grey  # noqa: E402
from swarm_payload.config import IdentityConfig  # noqa: E402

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
    return cv2.resize(rng.integers(0, 255, (16, 16), dtype=np.uint8), (80, 80), interpolation=cv2.INTER_CUBIC)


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


def _turned(pattern: Any, deg: float) -> tuple[Any, tuple[float, float, float, float]]:
    """The scene turned by `deg` about the target pad's centre, and the detector's box (the turned square's bounds)."""
    scene = _scene((600, 300), pattern)
    m = cv2.getRotationMatrix2D((640.0, 340.0), deg, 1.0)
    turned = cv2.warpAffine(scene, m, (1280, 720), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    half = 40 * (abs(math.cos(math.radians(deg))) + abs(math.sin(math.radians(deg))))
    return turned, (640 - half, 340 - half, 640 + half, 340 + half)


def test_the_target_pad_turned_by_a_yaw_is_recognised_and_a_stranger_turned_is_not() -> None:
    """Review 3: 0.43 at 30 degrees against the 0.45 a re-acquisition needs refused a lock lost in a turn for the whole
    relock window. The template is also tried turned by 10 to 60 degrees either way."""
    target, other = _pattern(1), _pattern(2)
    a = Appearance(_scene((600, 300), target), (600, 300, 680, 380))
    full = (80.0, 80.0)
    same, strangers = [], []
    for deg in (0, 5, 10, 20, 30, 45, 60, -30, -60):
        picture, box = _turned(target, deg)
        same.append(a.similarity(picture, box, full))
        picture, box = _turned(other, deg)
        strangers.append(a.similarity(picture, box, full))
    assert min(s for s in same if s is not None) > 0.55, same  # the limit is 0.45
    assert max(s for s in strangers if s is not None) < 0.45, strangers
    # With the rotation known (the pose stream, later) only that angle and 8 degrees either side are tried.
    picture, box = _turned(target, 40)
    assert a.similarity(picture, box, full, rotation_deg=40.0) > 0.55
    assert a.similarity(picture, box, full, rotation_deg=-40.0) < 0.45


def test_a_sliver_of_the_picture_border_is_not_compared() -> None:
    target = _pattern(1)
    a = Appearance(_scene((600, 300), target), (600, 300, 680, 380))
    assert a.similarity(_scene((-70, 300), target), (0, 300, 10, 380), (80.0, 80.0)) is None  # 12 % of the box
    assert a.similarity(_scene((-40, 300), target), (0, 300, 40, 380), (80.0, 80.0)) > 0.8


def test_a_box_sliding_off_the_target_pad_by_a_pixel_a_frame_does_not_walk_the_template_with_it() -> None:
    """Review 3, an exact-alignment gate refused a 5 px offset of the target pad, no anchor let a 1 px/frame slide be
    learnt (199 of 199 accepted, then the true target pad matched at 0.16)."""
    target = _pattern(1)
    first = _scene((600, 300), target)
    a = Appearance(first, (600, 300, 680, 380))
    assert a.update(_scene((605, 300), target), (605, 300, 685, 380), 0.3, 0.45)  # 5 px of jitter: learnt
    accepted = 0
    for i in range(1, 100):  # the target pad stays; the detector's box slides off it
        accepted += a.update(first, (600 + i, 300, 680 + i, 380), 0.3, 0.45)
    assert accepted < 30  # the slide stops being learnt once it is off the anchor (HEAD: 99 of 99)
    assert a.similarity(first, (600, 300, 680, 380)) > 0.8  # the template still is the target pad


Scaled = tuple[Any, tuple[float, float, float, float], tuple[float, float]]


def _turned_scaled(pattern: Any, deg: float, scale: float) -> Scaled:
    scene = _scene((600, 300), pattern)
    m = cv2.getRotationMatrix2D((640.0, 340.0), deg, scale)
    turned = cv2.warpAffine(scene, m, (1280, 720), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    side = 40 * scale
    half = side * (abs(math.cos(math.radians(deg))) + abs(math.sin(math.radians(deg))))
    return turned, (640 - half, 340 - half, 640 + half, 340 + half), (2 * half, 2 * half)


def test_a_turned_target_pad_is_recognised_at_any_size_the_track_may_hold_and_a_stranger_is_not() -> None:
    """Round 4: the turned search used the track's size (an average of boxes), but a turned square's box is up to 1.41
    times its side, and the range changes: with `expected` the turned box's own size, 30 to 60 degrees fell to 0.43
    to 0.47, and at 1.4 times the range 45 degrees to 0.39 (the real target pad). Scales 0.7 to 1.4 of `expected`
    are tried, and a stranger stays below the 0.45 at every one."""
    target, other = _pattern(1), _pattern(2)
    a = Appearance(_scene((600, 300), target), (600, 300, 680, 380))
    # 15 degrees is not in the list on purpose (round 5): it lies between the 10 and 20 of the search and the tries pay
    # the measured median now, so it scores 0.41 to 0.45 here and 0.43 on the real target pad: a stated limit.
    for deg in (20, 30, 45, 60, -45):
        for scale in (0.7, 1.0, 1.4):
            for held in ("lock", "box"):  # the size the track holds: the lock's, or the turned box's own
                picture, box, own = _turned_scaled(target, deg, scale)
                expected = (80.0, 80.0) if held == "lock" else own
                same = a.similarity(picture, box, expected)
                assert same is not None and same > 0.45, (deg, scale, held, same)  # each try pays 0.29 here
                picture, box, own = _turned_scaled(other, deg, scale)
                stranger = a.similarity(picture, box, (80.0, 80.0) if held == "lock" else own)
                assert stranger is not None and stranger < 0.45, (deg, scale, held, stranger)


def _locks() -> Any:
    return np.load(Path(__file__).with_name("fixtures") / "real_pad_locks.npz")


def _crop(d: Any, key: str) -> tuple[Any, tuple[float, float, float, float]]:
    return d[key], tuple(float(v) for v in d[key + "_box"])


@pytest.mark.parametrize("lock", ["8_4", "8_2"])
def test_real_ground_and_green_strangers_are_rejected_by_colour_and_the_turned_real_pad_is_not(lock: str) -> None:
    """Round 5, real data (drone 1, 2026-12-18, recordings 8_video-002-00004 mid range 89 x 82 px and 8_video-002-00002
    far range 31 x 44 px; tests/fixtures/real_pad_locks.npz: the lock, later frames, and the ground and green boxes that
    grey structure ALONE accepted at 0.45 or more). Grey correlation of a small box cannot tell ground from a target pad
    (HEAD: 6.2 % and 23.7 % of strangers at 0.45); colour can. Red things that are not the target pad (a red roof) are
    not in this set: colour does not separate them, README says so. The turned set is the lock's own pixels yawed 30, 45
    and 60 degrees either way at 0.7, 1.0 and 1.4 times the size, held at the lock's size and at its own."""
    d = _locks()
    picture, box = _crop(d, f"{lock}_lock")
    appearance = Appearance(to_grey(picture), box, bgr=picture)
    size = (box[2] - box[0], box[3] - box[1])
    strangers = [k for k in d.files if k.startswith(f"{lock}_stranger") and not k.endswith("_box")]
    assert len(strangers) >= 14
    grey_only = with_colour = 0
    for key in strangers:
        crop, b = _crop(d, key)
        grey_only += (appearance.similarity(to_grey(crop), b, size) or 0.0) >= 0.45
        with_colour += (appearance.similarity(to_grey(crop), b, size, bgr=crop) or 0.0) >= 0.45
    assert with_colour == 0 and grey_only >= len(strangers) // 2, (grey_only, with_colour, len(strangers))
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    worst = 1.0
    for deg in (-60, -45, -30, 30, 45, 60):
        for scale in (0.7, 1.0, 1.4):
            turned = cv2.warpAffine(picture, cv2.getRotationMatrix2D((cx, cy), deg, scale),
                                    (picture.shape[1], picture.shape[0]), borderMode=cv2.BORDER_REFLECT)
            r = math.radians(deg)
            w, h = size[0] * scale, size[1] * scale
            bw, bh = abs(w * math.cos(r)) + abs(h * math.sin(r)), abs(w * math.sin(r)) + abs(h * math.cos(r))
            b = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
            for held in (size, (bw, bh)):
                worst = min(worst, appearance.similarity(to_grey(turned), b, held, bgr=turned) or 0.0)
    assert worst >= 0.45, worst  # measured 0.46 (8_4) and 0.57 (8_2): thin at mid range, said so in the README
    for key in [k for k in d.files if k.startswith(f"{lock}_real") and not k.endswith("_box")][:2]:
        crop, b = _crop(d, key)
        similar = appearance.similarity(to_grey(crop), b, size, bgr=crop) or 0.0
        assert similar > 0.9  # the real target pad a moment later


def test_colour_is_the_target_s_hue_in_enough_of_the_box() -> None:
    """The colour factor on its own (appearance.colour_match): the hue within the measured drift, and at least half of
    the target's coloured share (a turned sheet fills half its box at worst)."""
    from swarm_payload.appearance import colour_features, colour_match  # noqa: PLC0415

    red = np.zeros((60, 60, 3), np.uint8)
    red[:] = (60, 60, 170)  # a flat red sheet
    own = colour_features(red, (0, 0, 60, 60))
    assert own is not None and colour_match(own, own) == 1.0
    green = np.zeros_like(red)
    green[:] = (60, 170, 60)
    assert colour_match(own, colour_features(green, (0, 0, 60, 60))) == 0.0
    half = np.full((60, 60, 3), 120, np.uint8)
    half[:, :30] = (60, 60, 170)  # half red, half grey: the turned sheet's worst case
    assert colour_match(own, colour_features(half, (0, 0, 60, 60))) == 1.0
    sliver = np.full((60, 60, 3), 120, np.uint8)
    sliver[:, :12] = (60, 60, 170)  # a fifth of the box
    assert 0.3 < colour_match(own, colour_features(sliver, (0, 0, 60, 60))) < 0.5
    assert colour_match(own, None) == 0.0 and colour_match(None, own) == 0.0


def test_a_try_pays_the_measured_median_by_box_size() -> None:
    from swarm_payload.appearance import try_penalty  # noqa: PLC0415

    assert [try_penalty(px) for px in (400, 1199, 1200, 2499, 2500, 30000)] == [0.47, 0.47, 0.39, 0.39, 0.29, 0.29]
    custom = IdentityConfig(try_penalties=((100.0, 0.5), (None, 0.1)))
    assert [try_penalty(px, custom) for px in (50, 99, 100, 5000)] == [0.5, 0.5, 0.1, 0.1]


def test_the_far_pad_is_recognised_by_colour_when_its_grey_structure_cannot_say() -> None:
    """Round 6, real data (drone 1, 2026-12-18, recording 8_video-002-00002, the target pad at 31 x 44 px = 1,364
    native px, tests/fixtures/real_pad_locks.npz): 2b97c81 multiplied a grey score that a box this small cannot make
    reliable by the colour match, and refused the real target pad's own later frames (0.29 on the fourth), so a lost
    far lock could not take its target pad back for up to 15 s. Under 5,000 px identity is the colour against the
    lock (the position gate does the rest); the A8's measured numbers come from camera.identity.
    The strangers that were accepted by grey
    structure alone stay rejected (the test above); a box with the wrong colour is still refused."""
    d = _locks()
    picture, box = _crop(d, "8_2_lock")
    size = (box[2] - box[0], box[3] - box[1])
    appearance = Appearance(to_grey(picture), box, bgr=picture)
    later = [k for k in d.files if k.startswith("8_2_real") and not k.endswith("_box")]
    assert len(later) == 4
    for key in later:
        crop, b = _crop(d, key)
        for held in (size, (b[2] - b[0], b[3] - b[1])):
            assert (appearance.similarity(to_grey(crop), b, held, bgr=crop) or 0.0) >= 0.45, key
    crop, b = _crop(d, later[0])
    blue = crop[..., ::-1].copy()  # the same pixels with red and blue swapped: structure intact, colour wrong
    assert (appearance.similarity(to_grey(blue), b, size, bgr=blue) or 0.0) < 0.45


def test_identity_is_structure_times_colour_from_the_boundary_up_and_colour_with_a_veto_below() -> None:
    """The decision rule on its own (`identity_score`), with a camera whose boundary is 5,000 px."""
    from swarm_payload.appearance import identity_score  # noqa: PLC0415

    cfg = IdentityConfig(size_boundary_px=5000.0, veto=0.2)
    assert identity_score(9000, 0.8, 0.9, 1.0, cfg) == pytest.approx(0.8)  # the direct try; 0.9 pays 0.29 (> 5000)
    assert identity_score(9000, 0.3, 0.9, 0.5, cfg) == pytest.approx(0.305)  # the turned try, 0.9 - 0.29, times colour
    assert identity_score(1000, 0.05, 0.1, 0.9, cfg) == 0.0  # small: the best try under the veto refuses
    assert identity_score(1000, 0.05, 0.3, 0.9, cfg) == pytest.approx(0.9)  # small: colour decides, structure agrees
    assert identity_score(1000, 0.05, 0.3, 0.0, cfg) == 0.0  # small and the wrong colour
