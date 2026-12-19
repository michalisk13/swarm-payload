"""Camera motion from the picture: a known warp of a textured scene is recovered, the target's own box does not
count, and a frame with nothing to follow gives no matrix, never a guess."""

from __future__ import annotations

import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from swarm_payload.egomotion import EgoMotion, apply_h, jacobian  # noqa: E402

W, H = 1280, 720


def scene(seed: int = 1) -> np.ndarray:
    """A field-like texture: blurred noise at two scales plus a few hard edges, in colour."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (H // 8, W // 8, 3), dtype=np.uint8)
    img = cv2.resize(base, (W, H), interpolation=cv2.INTER_CUBIC)
    fine = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3), dtype=np.uint8), (0, 0), 2.0)
    img = cv2.addWeighted(img, 0.6, fine, 0.9, -40)
    for _ in range(40):
        x, y = int(rng.integers(50, W - 100)), int(rng.integers(50, H - 100))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(15, 60)), y + int(rng.integers(15, 60))),
                      tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    return img


def warp(img: np.ndarray, dx: float, dy: float, deg: float) -> tuple[np.ndarray, np.ndarray]:
    m = cv2.getRotationMatrix2D((W / 2, H / 2), deg, 1.0)
    m[:, 2] += (dx, dy)
    h = np.vstack([m, [0, 0, 1]])
    return cv2.warpPerspective(img, h, (W, H), borderMode=cv2.BORDER_REFLECT), h


@pytest.mark.parametrize(("dx", "dy", "deg"), [(0, 0, 0), (12, -7, 0), (-30, 20, 1.5), (45, 0, -2.5)])
def test_a_known_motion_is_recovered_to_a_pixel_over_the_picture(dx: float, dy: float, deg: float) -> None:
    a = scene()
    b, truth = warp(a, dx, dy, deg)
    ego = EgoMotion()
    assert ego(a) is None  # nothing before it
    result = ego(b)
    assert result is not None and result.h is not None and result.inliers >= 50
    points = [(x, y) for x in (100, 640, 1180) for y in (80, 360, 640)]
    errors = [math.dist(apply_h(result.h, x, y), (truth @ [x, y, 1])[:2]) for x, y in points]
    assert max(errors) < 1.5, errors


def test_the_target_box_is_masked_so_its_own_motion_is_not_the_cameras() -> None:
    a = scene()
    b = a.copy()
    box = (500, 250, 640, 380)
    b[250:380, 500:640] = np.roll(a[250:380, 500:640], 25, axis=1)  # the target moves 25 px alone
    ego = EgoMotion()
    ego(a, box)
    result = ego(b, box)
    assert result is not None and result.h is not None
    assert math.dist(apply_h(result.h, 570, 315), (570, 315)) < 1.0  # the camera did not move: the identity
    # The features are not taken from the box: a mask that covers the whole picture leaves nothing to follow.
    ego = EgoMotion()
    ego(a, (0, 0, W, H))
    result = ego(b, (0, 0, W, H))
    assert result is not None and result.h is None


def test_nothing_to_follow_gives_no_matrix_not_a_guess() -> None:
    flat = np.full((H, W, 3), 130, np.uint8)
    ego = EgoMotion()
    ego(flat)
    result = ego(flat)
    assert result is not None and result.h is None
    a = scene()
    ego = EgoMotion()
    ego(a)
    unrelated = scene(seed=9)  # a different picture 2 s later: nothing matches
    result = ego(unrelated)
    assert result is not None and (result.h is None or result.inliers < 40)
    ego.reset()
    assert ego(a) is None


def test_the_jacobian_is_the_matrixs_derivative() -> None:
    h = (1.01, 0.02, 5.0, -0.01, 0.99, -3.0, 1e-5, -2e-5, 1.0)
    x, y, eps = 400.0, 300.0, 1e-3
    jxx, jxy, jyx, jyy = jacobian(h, x, y)
    ax, ay = apply_h(h, x + eps, y)
    bx, by = apply_h(h, x, y + eps)
    cx, cy = apply_h(h, x, y)
    assert jxx == pytest.approx((ax - cx) / eps, rel=1e-3) and jyx == pytest.approx((ay - cy) / eps, rel=1e-3)
    assert jxy == pytest.approx((bx - cx) / eps, rel=1e-3) and jyy == pytest.approx((by - cy) / eps, rel=1e-3)


def test_the_airframe_fixed_to_the_camera_does_not_outvote_a_featureless_background() -> None:
    """Review 2: the landing leg's red bands and edges are fixed in the picture; with little texture elsewhere
    their features say "no motion". Masked, they do not count."""
    rng = np.random.default_rng(4)
    soft = cv2.GaussianBlur(scene(2), (0, 0), 25)  # the ground: almost no corners
    soft = cv2.addWeighted(soft, 0.2, np.full_like(soft, 110), 0.8, 0)
    y0, x1 = int(0.55 * H), int(0.3 * W)
    leg = rng.integers(0, 255, (H - y0, x1, 3), dtype=np.uint8)
    a, b = soft.copy(), np.roll(soft, 30, axis=1).copy()  # the ground pans 30 px
    a[y0:, :x1] = b[y0:, :x1] = leg  # the leg does not move with the picture
    plain, masked = EgoMotion(), EgoMotion(masks=((0.0, 0.55, 0.3, 1.0),))
    plain(a)
    wrong = plain(b)
    masked(a)
    right = masked(b)
    assert wrong is not None and wrong.h is not None and abs(apply_h(wrong.h, 800, 300)[0] - 800) < 5  # "no motion"
    assert right is None or right.h is None or abs(apply_h(right.h, 800, 300)[0] - 830) < 3  # never the leg's vote


def test_a_measure_that_has_used_its_budget_is_abandoned_between_stages_and_counted() -> None:
    """The Pi's p99 is 8 ms and its worst 41 ms: a frame that overruns gives no result (the tracks widen), not a
    late one. A fake clock that moves 30 ms a reading against a 25 ms budget."""
    ticks = iter(range(0, 10_000, 30))
    a = scene()
    b, _ = warp(a, 12, -7, 0)
    ego = EgoMotion(budget_ms=25.0, clock=lambda: next(ticks) / 1e3)
    assert ego(a) is None
    result = ego(b)
    assert result is not None and result.h is None and result.overrun and ego.overruns >= 1
    free = EgoMotion(budget_ms=0.0)
    free(a)
    done = free(b)
    assert done is not None and done.h is not None and not done.overrun  # no budget: as before
