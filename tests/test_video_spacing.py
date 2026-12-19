"""What the next photo adds (#90): the new part of the view and the depth seen, on made-up pairs of pictures."""
from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from engine.survey import video
from engine.survey.choice import Seen, compose, new_part


def _texture(high: int, wide: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.random((high // 4, wide // 4)).astype(np.float32)
    return cv2.GaussianBlur(cv2.resize(noise, (wide, high), interpolation=cv2.INTER_CUBIC), (0, 0), 1.2)


def _warp(picture: np.ndarray, affine: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.warpAffine(picture, affine, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _grey(picture: np.ndarray) -> np.ndarray:
    return np.uint8(np.clip(picture * 255, 0, 255))


def _shifted(dx: float) -> tuple[np.ndarray, np.ndarray]:
    """A 320 × 180 view of a larger scene, and the same view moved by ``dx`` of its width."""
    scene = _texture(400, 800)
    before = scene[100:280, 200:520]
    after = _warp(scene, np.float32([[1, 0, -200 - dx * 320], [0, 1, -100]]), (320, 180))
    return _grey(before), _grey(after)


def test_a_shift_by_a_tenth_is_a_tenth_new_with_no_depth():
    before, after = _shifted(0.1)
    affine, parallax = video.step(before, after)
    assert new_part(affine) == pytest.approx(0.1, abs=0.01)
    assert parallax < 0.002


def test_a_shift_and_back_composes_to_nothing():
    before, after = _shifted(0.06)
    there, p1 = video.step(before, after)
    back, p2 = video.step(after, before)
    seen = Seen([(None, math.inf), (there, p1), (back, p2)])
    assert seen.far(0, 2) == pytest.approx(new_part(compose(there, back)) + 2 * (p1 + p2))
    assert new_part(compose(there, back)) < 0.01
    assert seen.far(0, 2) < 0.02  # Where adding the movements up says 0.12.


def test_a_zoom_in_by_a_tenth_shows_about_a_sixth_new():
    zoom = np.array([[1.1, 0.0, -0.05], [0.0, 1.1, -0.05]])
    assert new_part(zoom) == pytest.approx(1 - 1 / 1.1 ** 2, abs=0.01)  # 0.17
    assert new_part(np.linalg.inv(np.vstack([zoom, [0, 0, 1]]))[:2]) == pytest.approx(0.17, abs=0.01)  # And out.


def test_two_layers_that_move_apart_show_depth():
    near, far = _texture(180, 320, 1), _texture(180, 320, 2)
    mask = np.zeros((180, 320), np.float32)
    mask[:, 140:] = 1.0  # The right part is near, and moves twice as far.
    before = _grey(far * (1 - mask) + near * mask)
    moved_far = _warp(far, np.float32([[1, 0, -8], [0, 1, 0]]), (320, 180))
    moved_near = _warp(near, np.float32([[1, 0, -24], [0, 1, 0]]), (320, 180))
    moved_mask = _warp(mask, np.float32([[1, 0, -24], [0, 1, 0]]), (320, 180))
    after = _grey(moved_far * (1 - moved_mask) + moved_near * moved_mask)
    _, layered = video.step(before, after)
    _, flat = video.step(*_shifted(24 / 320))
    assert layered > 5 * max(flat, 0.0005)


def test_nothing_in_common_is_infinitely_far():
    blank = np.full((180, 320), 128, np.uint8)
    assert video.step(blank, blank) == (None, math.inf)
    seen = Seen([(None, math.inf), (None, math.inf), (np.eye(3)[:2], 0.0)])
    assert seen.far(0, 2) == math.inf
    assert seen.far(1, 2) == 0.0  # From after the gap on.


def test_a_wobble_that_comes_back_adds_no_photos():
    """A hand that shakes 3% one way and back: adding the movements up takes a photo every other step; what is seen
    takes those of the time rule alone."""
    there = np.array([[1.0, 0.0, 0.03], [0.0, 1.0, 0.0]])
    back = np.array([[1.0, 0.0, -0.03], [0.0, 1.0, 0.0]])
    steps = [(None, math.inf)] + [(there if k % 2 else back, 0.0005) for k in range(1, 80)]
    times = [k / 8 for k in range(80)]
    scores = [1.0] * 80
    flat = video.choose(times, scores, [0.03] * 79, video.SHIFT)
    seen = video.choose(times, scores, Seen(steps).far, video.SHIFT)
    alone = video.choose(times, scores, [0.0] * 79, video.SHIFT)
    assert seen == alone
    assert len(flat) > 1.3 * len(alone)


def _measured(moves: list[float], seconds: float) -> video.Measured:
    rows = [(k, k / 8, 1.0 + (k % 3) * 0.1, math.nan, 0, m) for k, m in enumerate(moves)]
    return video.Measured(rows, video.Rules(), seconds)


def test_a_plan_gives_about_the_photos_asked_for_spaced_alike():
    rng = np.random.default_rng(3)
    fast = _measured([math.inf] + list(rng.uniform(0.02, 0.06, 799)), 100.0)  # Turning all the time,
    slow = _measured([math.inf] + list(rng.uniform(0.0, 0.004, 799)), 100.0)  # standing nearly still.
    one, two = video.plan([fast, slow], 120)
    assert 110 <= len(one) + len(two) <= 120
    assert len(one) > 2 * len(two)  # The photos go where the camera moves,
    even = 8 * 200 / 120  # candidates between photos spread evenly over both,
    assert max(np.diff(two)) <= even * video.BOUND + 1  # and are never further apart than the bound allows.
    assert video.plan([fast], 10 ** 6) == [fast.walked(1e-3, video.MOST)]  # As many as there are.


def test_a_plan_survives_being_kept_for_later(tmp_path):
    import pickle
    found = _measured([math.inf, 0.01, 0.2, 0.03], 0.5)
    again = pickle.loads(pickle.dumps(found))
    assert again.walked(0.1, 1.0) == found.walked(0.1, 1.0)


def test_about_so_many_photos_is_only_following_the_camera():
    video.check_rate(video.AUTO, photos=100)
    for how in ({"rate": 2.0}, {"rate": video.AUTO, "every": 3}):
        with pytest.raises(ValueError):
            video.check_rate(how.pop("rate"), photos=100, **how)
    with pytest.raises(ValueError):
        video.check_rate(video.AUTO, photos=-1)
