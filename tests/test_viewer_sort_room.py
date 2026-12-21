"""A view that needs more sort pairs than the viewer may hold still shows the model (#150).

A model with a few splats thousands of times its typical size, seen from inside: each giant covers the whole
frame, and they come first both in depth and in the level-of-detail order (opacity x area). Before, the sort
room went to them alone, every level-of-detail prefix still overflowed, and the view showed only the giants
(black on the Mac). Now the big splats are hidden, as the "Hide big splats" option does, and the model shows."""
from __future__ import annotations

import numpy as np

from engine.data.dataset import simple_camera
from engine.frontend.viewer.viewer import Viewer

SIZE = 256
ROOM = 200_000  # sort pairs the viewer may hold here: the giants alone need about 5 times that


def _model(rng) -> dict:
    """Bright small splats in front of the camera, and dark giants around it, nearer than the rest."""
    small, giant = 20_000, 1_000
    means = np.concatenate([
        np.c_[rng.uniform(-2, 2, (small, 2)), rng.uniform(8, 12, small)],
        np.c_[rng.uniform(-1, 1, (giant, 2)), rng.uniform(1, 3, giant)]]).astype(np.float32)
    log_scales = np.concatenate([np.full((small, 3), np.log(0.05)), np.full((giant, 3), np.log(500.0))])
    sh0_of = (np.array([1.0, 0.0]) - 0.5) / 0.28209479  # colour 1 (bright) and 0 (dark)
    colors = np.concatenate([np.full((small, 3), sh0_of[0]), np.full((giant, 3), sh0_of[1])])
    n = small + giant
    return dict(means=means, log_scales=log_scales.astype(np.float32),
                rot_quats=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
                opacities=np.concatenate([np.full(small, 0.9), np.full(giant, 0.3)]).astype(np.float32),
                color_logits=colors.astype(np.float32), features_rest=None)


def _view(viewer, data: dict) -> np.ndarray:
    viewer.show_model(data)
    camera = simple_camera(SIZE, SIZE, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0), z_far=1000.0)
    return viewer.render_image(camera, SIZE, SIZE).min(axis=2) > 0.5   # where the bright model shows


def _without_giants(data: dict) -> dict:
    return {k: (v[:20_000] if isinstance(v, np.ndarray) else v) for k, v in data.items()}


def test_a_view_past_the_sort_room_hides_the_giants_and_shows_the_model(gpu_device) -> None:
    data = _model(np.random.default_rng(150))
    expected = _view(Viewer(gpu_device, width=SIZE, height=SIZE, max_splats=32_000), _without_giants(data))
    viewer = Viewer(gpu_device, width=SIZE, height=SIZE, max_splats=32_000, max_sort_pairs=ROOM)
    viewer._pair_cap = lambda: ROOM     # the room a busy or small graphics card leaves the viewer

    shown = _view(viewer, data)

    assert expected.mean() > 0.1
    assert (shown & expected).sum() >= 0.95 * expected.sum(), (
        f"the model shows on {(shown & expected).sum() / expected.sum():.0%} of where it is")
    assert viewer.workspace.hide_big
    assert viewer._pipeline.max_sort_pairs == ROOM


def test_a_view_within_the_sort_room_hides_nothing(gpu_device) -> None:
    viewer = Viewer(gpu_device, width=SIZE, height=SIZE, max_splats=32_000)
    _view(viewer, _without_giants(_model(np.random.default_rng(150))))
    assert not viewer.workspace.hide_big
