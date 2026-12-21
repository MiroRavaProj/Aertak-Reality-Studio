"""The view leaves out splats longer than half the camera span, by default (#150).

The camera span is the largest distance between two camera centres; a splat's length is its 3-sigma extent
along its longest axis, as the rasterizer bounds its footprint. Both are lengths, so the rule holds in any
units: the same scene scaled by 1,000 gives the same picture. Exports keep every splat."""
from __future__ import annotations

import numpy as np
import pytest

from engine.data.dataset import simple_camera
from engine.frontend.scene import CameraSet
from engine.frontend.viewer.camera import camera_span
from engine.frontend.viewer.viewer import Viewer

SIZE = 64
SPAN = 10.0     # two photos this far apart: splats longer than 5 are left out


def _drawn(gpu_device, sigma: float, *, units: float = 1.0, cameras: int = 2, show_all: bool = False) -> bool:
    """Whether one bright splat of this sigma, ahead of the view, lights the centre of the picture."""
    viewer = Viewer(gpu_device, width=SIZE, height=SIZE, max_splats=16)
    photos = [simple_camera(SIZE, SIZE, eye=(x * units, 0.0, 0.0), target=(x * units, 0.0, units))
              for x in (-SPAN / 2, SPAN / 2)][:cameras]
    if photos:
        viewer.attach_scene([CameraSet("photos", tuple((f"p{i}", c) for i, c in enumerate(photos)))])
    viewer.workspace.hide_huge = viewer.workspace.hide_huge and not show_all
    sh0 = (1.0 - 0.5) / 0.28209479
    viewer.show_model(dict(
        means=np.array([[0.0, 0.0, 20.0 * units]], np.float32),
        log_scales=np.full((1, 3), np.log(sigma * units), np.float32),
        rot_quats=np.array([[1, 0, 0, 0]], np.float32), opacities=np.array([0.9], np.float32),
        color_logits=np.full((1, 3), sh0, np.float32), features_rest=None))
    view = simple_camera(SIZE, SIZE, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, units), z_far=100.0 * units)
    image = viewer.render_image(view, SIZE, SIZE)
    return bool(image[SIZE // 2, SIZE // 2].min() > 0.5)


@pytest.mark.parametrize("units", [1.0, 1000.0])
def test_a_splat_longer_than_half_the_camera_span_is_left_out_until_all_are_shown(gpu_device, units) -> None:
    over, under = 0.9, 0.75     # lengths 5.4 and 4.5 against a limit of 5
    assert not _drawn(gpu_device, over, units=units)
    assert _drawn(gpu_device, over, units=units, show_all=True)
    assert _drawn(gpu_device, under, units=units)


def test_without_two_cameras_apart_nothing_is_left_out(gpu_device) -> None:
    assert _drawn(gpu_device, 50.0, cameras=0)    # a model opened alone
    assert _drawn(gpu_device, 50.0, cameras=1)


def test_the_camera_span_is_the_largest_distance_between_two_camera_centres() -> None:
    eyes = [(0, 0, 0), (3, 4, 0), (1, 1, 1), (-1, 0, 0)]
    cams = [simple_camera(8, 8, eye=e, target=(e[0], e[1], e[2] + 1)) for e in eyes]
    assert camera_span(cams) == pytest.approx(np.hypot(4, 4))
    assert camera_span(cams[:1]) == 0.0
    assert camera_span([cams[1], cams[1]]) == 0.0
