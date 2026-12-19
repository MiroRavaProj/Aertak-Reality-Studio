# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Depth from the rasterizer (#50): expected and median depth of what each pixel sees, and the surface
model rendered from it (#51)."""

from __future__ import annotations

import numpy as np
import pytest

from engine.data.dataset import simple_camera
from engine.frontend.viewer import exports as X
from engine.frontend.viewer.viewer import Viewer

SIZE = 64


def _splats(means, scales, opacities, colors=None) -> dict:
    means = np.asarray(means, np.float32).reshape(-1, 3)
    n = len(means)
    scales = np.broadcast_to(np.asarray(scales, np.float32), (n, 3))
    return dict(means=means, log_scales=np.log(scales).astype(np.float32),
                rot_quats=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
                opacities=np.broadcast_to(np.asarray(opacities, np.float32), (n,)).copy(),  # 0 to 1, as the viewer takes them
                color_logits=(np.ones((n, 3), np.float32) if colors is None else np.asarray(colors, np.float32)),
                features_rest=None)


def _render(viewer, origin=0.0, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0)):
    cam = simple_camera(SIZE, SIZE, eye=eye, target=target, z_far=5000.0)
    return viewer.render_depth(cam, SIZE, SIZE, origin)


def _alpha(opacity: float, scale: float, depth: float) -> float:
    """A round splat's alpha at the centre pixel (half a pixel off its centre in x and y), with the
    rasterizer's 0.3 px^2 screen-space dilation and its 0.99 cap."""
    focal = (SIZE / 2) / np.tan(np.radians(30.0))
    var = (scale * focal / depth) ** 2 + 0.3
    return min(opacity * np.exp(-0.5 * 0.5 / var), 0.99)


def test_one_opaque_splat_renders_its_depth(gpu_device) -> None:
    viewer = Viewer(gpu_device, width=SIZE, height=SIZE, max_splats=16)
    viewer.show_model(_splats([[0, 0, 4.0]], [0.6, 0.6, 0.6], 1.0))
    rgba, expected, median = _render(viewer)
    c = SIZE // 2
    assert median[c, c] == pytest.approx(4.0, abs=1e-4)
    assert expected[c, c] == pytest.approx(4.0, abs=1e-4)
    assert np.isnan(median[0, 0]) and np.isnan(expected[0, 0])  # nothing drawn in the corner
    assert rgba[c, c, 3] > 0.9


def test_two_splats_blend_their_depths_and_the_median_takes_the_one_that_hides(gpu_device) -> None:
    c = SIZE // 2
    for front in (0.73, 0.27):  # 0.73 hides the back; 0.27 does not
        viewer = Viewer(gpu_device, width=SIZE, height=SIZE, max_splats=16)
        viewer.show_model(_splats([[0, 0, 3.0], [0, 0, 5.0]], [0.6, 0.6, 0.6], [front, 1.0]))
        _, expected, median = _render(viewer)
        a1, a2 = _alpha(front, 0.6, 3.0), _alpha(1.0, 0.6, 5.0)
        w1, w2 = a1, (1 - a1) * a2
        assert expected[c, c] == pytest.approx((w1 * 3 + w2 * 5) / (w1 + w2), abs=2e-3)
        assert median[c, c] == pytest.approx(3.0 if a1 > 0.5 else 5.0, abs=1e-4)


def test_a_faint_splat_alone_has_no_median_depth(gpu_device) -> None:
    viewer = Viewer(gpu_device, width=SIZE, height=SIZE, max_splats=16)
    viewer.show_model(_splats([[0, 0, 4.0]], [0.6, 0.6, 0.6], 0.27))
    _, expected, median = _render(viewer)
    c = SIZE // 2
    assert expected[c, c] == pytest.approx(4.0, abs=1e-4) and np.isnan(median[c, c])


def test_the_depth_render_leaves_the_colour_as_it_is(gpu_device) -> None:
    viewer = Viewer(gpu_device, width=SIZE, height=SIZE, max_splats=64)
    rng = np.random.default_rng(0)
    viewer.show_model(_splats(np.c_[rng.uniform(-1, 1, (40, 2)), rng.uniform(3, 6, 40)], [0.2, 0.2, 0.2],
                              rng.uniform(0.1, 0.95, 40), rng.uniform(-2, 2, (40, 3))))
    cam = simple_camera(SIZE, SIZE, eye=(0, 0, 0), target=(0, 0, 1))
    plain = viewer.render_image(cam, SIZE, SIZE, alpha=True)
    rgba, _, _ = viewer.render_depth(cam, SIZE, SIZE)
    # The depth kernel is compiled on its own, so the compiler may fuse its multiply-adds differently:
    # the same picture to the last bit of fp32 (measured 6e-8 on Vulkan), coverage exactly the same.
    assert np.abs(plain - rgba).max() <= 2.4e-7 and np.array_equal(plain[..., 3], rgba[..., 3])
    assert np.array_equal(plain, viewer.render_image(cam, SIZE, SIZE, alpha=True))  # depth is off again


def test_an_origin_keeps_millimetres_far_away(gpu_device) -> None:
    viewer = Viewer(gpu_device, width=SIZE, height=SIZE, max_splats=16)
    viewer.show_model(_splats([[0, 0, 0.0]], [60.0, 60.0, 60.0], 1.0))  # 1.6 px across from 2 km
    _, _, median = _render(viewer, origin=2000.0, eye=(0.0, 0.0, -2000.0), target=(0.0, 0.0, 0.0))
    assert median[SIZE // 2, SIZE // 2] == pytest.approx(2000.0, abs=2e-3)


def _ground_with_a_block(haze: bool) -> dict:
    """Flat splats tiling z = 0 on [-10, 10]^2, a block 2 high on |x|, |y| < 3, and optionally haze:
    faint splats 4 above the ground."""
    xs = np.arange(-10, 10.01, 0.25)
    gx, gy = np.meshgrid(xs, xs)
    z = np.where((np.abs(gx) < 3) & (np.abs(gy) < 3), 2.0, 0.0)
    means = np.c_[gx.ravel(), gy.ravel(), z.ravel()]
    scales, opacities = [[0.2, 0.2, 0.01]] * len(means), [0.99] * len(means)
    if haze:
        rng = np.random.default_rng(1)
        cloud = np.c_[rng.uniform(-8, 8, (400, 2)), np.full(400, 6.0)]
        means = np.r_[means, cloud]
        scales += [[0.4, 0.4, 0.4]] * len(cloud)
        opacities += [0.08] * len(cloud)  # haze, not a surface
    return _splats(means, np.array(scales), np.array(opacities))


@pytest.mark.parametrize("haze, samples", [(False, 1), (True, 1), (True, 3)])
def test_the_surface_model_is_the_rendered_top(gpu_device, haze, samples) -> None:
    viewer = Viewer(gpu_device, width=256, height=256, max_splats=8192)
    viewer.show_model(_ground_with_a_block(haze))
    frame = X.PlanFrame.of((0.0, 0.0, 1.0), True)
    extent, cell = (-8.0, 8.0, -8.0, 8.0, 0.0, 2.0 + (4.0 if haze else 0.0)), 0.25

    def depth(cam, w, h, origin):
        out = viewer.render_depth(cam, w, h, origin)
        return None if out is None else out[2]

    top = 100.0 if samples > 1 else 50.0  # several pixels per cell: the highest, as the DSM job takes it
    dem = X.render_surface(depth, frame, extent, cell, samples=samples, top=top)
    assert dem.shape == (64, 64) and (dem != X.NODATA).all()
    x = -8 + (np.arange(64) + 0.5) * cell
    gx, gy = np.meshgrid(x, -x)  # rows north to south
    block = (np.abs(gx) < 2.75) & (np.abs(gy) < 2.75)
    ground = (np.abs(gx) > 3.25) | (np.abs(gy) > 3.25)
    assert np.abs(dem[block] - 2.0).max() < 0.02
    assert np.abs(dem[ground]).max() < 0.02
    edge = ~block & ~ground  # one cell each side of the walls: roof or ground, never between
    assert (np.minimum(np.abs(dem[edge]), np.abs(dem[edge] - 2.0)) < 0.02).all()
    kept = X.render_surface(depth, frame, extent, cell, keep=lambda x, y: x < 0, samples=samples, top=top)
    assert (kept[:, 32:] == X.NODATA).all() and np.array_equal(kept[:, :32], dem[:, :32])


def test_where_the_model_hides_nothing_the_surface_model_has_no_height(gpu_device) -> None:
    viewer = Viewer(gpu_device, width=64, height=64, max_splats=16)
    viewer.show_model(_splats([[0, 0, 0.0]], [0.5, 0.5, 0.01], 0.99))
    frame = X.PlanFrame.of((0.0, 0.0, 1.0), True)

    def depth(cam, w, h, origin):
        return viewer.render_depth(cam, w, h, origin)[2]

    dem = X.render_surface(depth, frame, (-4.0, 4.0, -4.0, 4.0, 0.0, 1.0), 0.25)
    assert dem[16, 16] == pytest.approx(0.0, abs=0.02) and dem[0, 0] == X.NODATA
