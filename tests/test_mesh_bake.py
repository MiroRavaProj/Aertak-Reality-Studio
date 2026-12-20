# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Mesh colour from views on the GPU (#62): a coloured ball seen from around bakes back to its colours, a view
where the point is hidden never paints it, and a small memory budget gives the same colours."""

from __future__ import annotations

import numpy as np

from _mesh_testkit import sphere
from engine.backend.compute.gpu import CommandRecorder, GpuRuntime
from engine.backend.compute.kernels import KernelLibrary
from engine.mesh.bake import Baker, ColourView
from test_mesh_tsdf import FOCAL, SIZE, _around, _sphere_depth, _view


def _paint(p: np.ndarray) -> np.ndarray:
    """The ball's colour at a point: smooth, every channel different."""
    return np.clip(np.c_[128 + 100 * p[:, 0], 128 + 100 * p[:, 1], 128 + 100 * p[:, 2]], 0, 255)


def _coloured(eye, target=(0.0, 0.0, 0.0)) -> ColourView:
    v = _view(eye, target, depth_of=_sphere_depth(1.0))
    m = np.asarray(v.world_to_view)
    px, py = np.meshgrid(np.arange(SIZE) + 0.5, np.arange(SIZE) + 0.5)
    d = np.stack([(px - SIZE / 2) / FOCAL, (py - SIZE / 2) / FOCAL, np.ones_like(px)], axis=-1) @ m[:3, :3]
    hit = np.asarray(eye, float) + np.nan_to_num(v.depth)[..., None] * d
    colour = np.where(np.isfinite(v.depth)[..., None], _paint(hit.reshape(-1, 3)).reshape(SIZE, SIZE, 3), 0)
    return ColourView(v.world_to_view, v.fx, v.fy, v.cx, v.cy, v.width, v.height, v.depth,
                      colour=(colour + 0.5).astype(np.uint8))


def _baker(device, **kw) -> Baker:
    return Baker(CommandRecorder(GpuRuntime(device)), KernelLibrary(device), **kw)


def test_a_coloured_ball_bakes_back_to_its_colours(gpu_device) -> None:
    views = [_coloured(e) for e in _around(3.5, 8)]
    ball = sphere(3)
    normals = ball.vertices / np.linalg.norm(ball.vertices, axis=1, keepdims=True)
    rgb, seen = _baker(gpu_device, near=0.03).bake(ball.vertices, normals, views)
    assert seen.all()
    err = np.abs(rgb.astype(float) - _paint(ball.vertices))
    assert np.median(err) < 2.0 and err.max() < 12.0


def test_a_hidden_point_is_never_painted_by_the_view_that_cannot_see_it(gpu_device) -> None:
    point = np.array([[0.0, 0.0, 0.0]])
    m = np.eye(4)
    m[2, 3] = 10.0                           # looks along +z at the point, 10 away
    size = 8
    sees = ColourView(m, 8.0, 8.0, 4.0, 4.0, size, size, np.full((size, size), 10.0, np.float32),
                      colour=np.full((size, size, 3), 50, np.uint8))
    near_m = np.eye(4)
    near_m[2, 3] = 2.0                       # much closer, so much heavier, but something at depth 1 hides it
    hidden = ColourView(near_m, 8.0, 8.0, 4.0, 4.0, size, size, np.full((size, size), 1.0, np.float32),
                        colour=np.full((size, size, 3), 250, np.uint8))
    rgb, seen = _baker(gpu_device, near=0.1).bake(point, None, [hidden, sees])
    assert seen[0] and (rgb[0] == 50).all()
    rgb, seen = _baker(gpu_device, near=0.1).bake(point, None, [hidden])
    assert not seen[0] and (rgb[0] == 0).all()


def test_a_small_budget_gives_the_same_colours(gpu_device) -> None:
    views = [_coloured(e) for e in _around(3.5, 6)]
    ball = sphere(3)
    normals = ball.vertices / np.linalg.norm(ball.vertices, axis=1, keepdims=True)
    big = _baker(gpu_device, near=0.03).bake(ball.vertices, normals, views)
    small = _baker(gpu_device, near=0.03, budget=200_000).bake(ball.vertices, normals, views)
    np.testing.assert_array_equal(big[0], small[0])
    np.testing.assert_array_equal(big[1], small[1])
