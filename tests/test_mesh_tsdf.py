# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""TSDF fusion and marching tetrahedra on the GPU (#60), on depth rendered analytically: the surface comes out
where it is, closed and wound outward, and bricks fused apart join into exactly the mesh fused whole."""

from __future__ import annotations

import numpy as np
import pytest

from engine.backend.compute.gpu import CommandRecorder, GpuRuntime
from engine.backend.compute.kernels import KernelLibrary
from engine.data.dataset import build_view_matrix
from engine.mesh.check import check
from engine.mesh.tsdf import DepthView, Grid, TsdfFusion, fuse_volume, join, key_coordinates

SIZE = 96
FOCAL = 96.0


def _view(eye, target=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0), depth_of=None) -> DepthView:
    eye = np.asarray(eye, float)
    if abs(np.dot(np.asarray(up, float), (np.asarray(target) - eye) / np.linalg.norm(np.asarray(target) - eye))) > 0.99:
        up = (0.0, 1.0, 0.0)
    m = build_view_matrix(eye, np.asarray(target, float), np.asarray(up, float)).astype(np.float64)
    view = DepthView(m, FOCAL, FOCAL, SIZE / 2, SIZE / 2, SIZE, SIZE, None)
    # The ray of each pixel centre, as view-space direction with z = 1, then in the world.
    px, py = np.meshgrid(np.arange(SIZE) + 0.5, np.arange(SIZE) + 0.5)
    d_view = np.stack([(px - SIZE / 2) / FOCAL, (py - SIZE / 2) / FOCAL, np.ones_like(px)], axis=-1)
    d_world = d_view @ m[:3, :3]
    view.depth = depth_of(eye, d_world)
    return view


def _sphere_depth(radius: float):
    def depth(eye, d):
        # |eye + t d|^2 = r^2 with d's view z equal to 1: t is the view depth.
        a = np.sum(d * d, axis=-1)
        b = 2.0 * d @ eye
        c = eye @ eye - radius ** 2
        disc = b * b - 4 * a * c
        t = (-b - np.sqrt(np.maximum(disc, 0.0))) / (2 * a)
        return np.where(disc > 0, t, np.nan)
    return depth


def _plane_depth(height: float):
    def depth(eye, d):
        t = (height - eye[2]) / d[..., 2]
        return np.where(t > 0, t, np.nan)
    return depth


def _around(radius: float, count: int, heights=(-0.5, 0.6)) -> list[np.ndarray]:
    eyes = []
    for k, h in enumerate(heights):
        for i in range(count):
            a = 2 * np.pi * (i + 0.5 * k) / count
            eyes.append(np.array([np.cos(a), np.sin(a), h]) * radius)
    eyes += [np.array([0.0, 0.0, radius]), np.array([0.0, 0.0, -radius])]
    return eyes


def _fusion(device) -> TsdfFusion:
    return TsdfFusion(CommandRecorder(GpuRuntime(device)), KernelLibrary(device))


def test_a_sphere_fused_from_depth_is_closed_round_and_faces_out(gpu_device) -> None:
    views = [_view(e, depth_of=_sphere_depth(1.0)) for e in _around(3.5, 8)]
    voxel = 0.04
    grid = Grid.covering([-1.3] * 3, [1.3] * 3, voxel)
    raw = fuse_volume(_fusion(gpu_device), grid, views, brick_blocks=64)
    mesh, _ = join(raw)
    assert mesh.face_count > 1000
    report = check(mesh)
    assert report.ok(), str(report)
    assert report.boundary_edges == 0 and report.parts == 1
    r = np.linalg.norm(mesh.vertices, axis=1)
    err = np.abs(r - 1.0)
    assert np.median(err) < voxel / 4 and err.max() < voxel
    # Wound outward: positive enclosed volume close to the ball's.
    p = mesh.vertices[mesh.faces]
    volume = np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0
    assert volume == pytest.approx(4.0 / 3.0 * np.pi, rel=0.03)


def test_a_plane_seen_from_above_is_flat_and_faces_up(gpu_device) -> None:
    eyes = [np.array([x, y, 6.0]) for x in (-1.0, 1.0) for y in (-1.0, 1.0)]
    views = [_view(e, target=(e[0], e[1], 0.0), up=(0.0, 1.0, 0.0), depth_of=_plane_depth(0.3)) for e in eyes]
    voxel = 0.05
    grid = Grid.covering([-1.5, -1.5, -0.5], [1.5, 1.5, 1.0], voxel)
    mesh, _ = join(fuse_volume(_fusion(gpu_device), grid, views, brick_blocks=64))
    assert mesh.face_count > 100
    assert np.abs(mesh.vertices[:, 2] - 0.3).max() < 1e-3
    assert (mesh.face_normals()[:, 2] > 0.99).all()
    assert check(mesh).ok()


def test_bricks_fused_apart_join_into_the_mesh_fused_whole(gpu_device) -> None:
    views = [_view(e, depth_of=_sphere_depth(1.0)) for e in _around(3.5, 6)]
    grid = Grid.covering([-1.3] * 3, [1.3] * 3, 0.05)
    fusion = _fusion(gpu_device)
    whole, whole_keys = join(fuse_volume(fusion, grid, views, brick_blocks=64))
    parts = fuse_volume(fusion, grid, views, brick_blocks=2)
    assert len(parts) > 4
    joined, joined_keys = join(parts)
    np.testing.assert_array_equal(whole_keys, joined_keys)
    np.testing.assert_array_equal(whole.vertices, joined.vertices)
    same = lambda f: np.unique(np.sort(f, axis=1), axis=0)  # noqa: E731
    np.testing.assert_array_equal(same(whole.faces), same(joined.faces))
    assert check(joined).ok()


def test_too_many_live_blocks_splits_the_brick(gpu_device) -> None:
    views = [_view(e, depth_of=_sphere_depth(1.0)) for e in _around(3.5, 6)]
    grid = Grid.covering([-1.3] * 3, [1.3] * 3, 0.05)
    fusion = _fusion(gpu_device)
    whole, keys = join(fuse_volume(fusion, grid, views, brick_blocks=64))
    split, split_keys = join(fuse_volume(fusion, grid, views, brick_blocks=64, max_blocks=40))
    np.testing.assert_array_equal(keys, split_keys)
    g, direction = key_coordinates(keys)
    assert direction.min() >= 1 and direction.max() <= 7
    assert (g >= grid.lo * 8).all() and (g <= grid.hi * 8).all()


def test_bricks_finished_apart_join_closed_and_within_tolerance(gpu_device) -> None:
    from engine.mesh.finish import FinishSettings
    from engine.mesh.volume import BrickFinisher, decimate_seams, join_finished
    views = [_view(e, depth_of=_sphere_depth(1.0)) for e in _around(3.5, 8)]
    voxel = 0.04
    grid = Grid.covering([-1.3] * 3, [1.3] * 3, voxel)
    whole, _ = join(fuse_volume(_fusion(gpu_device), grid, views, brick_blocks=64))
    finisher = BrickFinisher(FinishSettings(tolerance=0.25 * voxel, min_faces=20), workers=1)
    fuse_volume(_fusion(gpu_device), grid, views, brick_blocks=2, on_brick=finisher.add)
    meshes = finisher.results()
    assert len(meshes) > 4
    joined = join_finished(meshes)
    report = check(joined)
    assert report.ok(), str(report)
    assert report.boundary_edges == 0 and report.parts == 1
    assert joined.face_count < 0.7 * whole.face_count
    err = np.abs(np.linalg.norm(joined.vertices, axis=1) - 1.0)
    assert err.max() < voxel
    # The dense bands left along the brick sides go in the seam pass, and the mesh stays closed.
    seamless = decimate_seams(joined, 0.25 * voxel)
    assert seamless.face_count < joined.face_count and seamless.locked is None
    report = check(seamless)
    assert report.ok() and report.boundary_edges == 0 and report.parts == 1, str(report)
    assert np.abs(np.linalg.norm(seamless.vertices, axis=1) - 1.0).max() < voxel


@pytest.mark.parametrize("offset", [1e-6, 1e-4, 1e-3])
def test_a_surface_a_hair_off_the_grid_makes_no_triangle_of_no_area(gpu_device, offset) -> None:
    # A plane just off a level of grid points, far from the origin (as a site of a few hundred metres is): the
    # cuts of the edges meeting at those points fall where a float cannot tell them from the points, and their
    # triangles would have no area (nor a direction to wind by).
    voxel, far = 0.05, np.array([500.0, 500.0, 0.0])
    grid = Grid.covering(far + [-1.5, -1.5, -0.5], far + [1.5, 1.5, 1.0], voxel)
    height = float(grid.origin[2]) + 16 * voxel + offset * voxel
    eyes = [far + [x, y, 6.0] for x in (-1.0, 1.0) for y in (-1.0, 1.0)]
    views = [_view(e, target=(e[0], e[1], 0.0), up=(0.0, 1.0, 0.0), depth_of=_plane_depth(height)) for e in eyes]
    mesh, _ = join(fuse_volume(_fusion(gpu_device), grid, views, brick_blocks=64))
    assert mesh.face_count > 100
    report = check(mesh)
    assert report.ok(), str(report)
    assert (mesh.face_normals()[:, 2] > 0.99).all()
