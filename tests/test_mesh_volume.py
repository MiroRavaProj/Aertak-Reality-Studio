# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Bricks of the 3D mesh (#60, #61): which vertices are on a brick's sides, and joining finished bricks by key."""

from __future__ import annotations

import math

import numpy as np

from _mesh_testkit import grid
from engine.mesh.check import check
from engine.mesh.mesh import Mesh
from engine.mesh.tsdf import KEY_BIAS, Brick
from engine.mesh.volume import decimate_seams, finish_workers, free_ram_bytes, join_finished, on_brick_sides


def _key(g, d) -> np.ndarray:
    g = np.asarray(g, np.int64) + KEY_BIAS
    return (((g[:, 2] << 40) | (g[:, 1] << 20) | g[:, 0]) << 3) | np.asarray(d, np.int64)


def test_only_edges_lying_in_a_side_are_on_it() -> None:
    brick = Brick(np.array([1, 0, 0]), np.array([3, 2, 4]))     # x from 8 to 24, y from 0 to 16
    keys = _key([[8, 5, 3], [8, 5, 3], [7, 5, 3], [24, 9, 0], [12, 16, 2], [12, 16, 2], [12, 9, 31], [8, 5, 3]],
                [2, 1, 1, 4, 1, 2, 4, 6])
    np.testing.assert_array_equal(on_brick_sides(keys, brick), [True, False, False, True, True, False, False, True])


def _half(x0: float, x1: float, locked_x: float) -> Mesh:
    m = grid(4, size=1.0)
    m.vertices[:, 0] = x0 + m.vertices[:, 0] * (x1 - x0)
    g = np.rint(m.vertices[:, :2] * 4).astype(np.int64)
    m.keys = _key(np.c_[g, np.zeros(len(g), np.int64)], np.full(len(g), 4))
    m.locked = np.isclose(m.vertices[:, 0], locked_x)
    return m


def test_finished_bricks_join_at_their_locked_vertices_only() -> None:
    left, right = _half(0.0, 1.0, 1.0), _half(1.0, 2.0, 1.0)
    # An interior vertex of each half happens to share a key with the other's: it must not be merged.
    right.keys[right.vertex_count // 2] = left.keys[left.vertex_count // 2]
    joined = join_finished([left, right])
    assert joined.vertex_count == left.vertex_count + right.vertex_count - 5
    report = check(joined)
    assert report.ok() and report.parts == 1 and report.boundary_loops == 1


def test_finishing_workers_follow_the_memory() -> None:
    assert finish_workers(free_bytes=0) == 1
    assert finish_workers(free_bytes=1 << 40) >= 1
    free = free_ram_bytes()
    assert free is None or free > 0


def test_the_seam_pass_works_on_the_band_and_leaves_the_rest_alone() -> None:
    from engine.mesh.volume import decimate_seams
    joined = join_finished([_half(0.0, 1.0, 1.0), _half(1.0, 2.0, 1.0)])
    far = np.abs(joined.vertices[:, 0] - 1.0) > 0.6
    far_points = np.unique(joined.vertices[far], axis=0)
    out = decimate_seams(joined, 1e-6, rings=1)
    assert out.face_count < joined.face_count and out.locked is None
    report = check(out)
    assert report.ok() and report.parts == 1 and report.boundary_loops == 1, str(report)
    kept = np.unique(out.vertices[np.abs(out.vertices[:, 0] - 1.0) > 0.6], axis=0)
    np.testing.assert_array_equal(kept, far_points)
    assert np.abs(out.vertices[:, 2]).max() < 1e-9          # flat stays flat


def test_the_seam_pass_never_gives_an_edge_outside_its_band_a_third_face() -> None:
    # A fan around a side vertex (the band), and outside it three tents, each over two of the fan's rim vertices
    # (r0-r2, r2-r4, r4-r0): those edges already have two faces. Collapsing the fan's middle onto r0 would make
    # faces on r0-r2 and r4-r0 inside the band too.
    rim = [(math.cos(k * math.pi / 3), math.sin(k * math.pi / 3), 0.0) for k in range(6)]
    v = [(0.0, 0.0, 0.0)] + rim
    f = [(0, 1 + k, 1 + (k + 1) % 6) for k in range(6)]
    for i, j in ((0, 2), (2, 4), (4, 0)):
        a, b = 1 + i, 1 + j
        mid = (np.array(v[a]) + np.array(v[b])) / 2
        v.append(tuple(mid * 1.6 + [0, 0, 0.5]))
        f.append((b, a, len(v) - 1))
        v.append(tuple(mid * 1.6 + [0, 0, -0.5]))
        f.append((a, b, len(v) - 1))
    mesh = Mesh(np.array(v), np.array(f, np.int64))
    mesh.locked = np.zeros(len(v), bool)
    mesh.locked[0] = True
    out = decimate_seams(mesh, 0.5, rings=1)
    report = check(out, allow_nonmanifold_vertices=True)
    assert report.nonmanifold_edges == 0 and report.misoriented_edges == 0
