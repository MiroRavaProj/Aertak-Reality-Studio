# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The 2.5D survey mesh (#59): the RTIN of a height raster keeps the vertical error within the tolerance,
spends triangles only where the surface bends, leaves holes where there is no height, and its tiles join
without cracks."""

from __future__ import annotations

import numpy as np

from engine.mesh.check import check
from engine.mesh.mesh import Edges
from engine.mesh.surface import TileSet, fill_small_holes, grid_error, surface_tiles, weld_tiles

CELL = 0.5


def _mesh(z, tol, levels=10):
    return surface_tiles(z, 100.0, 200.0, CELL, tol, levels=levels)


def test_a_tilted_plane_is_two_triangles() -> None:
    r, c = np.mgrid[0:65, 0:65]
    z = (0.3 * r - 0.1 * c + 5.0).astype(np.float32)
    (tile,) = _mesh(z, 0.01)
    assert tile.mesh.face_count == 2
    assert (tile.mesh.face_normals()[:, 2] > 0).all()
    assert grid_error(z, tile, 100.0, 200.0, CELL) < 1e-4


def test_a_step_is_split_along_the_step_only() -> None:
    z = np.zeros((129, 129), np.float32)
    z[:, 70:] = 3.0
    (tile,) = _mesh(z, 0.05)
    mesh = tile.mesh
    assert check(mesh).ok()
    assert grid_error(z, tile, 100.0, 200.0, CELL) <= 0.05
    # Small triangles crowd the step; the flat sides stay coarse.
    p = mesh.vertices[mesh.faces]
    area = mesh.face_areas()
    col = (p[..., 0].mean(axis=1) - 100.0) / CELL
    near = np.abs(col - 69.5) < 3
    assert area[near].max() < area[~near].max() / 50
    assert mesh.face_count < 0.1 * 2 * 128 * 128


def test_the_vertical_error_stays_within_the_tolerance_on_rough_ground() -> None:
    rng = np.random.default_rng(3)
    r, c = np.mgrid[0:129, 0:129]
    z = (np.sin(r / 9.0) * 2 + np.cos(c / 13.0) + rng.normal(0, 0.05, r.shape)).astype(np.float32)
    for tol in (0.05, 0.2, 0.5):
        (tile,) = _mesh(z, tol)
        assert grid_error(z, tile, 100.0, 200.0, CELL) <= tol + 1e-5
        assert check(tile.mesh).ok()
    coarse, fine = _mesh(z, 0.5)[0].mesh.face_count, _mesh(z, 0.05)[0].mesh.face_count
    assert coarse < fine


def test_no_triangle_where_there_is_no_height() -> None:
    r, c = np.mgrid[0:65, 0:65]
    z = (0.05 * r).astype(np.float32)
    z[20:30, 20:40] = np.nan
    (tile,) = _mesh(z, 0.1)
    mesh = tile.mesh
    assert check(mesh).ok() and check(mesh).boundary_loops == 2
    p = mesh.vertices[mesh.faces].mean(axis=1)
    col = (p[:, 0] - 100.0) / CELL - 0.5
    row = (200.0 - p[:, 1]) / CELL - 0.5
    inside = (row > 20) & (row < 29) & (col > 20) & (col < 39)
    assert not inside.any()


def test_tiles_share_their_border_vertices_and_join_without_cracks() -> None:
    rng = np.random.default_rng(1)
    r, c = np.mgrid[0:100, 0:150]
    z = (np.sin(r / 7.0) * 3 + np.sin(c / 5.0) + rng.normal(0, 0.1, r.shape)).astype(np.float32)
    tiles = _mesh(z, 0.3, levels=5)
    assert len(tiles) == 4 * 5
    # Every pair of neighbours keeps the same vertices on the line they share.
    width = TileSet(z, 5).z.shape[1]
    by = {(t.row, t.col): t for t in tiles}
    for (i, j), t in by.items():
        for di, dj in ((0, 1), (1, 0)):
            other = by.get((i + di, j + dj))
            if other is None:
                continue
            line = (t.nodes // width == (i + 1) * 32) if di else (t.nodes % width == (j + 1) * 32)
            line_o = (other.nodes // width == (i + 1) * 32) if di else (other.nodes % width == (j + 1) * 32)
            np.testing.assert_array_equal(t.nodes[line], other.nodes[line_o])
    # Welded by node, the tiles are one mesh whose only boundary is the raster's outline.
    welded = weld_tiles(tiles)
    assert welded.face_count == sum(t.mesh.face_count for t in tiles)
    report = check(welded)
    assert report.ok() and report.parts == 1 and report.boundary_loops == 1
    loop_len = Edges(welded.faces).boundary().size
    assert loop_len >= 2 * (99 + 149) // 8   # the outline, at whatever resolution, nothing inside


def test_small_holes_are_filled_and_large_ones_kept() -> None:
    z = np.ones((40, 40), np.float32)
    z[5:7, 5:7] = np.nan          # 4 cells
    z[20:30, 20:30] = np.nan      # 100 cells
    z[0:2, 30:32] = np.nan        # on the edge
    filled, count = fill_small_holes(z, 16)
    assert count == 1
    assert np.isfinite(filled[5:7, 5:7]).all() and np.allclose(filled[5:7, 5:7], 1.0)
    assert np.isnan(filled[20:30, 20:30]).all() and np.isnan(filled[0:2, 30:32]).all()
