# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The 2.5D survey mesh (#59): the surface model as triangles, by a right-triangulated irregular network (RTIN).

A tile of (2^k + 1)^2 heights is the root of a binary tree of right triangles, each split at the midpoint of its
hypotenuse (Evans, Kirkpatrick and Townsend, Algorithmica 2001; the hierarchy of ROAM). Every midpoint m gets
the vertical error of not splitting there, |z(m) - (z(a) + z(b)) / 2|, propagated up so a parent is split
whenever a descendant needs it; a mesh for a tolerance keeps every vertex whose error exceeds it, and comes out
conforming, with every face facing up. The errors are computed level by level over strided views of the
heights, and neighbouring tiles agree on their shared border vertices level by level, so tiles join without
cracks and each tile can then be extracted alone.

No data (NaN) makes every vertex that needs it split down to the cell, and the triangles touching it are
dropped: holes keep a clean outline and nothing is invented over water or glass."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine.mesh.mesh import Mesh

TILE_LEVELS = 10          # tiles of 2^10 cells: 1025 heights square


def _windows(z: np.ndarray, s: int) -> np.ndarray:
    """The squares of side 2s as (rows, cols, 2s + 1, 2s + 1) views (neighbours share their border)."""
    n = z.shape[0] - 1
    k = n // (2 * s)
    rs, cs = z.strides
    return np.lib.stride_tricks.as_strided(z, (k, k, 2 * s + 1, 2 * s + 1), (2 * s * rs, 2 * s * cs, rs, cs),
                                           writeable=False)


def _worst(z: np.ndarray, plane: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Largest |z - plane| over ``region`` of each square; infinite where a height is missing."""
    dev = np.abs(z - plane)
    dev = np.where(np.isfinite(dev), dev, np.inf)
    return np.where(region, dev, 0.0).max(axis=(-2, -1)).astype(np.float32)


def _triangle_errors(z: np.ndarray, s: int) -> tuple[np.ndarray, np.ndarray]:
    """The true vertical error of every triangle of level s over all the heights it covers: (axis (k, k, 4) for
    the four triangles with a side of a 2s-square as hypotenuse and its centre as apex, in the order v = 0,
    v = 2s, u = 0, u = 2s; diagonal (k, k), the larger of the two triangles splitting each square along its
    diagonal). u runs along columns, v along rows."""
    w = _windows(z, s).astype(np.float32)
    t = 2 * s
    u = np.arange(t + 1, dtype=np.float32)[None, None, None, :]
    v = np.arange(t + 1, dtype=np.float32)[None, None, :, None]

    def at(r: int, c: int) -> np.ndarray:
        return w[:, :, r, c][:, :, None, None]
    z00, z20, z02, z22, zc = at(0, 0), at(0, t), at(t, 0), at(t, t), at(s, s)
    axis = np.stack([
        _worst(w, z00 + (z20 - z00) * u / t + (zc - (z00 + z20) / 2) * v / s, (v <= u) & (v <= t - u)),
        _worst(w, z02 + (z22 - z02) * u / t + (zc - (z02 + z22) / 2) * (t - v) / s, (v >= u) & (v >= t - u)),
        _worst(w, z00 + (z02 - z00) * v / t + (zc - (z00 + z02) / 2) * u / s, (u <= v) & (u <= t - v)),
        _worst(w, z20 + (z22 - z20) * v / t + (zc - (z20 + z22) / 2) * (t - u) / s, (u >= v) & (u >= t - v)),
    ], axis=-1)
    # The diagonal of the square in row i, column j runs (0, 0)-(2s, 2s) when i + j is even (as the root does).
    main = np.maximum(_worst(w, z00 + (z20 - z00) * u / t + (z22 - z20) * v / t, v <= u),
                      _worst(w, z00 + (z02 - z00) * v / t + (z22 - z02) * u / t, v >= u))
    anti = np.maximum(_worst(w, z00 + (z20 - z00) * u / t + (z02 - z00) * v / t, u + v <= t),
                      _worst(w, z22 + (z22 - z02) * (u - t) / t + (z22 - z20) * (v - t) / t, u + v >= t))
    k = w.shape[0]
    even = ((np.arange(k)[:, None] + np.arange(k)[None, :]) % 2) == 0
    return axis, np.where(even, main, anti)


def _axis_level(err: np.ndarray, axis: np.ndarray, s: int) -> None:
    """Errors of the axis midpoints at level s: the larger of the two triangles on their edge, and their
    children, the square centres at level s/2 diagonally s/2 away. Merged into ``err`` by maximum, so two tiles
    writing a shared border agree."""
    n = err.shape[0] - 1
    k = axis.shape[0]
    # Horizontal edges at rows 2s i (i = 0..k): side v = 0 of square row i, side v = 2s of square row i - 1.
    eh = np.zeros((k + 1, k), np.float32)
    eh[:k] = axis[:, :, 0]
    eh[1:] = np.maximum(eh[1:], axis[:, :, 1])
    ev = np.zeros((k, k + 1), np.float32)
    ev[:, :k] = axis[:, :, 2]
    ev[:, 1:] = np.maximum(ev[:, 1:], axis[:, :, 3])
    for e, rows, cols in ((eh, np.arange(0, n + 1, 2 * s), np.arange(s, n, 2 * s)),
                          (ev, np.arange(s, n, 2 * s), np.arange(0, n + 1, 2 * s))):
        if s > 1:
            h = s // 2
            for dy in (-h, h):
                for dx in (-h, h):
                    r, c = rows + dy, cols + dx
                    ok_r, ok_c = (r >= 0) & (r <= n), (c >= 0) & (c <= n)
                    child = np.zeros(e.shape, np.float32)
                    child[np.ix_(ok_r, ok_c)] = err[np.ix_(r[ok_r], c[ok_c])]
                    e = np.maximum(e, child)
        target = np.ix_(rows, cols)
        err[target] = np.maximum(err[target], e)


def _centre_level(err: np.ndarray, diagonal: np.ndarray, s: int) -> None:
    """Errors of the square centres at level s (odd multiples of s in both): the larger of the square's two
    diagonal triangles, and their children, the four side midpoints at level s."""
    n = err.shape[0] - 1
    rows = cols = np.arange(s, n, 2 * s)
    e = diagonal
    for dr, dc in ((-s, 0), (s, 0), (0, -s), (0, s)):
        e = np.maximum(e, err[np.ix_(rows + dr, cols + dc)])
    err[s::2 * s, s::2 * s] = e


class TileSet:
    """Heights cut into tiles of (2^k + 1)^2 sharing their border rows and columns, the RTIN error of every
    vertex, and the border sharing that makes neighbouring tiles keep the same border vertices."""

    def __init__(self, z: np.ndarray, levels: int = TILE_LEVELS) -> None:
        z = np.asarray(z, np.float32)
        h, w = z.shape
        need = max(h, w) - 1
        self.levels = max(1, min(levels, int(np.ceil(np.log2(max(need, 2))))))
        self.n = 1 << self.levels
        self.rows = max(1, -(-(h - 1) // self.n))
        self.cols = max(1, -(-(w - 1) // self.n))
        self.shape = (h, w)
        padded = np.full((self.rows * self.n + 1, self.cols * self.n + 1), np.nan, np.float32)
        padded[:h, :w] = z
        self.z = padded
        self.errors = np.zeros_like(padded)
        self._compute()

    def tile(self, ti: int, tj: int) -> tuple[np.ndarray, np.ndarray]:
        """(heights, errors) of tile (row ti, column tj), views into the shared arrays: border rows and columns
        are the same memory in both neighbours, so they cannot disagree."""
        r, c = ti * self.n, tj * self.n
        return self.z[r:r + self.n + 1, c:c + self.n + 1], self.errors[r:r + self.n + 1, c:c + self.n + 1]

    def _compute(self) -> None:
        # Level by level over every tile. The tiles are views of one array, and a border vertex keeps the larger
        # of its two tiles' errors before any coarser level reads it, so one pass agrees everywhere.
        s = 1
        while s < self.n:
            levels = {}
            for ti in range(self.rows):
                for tj in range(self.cols):
                    z, err = self.tile(ti, tj)
                    levels[ti, tj] = _triangle_errors(z, s)
                    _axis_level(err, levels[ti, tj][0], s)
            for ti in range(self.rows):
                for tj in range(self.cols):
                    _centre_level(self.tile(ti, tj)[1], levels[ti, tj][1], s)
            s *= 2

    def extract(self, ti: int, tj: int, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
        """The triangles of one tile for ``tolerance``: (faces (m, 3) of (row, col) node indices into the
        padded grid, flattened), dropping triangles with a vertex without height."""
        z, err = self.tile(ti, tj)
        n = self.n
        r0, c0 = ti * self.n, tj * self.n
        # Triangles as (a, b, c): hypotenuse a-b, right angle at c; coordinates (col, row) in the tile.
        a = np.array([[0, 0], [n, n]])
        b = np.array([[n, n], [0, 0]])
        c = np.array([[n, 0], [0, n]])
        done = []
        while len(a):
            m2 = a + b
            can = (m2 % 2 == 0).all(axis=1)
            m = m2 // 2
            split = can.copy()
            split[can] = err[m[can, 1], m[can, 0]] > tolerance
            keep = ~split
            done.append(np.stack([a[keep], b[keep], c[keep]], axis=1))
            a, b, c, m = a[split], b[split], c[split], m[split]
            a, b, c = np.r_[c, b], np.r_[a, c], np.r_[m, m]
        tris = np.concatenate(done) if done else np.zeros((0, 3, 2), np.int64)
        heights = z[tris[..., 1], tris[..., 0]]
        tris = tris[np.isfinite(heights).all(axis=1)]
        node = (tris[..., 1] + r0) * self.z.shape[1] + (tris[..., 0] + c0)
        return node.astype(np.int64), tris


@dataclass
class SurfaceTile:
    """One tile of the 2.5D mesh: its mesh (positions site-local, faces up) and where it lies in the raster."""

    row: int
    col: int
    mesh: Mesh
    nodes: np.ndarray        # padded-grid node of each vertex: equal nodes on two tiles are the same point


def fill_small_holes(z: np.ndarray, max_cells: int) -> tuple[np.ndarray, int]:
    """Heights with the holes (NaN) of at most ``max_cells`` cells that do not touch the raster's edge filled by
    inverse-distance weighting from their rim. Larger holes stay holes. Returns (heights, holes filled)."""
    from scipy import ndimage
    z = np.asarray(z, np.float32).copy()
    empty = ~np.isfinite(z)
    if max_cells <= 0 or not empty.any():
        return z, 0
    labels, count = ndimage.label(empty)
    if not count:
        return z, 0
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    edge = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    filled = 0
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None or sizes[k] > max_cells or k in edge:
            continue
        r0, r1 = max(sl[0].start - 1, 0), min(sl[0].stop + 1, z.shape[0])
        c0, c1 = max(sl[1].start - 1, 0), min(sl[1].stop + 1, z.shape[1])
        win = labels[r0:r1, c0:c1] == k
        rim = ndimage.binary_dilation(win) & ~win & np.isfinite(z[r0:r1, c0:c1])
        if not rim.any():
            continue
        hr, hc = np.nonzero(win)
        rr, rc = np.nonzero(rim)
        d2 = (hr[:, None] - rr[None]) ** 2 + (hc[:, None] - rc[None]) ** 2
        w = 1.0 / d2
        z[r0 + hr, c0 + hc] = (w @ z[r0:r1, c0:c1][rr, rc]) / w.sum(axis=1)
        filled += 1
    return z, filled


def surface_tiles(heights: np.ndarray, x0: float, y1: float, cell: float, tolerance: float, *,
                  levels: int = TILE_LEVELS) -> list[SurfaceTile]:
    """The 2.5D mesh of a height raster (rows north to south, NaN for no data) whose cell (0, 0) has its north-west
    corner at (x0, y1): one vertex per kept cell centre, cut into tiles that share their border vertices. Faces
    face up (counter-clockwise seen from above)."""
    tiles = TileSet(heights, levels)
    out = []
    width = tiles.z.shape[1]
    for ti in range(tiles.rows):
        for tj in range(tiles.cols):
            node, _ = tiles.extract(ti, tj, tolerance)
            if not len(node):
                continue
            used, faces = np.unique(node.ravel(), return_inverse=True)
            row, col = used // width, used % width
            v = np.c_[x0 + (col + 0.5) * cell, y1 - (row + 0.5) * cell, tiles.z[row, col]]
            faces = faces.reshape(-1, 3)
            # Up: counter-clockwise in x (east), y (north).
            p = v[faces]
            e1, e2 = p[:, 1, :2] - p[:, 0, :2], p[:, 2, :2] - p[:, 0, :2]
            area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
            faces = np.where((area < 0)[:, None], faces[:, [0, 2, 1]], faces)
            out.append(SurfaceTile(ti, tj, Mesh(v, faces), used))
    return out


def weld_tiles(tiles: list[SurfaceTile]) -> Mesh:
    """The tiles as one mesh, their shared border vertices made one."""
    from engine.mesh.mesh import concatenate
    if not tiles:
        return Mesh(np.zeros((0, 3)), np.zeros((0, 3), np.int64))
    joined = concatenate([t.mesh for t in tiles])
    nodes = np.concatenate([t.nodes for t in tiles])
    _, first, inverse = np.unique(nodes, return_index=True, return_inverse=True)
    out = joined.take_vertices(first, faces=first[inverse][joined.faces])
    return out


def grid_error(heights: np.ndarray, tile: SurfaceTile, x0: float, y1: float, cell: float) -> float:
    """The largest vertical distance between the mesh of ``tile`` and the heights at the cell centres it covers
    (where both have data): what the tolerance bounds."""
    mesh = tile.mesh
    p = mesh.vertices[mesh.faces]
    # Cell centres inside each triangle, by barycentric coordinates in the plan.
    col = (p[..., 0] - x0) / cell - 0.5
    row = (y1 - p[..., 1]) / cell - 0.5
    worst = 0.0
    h, w = heights.shape
    for k in range(len(p)):
        r0, r1 = int(np.floor(row[k].min())), int(np.ceil(row[k].max()))
        c0, c1 = int(np.floor(col[k].min())), int(np.ceil(col[k].max()))
        rr, cc = np.mgrid[max(r0, 0):min(r1, h - 1) + 1, max(c0, 0):min(c1, w - 1) + 1]
        rr, cc = rr.ravel(), cc.ravel()
        a, b, c = np.c_[col[k], row[k]]
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if den == 0:
            continue
        l1 = ((b[1] - c[1]) * (cc - c[0]) + (c[0] - b[0]) * (rr - c[1])) / den
        l2 = ((c[1] - a[1]) * (cc - c[0]) + (a[0] - c[0]) * (rr - c[1])) / den
        l3 = 1 - l1 - l2
        inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        zt = l1 * p[k, 0, 2] + l2 * p[k, 1, 2] + l3 * p[k, 2, 2]
        zg = heights[rr, cc]
        ok = inside & np.isfinite(zg)
        if ok.any():
            worst = max(worst, float(np.abs(zt[ok] - zg[ok]).max()))
    return worst
