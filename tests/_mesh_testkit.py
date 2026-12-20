# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Small meshes for the mesh tests: closed solids, grids and sheets, wound outward."""

from __future__ import annotations

import numpy as np

from engine.mesh import Mesh


def cube(size: float = 1.0) -> Mesh:
    """A closed cube of 12 faces, wound outward."""
    v = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], np.float64) * size
    f = np.array([[0, 2, 1], [1, 2, 3],      # z = 0, facing -z
                  [4, 5, 6], [5, 7, 6],      # z = 1
                  [0, 1, 4], [1, 5, 4],      # y = 0
                  [2, 6, 3], [3, 6, 7],      # y = 1
                  [0, 4, 2], [2, 4, 6],      # x = 0
                  [1, 3, 5], [3, 7, 5]])     # x = 1
    return Mesh(v, f)


def grid(n: int = 8, size: float = 1.0, height=None) -> Mesh:
    """An (n x n)-cell sheet in the xy plane, faces up (+z); ``height(x, y)`` lifts it."""
    xs = np.linspace(0.0, size, n + 1)
    gx, gy = np.meshgrid(xs, xs)
    gz = np.zeros_like(gx) if height is None else height(gx, gy)
    v = np.c_[gx.ravel(), gy.ravel(), gz.ravel()]
    i, j = np.meshgrid(np.arange(n), np.arange(n))
    a = (j * (n + 1) + i).ravel()
    b, c, d = a + 1, a + n + 1, a + n + 2
    f = np.r_[np.c_[a, b, d], np.c_[a, d, c]]
    return Mesh(v, f)


def sphere(subdivisions: int = 3, radius: float = 1.0) -> Mesh:
    """An icosphere, wound outward."""
    t = (1.0 + 5 ** 0.5) / 2.0
    v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
         [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
         [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11],
         [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(subdivisions):
        mid: dict = {}

        def middle(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in mid:
                p = v[a] + v[b]
                v.append(p / np.linalg.norm(p))
                mid[key] = len(v) - 1
            return mid[key]
        nf = []
        for a, b, c in f:
            ab, bc, ca = middle(a, b), middle(b, c), middle(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = nf
    return Mesh(np.array(v) * radius, np.array(f))
