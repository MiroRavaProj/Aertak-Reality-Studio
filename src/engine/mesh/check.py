# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The mesh checker (#61): what a finished mesh must never have. Used by the tests after every step, and as
the last assertion of a mesh run. The self-intersection test is for the tests only (it is the slow part)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from engine.mesh.mesh import Edges, Mesh, boundary_loops, face_components, fans_per_vertex, vertex_fans


@dataclass
class Report:
    vertices: int = 0
    faces: int = 0
    parts: int = 0
    boundary_edges: int = 0
    boundary_loops: int = 0
    # Defects: every one of these is something a mesh step must not leave.
    bad_index: int = 0             # an index out of range
    repeated_index: int = 0        # a face naming one vertex twice
    nonfinite: int = 0             # NaN or infinite positions
    unused_vertices: int = 0
    zero_area: int = 0             # faces whose corners are distinct but in a line or a point
    duplicate_faces: int = 0       # faces on the same three vertices as another
    nonmanifold_edges: int = 0     # edges with three faces or more
    nonmanifold_vertices: int = 0  # vertices whose faces form two fans or more
    misoriented_edges: int = 0     # edges both faces run the same way (winding flips across them)
    outside_box: int = 0           # vertices outside the box the mesh must lie in
    intersecting_pairs: int = 0    # faces crossing away from their shared corners (tests only)

    DEFECTS = ("bad_index", "repeated_index", "nonfinite", "unused_vertices", "zero_area", "duplicate_faces",
               "nonmanifold_edges", "nonmanifold_vertices", "misoriented_edges", "outside_box", "intersecting_pairs")

    def defects(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in self.DEFECTS if getattr(self, name)}

    def ok(self) -> bool:
        return not self.defects()

    def as_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        text = (f"{self.vertices:,} vertices, {self.faces:,} faces, {self.parts:,} parts, "
                f"{self.boundary_edges:,} boundary edges in {self.boundary_loops:,} loops")
        bad = self.defects()
        return text + ("; " + ", ".join(f"{k.replace('_', ' ')} {v:,}" for k, v in bad.items()) if bad else "")


def check(mesh: Mesh, box: tuple[np.ndarray, np.ndarray] | None = None, *, intersections: bool = False,
          allow_nonmanifold_vertices: bool = False, zero_area: float = 0.0) -> Report:
    """Count the defects of ``mesh``. ``box`` (lo, hi): where every vertex must lie. ``zero_area``: faces
    with no more area than this (in square units) count as zero-area."""
    v, f = mesh.vertices, mesh.faces
    n = len(v)
    r = Report(vertices=n, faces=len(f))
    r.nonfinite = int((~np.isfinite(v)).any(axis=1).sum())
    if box is not None:
        lo, hi = (np.asarray(b, np.float64) for b in box)
        r.outside_box = int(((v < lo) | (v > hi)).any(axis=1).sum())
    if not len(f):
        r.unused_vertices = n
        return r
    bad = (f < 0) | (f >= n)
    r.bad_index = int(bad.any(axis=1).sum())
    if r.bad_index:
        return r   # nothing else can be measured on faces that name no vertex
    repeated = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
    r.repeated_index = int(repeated.sum())
    used = np.zeros(n, bool)
    used[f.ravel()] = True
    r.unused_vertices = int((~used).sum())
    f = f[~repeated]
    if not len(f):
        return r
    sub = mesh.with_faces(f)
    areas = sub.face_areas()
    r.zero_area = int((areas <= zero_area).sum())
    r.duplicate_faces = len(f) - len(np.unique(np.sort(f, axis=1), axis=0))
    edges = Edges(f, n)
    r.nonmanifold_edges = int((edges.count > 2).sum())
    r.boundary_edges = int((edges.count == 1).sum())
    # Both faces of a manifold edge must run it in opposite directions.
    key = edges.head * n + edges.tail
    r.misoriented_edges = int(len(key) - len(np.unique(key)))
    fans = vertex_fans(f, n, edges)
    if not allow_nonmanifold_vertices:
        r.nonmanifold_vertices = int((fans_per_vertex(f, n, fans) > 1).sum())
    r.parts = face_components(f, edges)[0]
    r.boundary_loops = len(boundary_loops(f, n, edges))
    if intersections:
        r.intersecting_pairs = len(intersecting_pairs(sub))
    return r


def intersecting_pairs(mesh: Mesh, cell: float | None = None) -> np.ndarray:
    """Pairs of faces that cross anywhere but at the corners they share (k, 2), by a uniform grid over the
    face boxes. For the tests: O(n) expected, in numpy, but not fast."""
    v, f = mesh.vertices, mesh.faces
    m = len(f)
    if m < 2:
        return np.zeros((0, 2), np.int64)
    p = v[f]
    lo, hi = p.min(axis=1), p.max(axis=1)
    if cell is None:
        cell = float(np.median(np.linalg.norm(hi - lo, axis=1))) * 2.0 or 1.0
    origin = lo.min(axis=0)
    c0 = np.floor((lo - origin) / cell).astype(np.int64)
    c1 = np.floor((hi - origin) / cell).astype(np.int64)
    dims = c1.max(axis=0) + 1
    span = c1 - c0 + 1
    cells_per_face = span.prod(axis=1)
    face_id = np.repeat(np.arange(m), cells_per_face)
    # The cells of each face's box.
    offset = np.arange(len(face_id)) - np.repeat(np.cumsum(cells_per_face) - cells_per_face, cells_per_face)
    sx, sy = span[face_id, 0], span[face_id, 1]
    ix = c0[face_id, 0] + offset % sx
    iy = c0[face_id, 1] + (offset // sx) % sy
    iz = c0[face_id, 2] + offset // (sx * sy)
    cell_id = (iz * dims[1] + iy) * dims[0] + ix
    order = np.argsort(cell_id, kind="stable")
    cell_id, face_id = cell_id[order], face_id[order]
    starts = np.flatnonzero(np.r_[True, cell_id[1:] != cell_id[:-1]])
    ends = np.r_[starts[1:], len(cell_id)]
    pairs = []
    for s, e in zip(starts, ends):
        if e - s < 2:
            continue
        ids = face_id[s:e]
        a, b = np.triu_indices(len(ids), 1)
        pairs.append(np.c_[ids[a], ids[b]])
    if not pairs:
        return np.zeros((0, 2), np.int64)
    pairs = np.unique(np.sort(np.concatenate(pairs), axis=1), axis=0)
    a, b = pairs[:, 0], pairs[:, 1]
    overlap = ((lo[a] <= hi[b]) & (lo[b] <= hi[a])).all(axis=1)
    pairs = pairs[overlap]
    hits = [pair for pair in pairs if _triangles_cross(p[pair[0]], p[pair[1]], f[pair[0]], f[pair[1]])]
    return np.asarray(hits, np.int64).reshape(-1, 2)


def _triangles_cross(t1: np.ndarray, t2: np.ndarray, f1: np.ndarray, f2: np.ndarray) -> bool:
    """True when two triangles meet anywhere but at the vertices they share."""
    shared = set(f1.tolist()) & set(f2.tolist())
    if len(shared) >= 2:
        # On a shared edge: they cross only if coplanar and folded onto each other; a fold is not counted.
        return False
    if len(shared) == 1:
        # Move the shared corner apart a little: what still touches is a real crossing.
        s = next(iter(shared))
        k1, k2 = list(f1).index(s), list(f2).index(s)
        t1 = t1.copy()
        t2 = t2.copy()
        c1 = t1.mean(axis=0)
        c2 = t2.mean(axis=0)
        t1[k1] += 1e-6 * (c1 - t1[k1])
        t2[k2] += 1e-6 * (c2 - t2[k2])
        return _segments_hit(t1, t2) or _segments_hit(t2, t1)
    return _segments_hit(t1, t2) or _segments_hit(t2, t1)


def _segments_hit(tri: np.ndarray, other: np.ndarray) -> bool:
    """Whether an edge of ``other`` passes through ``tri`` (Möller-Trumbore, edges as segments)."""
    a, b, c = tri
    e1, e2 = b - a, c - a
    scale = max(np.abs(tri).max(), np.abs(other).max(), 1.0)
    eps = 1e-12 * scale * scale
    for i in range(3):
        o, d = other[i], other[(i + 1) % 3] - other[i]
        h = np.cross(d, e2)
        det = float(e1 @ h)
        if abs(det) <= eps:
            continue
        inv = 1.0 / det
        s = o - a
        u = float(s @ h) * inv
        if u < 0.0 or u > 1.0:
            continue
        q = np.cross(s, e1)
        w = float(d @ q) * inv
        if w < 0.0 or u + w > 1.0:
            continue
        t = float(e2 @ q) * inv
        if 0.0 <= t <= 1.0:
            return True
    return False
