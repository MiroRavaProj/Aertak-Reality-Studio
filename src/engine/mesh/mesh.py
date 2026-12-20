# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The triangle mesh every mesh part shares, and the edge and component bookkeeping they all need.

Positions are float64 in memory (the finishing steps measure millimetres on sites kilometres wide) and
float32 in the files, relative to the site origin as the splat model is (#58, decision 4)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


PER_VERTEX = ("colors", "uv", "normals", "locked", "keys", "footprint")


@dataclass
class Mesh:
    """Vertices (n, 3), faces (m, 3) of vertex ids wound counter-clockwise seen from outside (the free
    side). Optional per-vertex ``colors`` (n, 3) uint8, ``uv`` (n, 2) with v up, ``normals`` (n, 3), and
    ``locked`` (n,) bool: vertices no step may move or remove (brick and region borders), ``keys``
    (n,) int64, the grid edge of each vertex fused from depth (#60), and ``footprint`` (n,): the size of one pixel
    of the sharpest view that saw the vertex (#61), which sets how far decimation may move it."""

    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray | None = None
    uv: np.ndarray | None = None
    normals: np.ndarray | None = None
    locked: np.ndarray | None = None
    keys: np.ndarray | None = None      # (n,) int64: the cut edge each TSDF vertex lies on, to join bricks
    footprint: np.ndarray | None = None  # (n,) float: one pixel of the sharpest view that saw the vertex
    texture: np.ndarray | None = None   # (h, w, 3) uint8, row 0 at the top
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, np.float64).reshape(-1, 3)
        self.faces = np.asarray(self.faces, np.int64).reshape(-1, 3)

    @property
    def vertex_count(self) -> int:
        return len(self.vertices)

    @property
    def face_count(self) -> int:
        return len(self.faces)

    def per_vertex(self) -> list[str]:
        return [name for name in PER_VERTEX if getattr(self, name) is not None]

    def take_vertices(self, keep: np.ndarray, faces: np.ndarray | None = None) -> Mesh:
        """A mesh of the vertices ``keep`` (bool mask or ids, in that order) with ``faces`` (old ids,
        default this mesh's) renumbered; faces naming a vertex not kept are dropped."""
        keep = np.flatnonzero(keep) if np.asarray(keep).dtype == bool else np.asarray(keep, np.int64)
        faces = self.faces if faces is None else np.asarray(faces, np.int64).reshape(-1, 3)
        remap = np.full(len(self.vertices), -1, np.int64)
        remap[keep] = np.arange(len(keep))
        new = remap[faces] if len(faces) else faces
        new = new[(new >= 0).all(axis=1)] if len(new) else new.reshape(0, 3)
        out = Mesh(self.vertices[keep], new, texture=self.texture, extra=dict(self.extra))
        for name in self.per_vertex():
            setattr(out, name, getattr(self, name)[keep])
        return out

    def compact(self) -> Mesh:
        """This mesh without the vertices no face uses, in their order."""
        used = np.zeros(len(self.vertices), bool)
        used[self.faces.ravel()] = True
        return self if used.all() else self.take_vertices(used)

    def with_faces(self, faces: np.ndarray) -> Mesh:
        out = Mesh(self.vertices, faces, texture=self.texture, extra=dict(self.extra))
        for name in self.per_vertex():
            setattr(out, name, getattr(self, name))
        return out

    def face_normals(self, unit: bool = True) -> np.ndarray:
        p = self.vertices[self.faces]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        if unit:
            length = np.linalg.norm(n, axis=1, keepdims=True)
            n = np.divide(n, length, out=np.zeros_like(n), where=length > 0)
        return n

    def face_areas(self) -> np.ndarray:
        return 0.5 * np.linalg.norm(self.face_normals(unit=False), axis=1)

    def box(self) -> tuple[np.ndarray, np.ndarray]:
        if not len(self.vertices):
            return np.zeros(3), np.zeros(3)
        return self.vertices.min(axis=0), self.vertices.max(axis=0)


def concatenate(meshes: list[Mesh]) -> Mesh:
    """One mesh of several, vertices not welded. Per-vertex arrays survive only where every part has them."""
    meshes = [m for m in meshes if m is not None]
    if not meshes:
        return Mesh(np.zeros((0, 3)), np.zeros((0, 3), np.int64))
    offsets = np.cumsum([0] + [m.vertex_count for m in meshes])
    out = Mesh(np.concatenate([m.vertices for m in meshes]),
               np.concatenate([m.faces + o for m, o in zip(meshes, offsets)]))
    for name in PER_VERTEX:
        if all(getattr(m, name) is not None for m in meshes):
            setattr(out, name, np.concatenate([getattr(m, name) for m in meshes]))
    return out


class Edges:
    """The undirected edges of ``faces``: ``pairs`` (e, 2) with pairs[:, 0] < pairs[:, 1], each face's
    three edges ``of_face`` (m, 3) (edge k runs from corner k to corner k+1), and how many faces use each
    edge (``count``)."""

    def __init__(self, faces: np.ndarray, vertex_count: int | None = None) -> None:
        faces = np.asarray(faces, np.int64).reshape(-1, 3)
        n = int(vertex_count if vertex_count is not None else (faces.max() + 1 if len(faces) else 0))
        a = faces.ravel()
        b = faces[:, [1, 2, 0]].ravel()
        self.head, self.tail = a, b                      # directed half-edges, face-major
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        key = lo * max(n, 1) + hi
        uniq, inverse, count = np.unique(key, return_inverse=True, return_counts=True)
        self.pairs = np.c_[uniq // max(n, 1), uniq % max(n, 1)] if len(uniq) else np.zeros((0, 2), np.int64)
        self.of_face = inverse.reshape(-1, 3)
        self.count = count
        self.vertex_count = n

    def boundary(self) -> np.ndarray:
        """Ids of the edges with one face."""
        return np.flatnonzero(self.count == 1)

    def boundary_vertices(self) -> np.ndarray:
        """Bool per vertex: on an edge with one face."""
        out = np.zeros(self.vertex_count, bool)
        out[self.pairs[self.boundary()].ravel()] = True
        return out

    def face_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """(f, g): every two faces that share an edge (each pair once per shared edge)."""
        order = np.argsort(self.of_face.ravel(), kind="stable")
        edge_sorted = self.of_face.ravel()[order]
        face_sorted = order // 3
        same = edge_sorted[1:] == edge_sorted[:-1]
        return face_sorted[:-1][same], face_sorted[1:][same]


def face_components(faces: np.ndarray, edges: Edges | None = None) -> tuple[int, np.ndarray]:
    """Parts of the mesh: faces joined when they share an edge. (count, label per face)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    m = len(faces)
    if m == 0:
        return 0, np.zeros(0, np.int64)
    edges = edges or Edges(faces)
    f, g = edges.face_pairs()
    graph = coo_matrix((np.ones(len(f), bool), (f, g)), shape=(m, m))
    count, labels = connected_components(graph, directed=False)
    return int(count), labels.astype(np.int64)


def vertex_fans(faces: np.ndarray, vertex_count: int, edges: Edges | None = None) -> np.ndarray:
    """A fan label per face corner (m, 3): corners of one vertex share a label when their faces are joined
    around the vertex through edges that touch it. A vertex with two or more labels is non-manifold."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    faces = np.asarray(faces, np.int64).reshape(-1, 3)
    m = len(faces)
    if m == 0:
        return np.zeros((0, 3), np.int64)
    edges = edges or Edges(faces, vertex_count)
    # Half-edge k of face f joins corners k and k+1; faces sharing the edge join those corners pairwise.
    corner_head = np.arange(m * 3)                                  # corner of the half-edge's head
    corner_tail = (np.arange(m)[:, None] * 3 + np.array([1, 2, 0])).ravel()
    edge = edges.of_face.ravel()
    order = np.argsort(edge, kind="stable")
    e_sorted = edge[order]
    first = np.r_[True, e_sorted[1:] != e_sorted[:-1]]
    group_start = order[np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))]
    h1, h2 = group_start[~first], order[~first]   # every later half-edge of an edge with its first one
    same_dir = edges.head[h2] == edges.head[h1]
    # Join the corner of each end of the edge in the two faces.
    a = np.r_[corner_head[h1], corner_tail[h1]]
    b = np.r_[np.where(same_dir, corner_head[h2], corner_tail[h2]),
              np.where(same_dir, corner_tail[h2], corner_head[h2])]
    graph = coo_matrix((np.ones(len(a), bool), (a, b)), shape=(3 * m, 3 * m))
    _, labels = connected_components(graph, directed=False)
    return labels.reshape(m, 3).astype(np.int64)


def fans_per_vertex(faces: np.ndarray, vertex_count: int, fans: np.ndarray | None = None) -> np.ndarray:
    """How many fans of faces meet at each vertex (0 for an unused vertex)."""
    fans = vertex_fans(faces, vertex_count) if fans is None else fans
    if not len(fans):
        return np.zeros(vertex_count, np.int64)
    v = np.asarray(faces, np.int64).ravel()
    pairs = np.unique(np.c_[v, fans.ravel()], axis=0)
    return np.bincount(pairs[:, 0], minlength=vertex_count)


def boundary_loops(faces: np.ndarray, vertex_count: int, edges: Edges | None = None) -> list[np.ndarray]:
    """Closed chains of boundary half-edges, each vertex ids in the direction the faces run them. Where a
    vertex has more than two boundary edges the chains are cut there; what does not close is left out."""
    edges = edges or Edges(faces, vertex_count)
    on_boundary = edges.count[edges.of_face.ravel()] == 1
    head, tail = edges.head[on_boundary], edges.tail[on_boundary]
    if not len(head):
        return []
    out_degree = np.bincount(head, minlength=vertex_count)
    in_degree = np.bincount(tail, minlength=vertex_count)
    simple = (out_degree[head] == 1) & (in_degree[head] == 1) & (out_degree[tail] == 1) & (in_degree[tail] == 1)
    head, tail = head[simple], tail[simple]
    nxt = np.full(vertex_count, -1, np.int64)
    nxt[head] = tail
    seen = np.zeros(vertex_count, bool)
    loops = []
    for start in head:
        if seen[start]:
            continue
        loop = [start]
        seen[start] = True
        v = nxt[start]
        closed = False
        while v >= 0 and not seen[v]:
            loop.append(v)
            seen[v] = True
            v = nxt[v]
        closed = v == start
        if closed and len(loop) >= 3:
            loops.append(np.asarray(loop, np.int64))
    return loops
