# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Mesh finishing (#61): what turns raw marching-tetrahedra triangles into a mesh people can use. In order:
small parts removed, non-manifold vertices split, small holes filled, decimation by quadric error with locked
border vertices (within a tolerance per vertex from the views that saw it), slivers flipped or collapsed, smooth
normals. Every step keeps the vertices marked ``locked`` (brick and region borders) where
they are, so bricks finished apart still join by key. All numpy and scipy, for worker processes."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from engine.mesh.mesh import Edges, Mesh, boundary_loops, face_components, fans_per_vertex, vertex_fans


@dataclass
class FinishSettings:
    min_faces: int = 200            # parts with fewer faces go...
    min_area_share: float = 0.001   # ...and so do parts under this share of the largest part's area
    hole_edges: int = 32            # holes with at most this many edges...
    hole_share: float = 0.05        # ...and a box under this share of their part's diagonal are filled
    tolerance: float = 0.0          # decimation: how far (units) a face's plane may move; 0 skips it
    footprint: float = 0.0          # the footprint at which ``tolerance`` holds: a vertex seen with a pixel k times
                                    # that size may move k times as far (k within FOOTPRINT_RANGE); 0: one tolerance
    max_flip_deg: float = 60.0      # a collapse may not turn any face more than this
    max_triangles: int = 0          # when > 0, the tolerance grows until the mesh has no more faces
    normals: bool = True
    slivers_deg: float = 2.0        # faces with a smaller angle are flipped or collapsed away; 0 leaves them

    def tolerances(self, mesh: Mesh) -> float | np.ndarray:
        """The decimation tolerance of each vertex: ``tolerance`` scaled by how coarsely the views saw it."""
        if self.footprint <= 0 or mesh.footprint is None:
            return self.tolerance
        k = np.clip(np.asarray(mesh.footprint, np.float64) / self.footprint, *FOOTPRINT_RANGE)
        return self.tolerance * np.where(np.isfinite(k), k, FOOTPRINT_RANGE[1])


FOOTPRINT_RANGE = (0.5, 4.0)


@dataclass
class FinishLog:
    steps: list = field(default_factory=list)

    def add(self, name: str, mesh: Mesh, **extra) -> None:
        self.steps.append(dict(step=name, faces=mesh.face_count, vertices=mesh.vertex_count, **extra))


def finish(mesh: Mesh, settings: FinishSettings | None = None, log: FinishLog | None = None) -> Mesh:
    """The whole chain on one mesh (one brick)."""
    s = settings or FinishSettings()
    log = log if log is not None else FinishLog()
    log.add("raw", mesh)
    mesh, dropped = remove_small_parts(mesh, s.min_faces, s.min_area_share)
    log.add("small parts", mesh, parts_removed=dropped)
    mesh, split = split_nonmanifold_vertices(mesh)
    log.add("non-manifold", mesh, vertices_split=split)
    mesh, filled = fill_holes(mesh, s.hole_edges, s.hole_share)
    log.add("holes", mesh, holes_filled=filled)
    if s.tolerance > 0 or s.max_triangles > 0:
        mesh = decimate(mesh, s.tolerances(mesh), max_flip_deg=s.max_flip_deg, max_triangles=s.max_triangles)
        log.add("decimation", mesh)
    if s.slivers_deg > 0:
        mesh, flipped, collapsed = remove_slivers(mesh, s.slivers_deg, s.tolerances(mesh), s.max_flip_deg)
        log.add("slivers", mesh, flipped=flipped, collapsed=collapsed)
    if s.normals:
        mesh.normals = vertex_normals(mesh)
    return mesh


# ---- parts ----

def remove_small_parts(mesh: Mesh, min_faces: int, min_area_share: float) -> tuple[Mesh, int]:
    """Without the parts (faces joined by edges) of fewer than ``min_faces`` faces or less than
    ``min_area_share`` of the largest part's area. Parts holding a locked vertex stay: they reach a border."""
    if not mesh.face_count:
        return mesh, 0
    count, label = face_components(mesh.faces)
    faces_per = np.bincount(label, minlength=count)
    area_per = np.bincount(label, weights=mesh.face_areas(), minlength=count)
    drop = (faces_per < min_faces) | (area_per < min_area_share * area_per.max())
    if mesh.locked is not None:
        touches = np.zeros(count, bool)
        touches[label[mesh.locked[mesh.faces].any(axis=1)]] = True
        drop &= ~touches
    if not drop.any():
        return mesh, 0
    return mesh.with_faces(mesh.faces[~drop[label]]).compact(), int(drop.sum())


def split_nonmanifold_vertices(mesh: Mesh) -> tuple[Mesh, int]:
    """Every vertex whose faces form two or more fans gets one copy per fan, at the same place."""
    if not mesh.face_count:
        return mesh, 0
    n = mesh.vertex_count
    fans = vertex_fans(mesh.faces, n)
    v = mesh.faces.ravel()
    pairs, inverse = np.unique(np.c_[v, fans.ravel()], axis=0, return_inverse=True)
    inverse = inverse.ravel()
    per_vertex = np.bincount(pairs[:, 0], minlength=n)
    if per_vertex.max(initial=0) <= 1:
        return mesh, 0
    # The first fan of a vertex keeps its id; each further fan gets a new vertex at the end.
    first = np.r_[True, pairs[1:, 0] != pairs[:-1, 0]]
    new_id = np.where(first, pairs[:, 0], 0)
    extra = np.flatnonzero(~first)
    new_id[extra] = n + np.arange(len(extra))
    source = np.r_[np.arange(n), pairs[extra, 0]]
    out = mesh.take_vertices(source, faces=np.zeros((0, 3), np.int64))
    out.faces = new_id[inverse].reshape(-1, 3)
    return out, int((per_vertex > 1).sum())


# ---- holes ----

def fill_holes(mesh: Mesh, max_edges: int, max_share: float) -> tuple[Mesh, int]:
    """Close the boundary loops of at most ``max_edges`` edges whose box is under ``max_share`` of their part's
    diagonal, by a minimum-weight triangulation (Liepa, SGP 2003: the largest dihedral angle first, then the
    area), wound like the faces around it. A loop with a locked vertex is the edge of the model, never a hole;
    a patch that would fold over its rim is not made."""
    if not mesh.face_count or max_edges < 3:
        return mesh, 0
    n = mesh.vertex_count
    edges = Edges(mesh.faces, n)
    loops = [loop for loop in boundary_loops(mesh.faces, n, edges) if len(loop) <= max_edges]
    if not loops:
        return mesh, 0
    count, label = face_components(mesh.faces, edges)
    corner_part = np.full(n, -1, np.int64)
    corner_part[mesh.faces.ravel()] = np.repeat(label, 3)
    lo = np.full((count, 3), np.inf)
    hi = np.full((count, 3), -np.inf)
    used = corner_part >= 0
    np.minimum.at(lo, corner_part[used], mesh.vertices[used])
    np.maximum.at(hi, corner_part[used], mesh.vertices[used])
    diagonal = np.linalg.norm(hi - lo, axis=1)
    # The face that runs each boundary half-edge, for the angle a patch makes with its rim.
    on_boundary = edges.count[edges.of_face.ravel()] == 1
    half_face = {(int(a), int(b)): int(f) for a, b, f in zip(edges.head[on_boundary], edges.tail[on_boundary],
                                                            np.flatnonzero(on_boundary) // 3)}
    normals = mesh.face_normals()
    # The edges already between two vertices of a loop: a patch may not add them again (a third face).
    on_loop = np.zeros(n, bool)
    on_loop[np.concatenate(loops)] = True
    both = on_loop[edges.head] & on_loop[edges.tail]
    existing = set(zip(np.minimum(edges.head[both], edges.tail[both]).tolist(),
                       np.maximum(edges.head[both], edges.tail[both]).tolist()))
    new_faces = []
    filled = 0
    for loop in loops:
        if mesh.locked is not None and mesh.locked[loop].any():
            continue
        p = mesh.vertices[loop]
        size = np.linalg.norm(p.max(axis=0) - p.min(axis=0))
        if size > max_share * diagonal[corner_part[loop[0]]]:
            continue
        rim = [normals[half_face[(int(loop[i]), int(loop[(i + 1) % len(loop)]))]] for i in range(len(loop))]
        k = len(loop)
        index = {int(v): i for i, v in enumerate(loop)}
        taken = {tuple(sorted((index[a], index[b]))) for a, b in existing if a in index and b in index}
        taken = {(i, j) for i, j in taken if j - i not in (1, k - 1)}      # not the loop's own edges
        patch = _min_weight_patch(p, np.asarray(rim), taken=taken)
        if patch is None:
            continue
        new_faces.append(loop[patch])
        filled += 1
    if not new_faces:
        return mesh, 0
    return mesh.with_faces(np.concatenate([mesh.faces] + new_faces)), filled


def _min_weight_patch(p: np.ndarray, rim: np.ndarray, max_angle: float = math.radians(100.0),
                      taken: set | None = None) -> np.ndarray | None:
    """Triangles (as loop indices) closing the loop ``p`` (k, 3), whose edge i -> i+1 belongs to a face with
    normal ``rim[i]``. Each triangle (i, k, m) runs the rim edges backwards. None if every patch folds.
    ``taken``: pairs (i, j), i < j, already joined by an edge of the mesh, which no patch may use.

    Plain Python floats: the loops are short (at most a few dozen points) and many, where numpy's cost per call
    would be most of the time."""
    k = len(p)
    pts = [tuple(map(float, q)) for q in p]
    rims = [_unit(tuple(map(float, r))) for r in rim]
    if k == 3:
        n = _unit(_cross(_sub(pts[2], pts[0]), _sub(pts[1], pts[0])))
        return np.array([[0, 2, 1]]) if max(_between(n, r) for r in rims) <= max_angle else None
    inf = (math.inf, math.inf)
    weight: dict = {}
    best: dict = {}
    normal: dict = {}
    for i in range(k - 1):
        weight[i, i + 1] = (0.0, 0.0)
        normal[i, i + 1] = rims[i]
    for gap in range(2, k):
        for i in range(0, k - gap):
            j = i + gap
            choice, value, value_n = -1, inf, (0.0, 0.0, 0.0)
            if taken and (i, j) in taken:
                weight[i, j], best[i, j], normal[i, j] = value, choice, value_n
                continue
            pi, pj = pts[i], pts[j]
            eij = _sub(pj, pi)
            for m in range(i + 1, j):
                c = _cross(eij, _sub(pts[m], pi))
                length = math.sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2])
                if length == 0.0:
                    continue
                n = (c[0] / length, c[1] / length, c[2] / length)
                # The triangle (i, j, m) meets the patches (or rim faces) across (i, m) and (m, j).
                angle = max(_between(n, normal[i, m]), _between(n, normal[m, j]))
                wa, wb = weight[i, m], weight[m, j]
                cand = (max(angle, wa[0], wb[0]), 0.5 * length + wa[1] + wb[1])
                if cand < value:
                    choice, value, value_n = m, cand, n
            weight[i, j], best[i, j], normal[i, j] = value, choice, value_n
    # The last edge (k-1 -> 0) closes against its own rim face.
    if best.get((0, k - 1), -1) < 0:
        return None
    closing = _between(normal[0, k - 1], rims[k - 1])
    if max(weight[0, k - 1][0], closing) > max_angle:
        return None
    out = []
    stack = [(0, k - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        m = best[i, j]
        out.append([i, j, m])
        stack += [(i, m), (m, j)]
    return np.asarray(out, np.int64)


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(a):
    length = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    return (0.0, 0.0, 0.0) if length == 0.0 else (a[0] / length, a[1] / length, a[2] / length)


def _between(a, b) -> float:
    """The angle between two unit (or zero) vectors; 0 when either is zero."""
    if a == (0.0, 0.0, 0.0) or b == (0.0, 0.0, 0.0):
        return 0.0
    return math.acos(max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])))


# ---- decimation ----

def _plane_quadrics(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    """Per vertex, the sum of the quadrics of the planes of its faces and of the planes standing on its
    boundary edges (so outlines do not creep), each of weight 1: cost(x) is a sum of squared distances. And how
    many planes each sum holds."""
    n = mesh.vertex_count
    v, f = mesh.vertices, mesh.faces
    normal = mesh.face_normals()
    ok = np.linalg.norm(normal, axis=1) > 0
    planes = [np.c_[normal[ok], -np.einsum("ij,ij->i", normal[ok], v[f[ok, 0]])]]
    owners = [f[ok].T]                   # a face plane belongs to its three corners...
    edges = Edges(f, n)
    on_boundary = edges.count[edges.of_face.ravel()] == 1
    if on_boundary.any():
        a, b = edges.head[on_boundary], edges.tail[on_boundary]
        face = np.flatnonzero(on_boundary) // 3
        side = np.cross(v[b] - v[a], normal[face])
        length = np.linalg.norm(side, axis=1)
        good = length > 0
        side = side[good] / length[good, None]
        planes.append(np.c_[side, -np.einsum("ij,ij->i", side, v[a[good]])])
        owners.append(np.stack([a[good], b[good]]))      # ...a boundary edge's plane to its two ends
    plane = np.concatenate(planes)
    first = np.cumsum([0] + [o.shape[1] for o in owners])
    vertex = np.concatenate([o.ravel() for o in owners])
    which = np.concatenate([np.tile(np.arange(first[k], first[k + 1]), len(o)) for k, o in enumerate(owners)])
    out = np.zeros((n, 4, 4))
    np.add.at(out, vertex, plane[which, :, None] * plane[which, None, :])
    return out, np.bincount(vertex, minlength=n).astype(np.float64)


def _cost(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    h = np.c_[x, np.ones(len(x))]
    return np.maximum(np.einsum("ni,nij,nj->n", h, q, h), 0.0)


def decimate(mesh: Mesh, tolerance: float | np.ndarray, *, max_flip_deg: float = 60.0, max_triangles: int = 0,
             max_rounds: int = 400) -> Mesh:
    """Collapse edges while the original face planes stay within ``tolerance`` (a number or one per vertex;
    root mean square over the planes a vertex carries) of the vertex that replaces them (Garland and Heckbert
    quadrics, plus planes on boundary edges). Locked
    vertices stay where they are; collapses that would fold a face more than ``max_flip_deg``, pinch the mesh or
    break its manifold are refused. Independent collapses run together in rounds, each one the cheapest within
    two rings of its edge, so the result does not depend on how the work is split. With ``max_triangles`` the
    tolerance grows until the mesh has no more faces than that."""
    if not mesh.face_count:
        return mesh
    tol = np.broadcast_to(np.asarray(tolerance, np.float64), (mesh.vertex_count,)).copy()
    out = _decimate(mesh, tol, max_flip_deg, max_rounds)
    # Over the cap, one tolerance for every vertex, doubling: the largest asked, times 2, 4, ... (``out`` has
    # fewer vertices than ``mesh``, so a per-vertex array would no longer match it).
    base, scale = max(float(tol.max()), 1e-9), 1.0
    while max_triangles and out.face_count > max_triangles and scale < 1e6:
        scale *= 2.0
        out = _decimate(out, np.full(out.vertex_count, base * scale), max_flip_deg, max_rounds)
    return out


def _decimate(mesh: Mesh, tol: np.ndarray, max_flip_deg: float, max_rounds: int) -> Mesh:
    v = mesh.vertices.copy()
    f = mesh.faces.copy()
    n = len(v)
    locked = np.zeros(n, bool) if mesh.locked is None else mesh.locked.copy()
    q, planes = _plane_quadrics(mesh)
    cos_flip = math.cos(math.radians(max_flip_deg))
    refused = np.zeros(0, np.int64)       # edges refused since their ends last changed
    for _ in range(max_rounds):
        if not len(f):
            break
        edges = Edges(f, n)
        a, b = edges.pairs[:, 0], edges.pairs[:, 1]
        boundary_v = edges.boundary_vertices()
        ok = (edges.count <= 2) & ~(locked[a] & locked[b])
        ok &= ~((edges.count == 2) & boundary_v[a] & boundary_v[b])   # an interior edge across: a pinch
        key = a * n + b
        ok &= ~np.isin(key, refused)
        idx = np.flatnonzero(ok)
        if not len(idx):
            break
        a, b, key = a[idx], b[idx], key[idx]
        qq = q[a] + q[b]
        # Where to put the vertex that replaces the edge: its middle (first, so ties take it), or an end.
        options = np.stack([0.5 * (v[a] + v[b]), v[a], v[b]])
        costs = np.stack([_cost(qq, x) for x in options])
        costs[0, locked[a] | locked[b]] = np.inf      # a locked end may not move: keep it
        costs[2, locked[a]] = np.inf
        costs[1, locked[b]] = np.inf
        choice = np.argmin(costs, axis=0)
        cost = costs[choice, np.arange(len(idx))]
        place = options[choice, np.arange(len(idx))]
        # The root mean square distance to the planes the two ends carry.
        cand = cost <= np.minimum(tol[a], tol[b]) ** 2 * (planes[a] + planes[b])
        if not cand.any():
            break
        a, b, key, cost, place, qq = a[cand], b[cand], key[cand], cost[cand], place[cand], qq[cand]
        pp = planes[a] + planes[b]
        survivor = np.where((choice[cand] == 2) | locked[b], b, a)
        win = _independent(f, n, a, b, cost)
        refused_now = []
        while len(win):
            new_f, new_v, bad = _apply(v, f, survivor[win], np.where(survivor[win] == a[win], b[win], a[win]),
                                       place[win], locked, cos_flip)
            if not bad.any():
                break
            refused_now.append(key[win[bad]])
            win = win[~bad]
        if len(win):
            keep_v = survivor[win]
            gone = np.where(keep_v == a[win], b[win], a[win])
            q[keep_v] = qq[win]
            planes[keep_v] = pp[win]
            tol[keep_v] = np.minimum(tol[a[win]], tol[b[win]])
            v, f = new_v, new_f
            # What changed around a survivor may now collapse: forget its refusals.
            changed = np.zeros(n, bool)
            changed[keep_v] = changed[gone] = True
            refused = refused[~(changed[refused // n] | changed[refused % n])]
        if refused_now:
            refused = np.union1d(refused, np.concatenate(refused_now))
        if not len(win) and not refused_now:
            break
    out = mesh.with_faces(f)
    out.vertices = v
    out = out.compact()
    if out.locked is not None:
        out.locked = out.locked.copy()
    return out


def _hash(x: np.ndarray) -> np.ndarray:
    """A fixed scramble of int64 keys (splitmix64), for tie-breaks that leave no long runs."""
    x = x.astype(np.uint64)
    with np.errstate(over="ignore"):
        x = (x + np.uint64(0x9E3779B97F4A7C15))
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _independent(f: np.ndarray, n: int, a: np.ndarray, b: np.ndarray, cost: np.ndarray,
                 passes: int = 6) -> np.ndarray:
    """Candidate edges (a_i, b_i) that may collapse together: no two share a face around their ends. Each pass
    keeps the candidates that are the cheapest within two rings (cost, then a fixed hash: deterministic), then
    rules out what touches their faces, so later passes fill the gaps."""
    order = np.lexsort((_hash(np.minimum(a, b) * n + np.maximum(a, b)), cost))
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    open_ = np.ones(len(a), bool)
    claimed = np.zeros(n, bool)
    chosen = []
    big = len(order)
    for _ in range(passes):
        live = np.flatnonzero(open_)
        if not len(live):
            break
        vmin = np.full(n, big, np.int64)
        np.minimum.at(vmin, a[live], rank[live])
        np.minimum.at(vmin, b[live], rank[live])
        fmin = vmin[f].min(axis=1)
        v2 = np.full(n, big, np.int64)
        for k in range(3):
            np.minimum.at(v2, f[:, k], fmin)
        win = live[rank[live] == np.minimum(v2[a[live]], v2[b[live]])]
        if not len(win):
            break
        chosen.append(win)
        # Claim the one-ring of the winners' ends: later winners may not touch their faces.
        ends = np.zeros(n, bool)
        ends[a[win]] = ends[b[win]] = True
        around = ends[f].any(axis=1)
        claimed[f[around].ravel()] = True
        open_ &= ~(claimed[a] | claimed[b])
    return np.concatenate(chosen) if chosen else np.zeros(0, np.int64)


def _apply(v: np.ndarray, f: np.ndarray, survivor: np.ndarray, gone: np.ndarray, place: np.ndarray,
           locked: np.ndarray, cos_flip: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The collapses of ``gone`` into ``survivor`` (moved to ``place``) applied together: new faces, new
    positions, and which collapses must be refused (a face turned too far or flattened, an edge with three faces,
    a duplicate face, a vertex pinched into two fans)."""
    n = len(v)
    remap = np.arange(n)
    remap[gone] = survivor
    owner = np.full(n, -1, np.int64)
    owner[survivor] = np.arange(len(survivor))
    owner[gone] = np.arange(len(survivor))
    new_v = v.copy()
    new_v[survivor] = place
    new_f = remap[f]
    keep = (new_f[:, 0] != new_f[:, 1]) & (new_f[:, 1] != new_f[:, 2]) & (new_f[:, 0] != new_f[:, 2])
    touched = (owner[f] >= 0).any(axis=1) & keep
    who = owner[f].max(axis=1)
    bad = np.zeros(len(survivor), bool)
    # Folds: the faces around a collapse must keep facing about the way they did, and keep an area.
    old_n = np.cross(v[f[touched, 1]] - v[f[touched, 0]], v[f[touched, 2]] - v[f[touched, 0]])
    nf = new_f[touched]
    new_n = np.cross(new_v[nf[:, 1]] - new_v[nf[:, 0]], new_v[nf[:, 2]] - new_v[nf[:, 0]])
    lo = np.linalg.norm(old_n, axis=1)
    ln = np.linalg.norm(new_n, axis=1)
    dot = np.einsum("ij,ij->i", old_n, new_n)
    folded = (ln <= 1e-12 * np.maximum(lo, 1e-300)) | (dot < cos_flip * lo * ln)
    bad[who[touched][folded]] = True
    # A face with every corner locked is a face on a border (a brick's side): its neighbour brick may make the
    # same face, so a collapse may not make a new one.
    walled = locked[nf].all(axis=1) & ~locked[f[touched]].all(axis=1)
    bad[who[touched][walled]] = True
    # Nor may it join two locked vertices by an edge they did not have: the neighbour brick may use that edge
    # for faces of its own, and after the join it would have three or four.
    ends = np.stack([nf, np.roll(nf, -1, axis=1)], axis=2).reshape(-1, 2)          # the new faces' edges
    side = locked[ends].all(axis=1)
    if side.any():
        of = f[touched]
        old = np.stack([of, np.roll(of, -1, axis=1)], axis=2).reshape(-1, 2)
        old = old[locked[old].all(axis=1)]
        new_key = ends[side].min(axis=1) * n + ends[side].max(axis=1)
        fresh = ~np.isin(new_key, old.min(axis=1) * n + old.max(axis=1))
        bad[np.repeat(who[touched], 3)[side][fresh]] = True
    kept = new_f[keep]
    # Every check below is about the faces around a survivor: all of them hold it, and a face that does not
    # cannot break them. So they look at those faces only, not at the whole mesh.
    at_survivor = np.zeros(n, bool)
    at_survivor[survivor] = True
    local = kept[at_survivor[kept].any(axis=1)]
    local_who = owner[local].max(axis=1)
    # Manifold: no edge of three faces, no face twice.
    edges = Edges(local, n)
    over = (edges.count[edges.of_face] > 2).any(axis=1)
    _, again, counts = np.unique(np.sort(local, axis=1), axis=0, return_inverse=True, return_counts=True)
    twice = counts[again.ravel()] > 1
    bad[local_who[(over | twice) & (local_who >= 0)]] = True
    # A collapse whose faces form a bowtie shows as two fans at its survivor.
    if not bad.all():
        pinched = fans_per_vertex(local, n, vertex_fans(local, n, edges))[survivor] > 1
        ends = at_survivor.copy()
        ends[gone] = True
        before = fans_per_vertex(f[ends[f].any(axis=1)], n)
        bad |= pinched & (before[survivor] <= 1) & (before[gone] <= 1)
    return new_f[keep], new_v, bad


# ---- slivers ----

def face_angles(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """The angle (radians) at each corner of each face, (m, 3)."""
    p = v[f]
    out = np.empty(f.shape)
    for k in range(3):
        a, b = p[:, (k + 1) % 3] - p[:, k], p[:, (k + 2) % 3] - p[:, k]
        la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        c = np.einsum("ij,ij->i", a, b) / np.maximum(la * lb, 1e-300)
        out[:, k] = np.arccos(np.clip(c, -1.0, 1.0))
    return out


def remove_slivers(mesh: Mesh, min_deg: float = 2.0, tolerance: float | np.ndarray = 0.0,
                   max_flip_deg: float = 60.0, max_coplanar_deg: float = 20.0, rounds: int = 8,
                   ) -> tuple[Mesh, int, int]:
    """Faces with an angle under ``min_deg``, made better. First edge flips: the diagonal of two faces within
    ``max_coplanar_deg`` of one plane turns when that raises the smaller of their smallest angles (the surface's
    own Delaunay flips), which mends the flat caps decimation leaves. Then needles: the short edge of a face
    with an angle under ``min_deg`` collapses when half its length is within the ``tolerance`` of both ends and
    the collapse passes decimation's guards. Locked vertices stay put and gain no edge to each other.
    Returns (mesh, flips, collapses)."""
    if not mesh.face_count:
        return mesh, 0, 0
    f, flipped = _flip(mesh, max_coplanar_deg, rounds)
    mesh = mesh.with_faces(f)
    mesh, collapsed = _collapse_needles(mesh, math.radians(min_deg), tolerance, max_flip_deg, rounds)
    return mesh, flipped, collapsed


def _flip(mesh: Mesh, max_coplanar_deg: float, rounds: int) -> tuple[np.ndarray, int]:
    v, f, n = mesh.vertices, mesh.faces.copy(), mesh.vertex_count
    locked = np.zeros(n, bool) if mesh.locked is None else mesh.locked
    cos_plane = math.cos(math.radians(max_coplanar_deg))
    total = 0
    for _ in range(rounds):
        edges = Edges(f, n)
        e = edges.of_face.ravel()
        order = np.argsort(e, kind="stable")
        es = e[order]
        pair = np.flatnonzero((es[1:] == es[:-1]) & (edges.count[es[1:]] == 2))
        h1, h2 = order[pair], order[pair + 1]                 # the two half-edges of each inner edge
        f1, k1, f2, k2 = h1 // 3, h1 % 3, h2 // 3, h2 % 3
        a, b, c = f[f1, k1], f[f1, (k1 + 1) % 3], f[f1, (k1 + 2) % 3]
        d = f[f2, (k2 + 2) % 3]
        ok = (f[f2, k2] == b) & (f[f2, (k2 + 1) % 3] == a) & (c != d) & ~(locked[a] & locked[b]) & \
            ~(locked[c] & locked[d])
        # The new edge must not exist already.
        lo, hi = np.minimum(c, d), np.maximum(c, d)
        ok &= ~np.isin(lo * n + hi, edges.pairs[:, 0] * n + edges.pairs[:, 1])
        idx = np.flatnonzero(ok)
        if not len(idx):
            break
        a, b, c, d, f1, f2 = a[idx], b[idx], c[idx], d[idx], f1[idx], f2[idx]
        n1, n2 = np.cross(v[b] - v[a], v[c] - v[a]), np.cross(v[a] - v[b], v[d] - v[b])
        m1, m2 = np.cross(v[d] - v[a], v[c] - v[a]), np.cross(v[b] - v[d], v[c] - v[d])
        l1, l2 = np.linalg.norm(n1, axis=1), np.linalg.norm(n2, axis=1)
        s = n1 / np.maximum(l1, 1e-300)[:, None] + n2 / np.maximum(l2, 1e-300)[:, None]
        good = (np.einsum("ij,ij->i", n1, n2) >= cos_plane * l1 * l2) & (l1 > 0) & (l2 > 0)
        good &= (np.einsum("ij,ij->i", m1, s) > 0) & (np.einsum("ij,ij->i", m2, s) > 0)
        old = np.minimum(face_angles(v, np.c_[a, b, c]).min(axis=1), face_angles(v, np.c_[b, a, d]).min(axis=1))
        new = np.minimum(face_angles(v, np.c_[a, d, c]).min(axis=1), face_angles(v, np.c_[d, b, c]).min(axis=1))
        gain = new - old
        good &= gain > 1e-6
        sel = np.flatnonzero(good)
        if not len(sel):
            break
        # Independent flips: each the best of every candidate on its two faces; no new edge made twice.
        rank = np.empty(len(sel), np.int64)
        rank[np.lexsort((_hash(np.minimum(a[sel], b[sel]) * n + np.maximum(a[sel], b[sel])), -gain[sel]))] = \
            np.arange(len(sel))
        best = np.full(len(f), len(sel), np.int64)
        np.minimum.at(best, f1[sel], rank)
        np.minimum.at(best, f2[sel], rank)
        win = sel[(best[f1[sel]] == rank) & (best[f2[sel]] == rank)]
        key = np.minimum(c[win], d[win]) * n + np.maximum(c[win], d[win])
        _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
        win = win[counts[inverse] == 1]
        if not len(win):
            break
        f[f1[win]] = np.c_[a[win], d[win], c[win]]
        f[f2[win]] = np.c_[d[win], b[win], c[win]]
        total += len(win)
    return f, total


def _collapse_needles(mesh: Mesh, min_angle: float, tolerance, max_flip_deg: float,
                      rounds: int) -> tuple[Mesh, int]:
    v, f, n = mesh.vertices.copy(), mesh.faces.copy(), mesh.vertex_count
    tol = np.broadcast_to(np.asarray(tolerance, np.float64), (n,))
    locked = np.zeros(n, bool) if mesh.locked is None else mesh.locked
    cos_flip = math.cos(math.radians(max_flip_deg))
    refused = np.zeros(0, np.int64)
    total = 0
    for _ in range(rounds):
        if not len(f):
            break
        ang = face_angles(v, f)
        k = ang.argmin(axis=1)
        thin = np.flatnonzero(ang[np.arange(len(f)), k] < min_angle)
        if not len(thin):
            break
        # A needle's short edge is the one across its smallest angle, and much shorter than the others.
        a, b = f[thin, (k[thin] + 1) % 3], f[thin, (k[thin] + 2) % 3]
        length = np.linalg.norm(v[a] - v[b], axis=1)
        longest = np.linalg.norm(v[f[thin]] - v[f[thin][:, [1, 2, 0]]], axis=2).max(axis=1)
        ok = (length < 0.1 * longest) & ~(locked[a] & locked[b]) & (0.5 * length <= np.minimum(tol[a], tol[b]))
        a, b, length = np.minimum(a, b)[ok], np.maximum(a, b)[ok], length[ok]
        key = a * n + b
        key, first = np.unique(key, return_index=True)
        a, b, length = a[first], b[first], length[first]
        keep = ~np.isin(key, refused)
        a, b, key, length = a[keep], b[keep], key[keep], length[keep]
        if not len(a):
            break
        survivor = np.where(locked[b], b, a)
        gone = np.where(survivor == a, b, a)
        place = np.where(locked[a][:, None] | locked[b][:, None], v[survivor], 0.5 * (v[a] + v[b]))
        win = _independent(f, n, a, b, length)
        bad_keys = []
        while len(win):
            new_f, new_v, bad = _apply(v, f, survivor[win], gone[win], place[win], locked, cos_flip)
            if not bad.any():
                break
            bad_keys.append(key[win[bad]])
            win = win[~bad]
        if bad_keys:
            refused = np.union1d(refused, np.concatenate(bad_keys))
        if not len(win):
            if not bad_keys:
                break
            continue
        v, f = new_v, new_f
        total += len(win)
    out = mesh.with_faces(f)
    out.vertices = v
    return out.compact(), total


# ---- normals and orientation ----

def vertex_normals(mesh: Mesh) -> np.ndarray:
    """Area-weighted smooth normals (unit; zero for an unused vertex)."""
    n = np.zeros((mesh.vertex_count, 3))
    fn = mesh.face_normals(unit=False)
    for k in range(3):
        np.add.at(n, mesh.faces[:, k], fn)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return np.divide(n, length, out=np.zeros_like(n), where=length > 0).astype(np.float32)


def facing_away(mesh: Mesh, eyes: np.ndarray) -> np.ndarray:
    """Faces whose front faces none of the camera centres ``eyes`` (k, 3): wound the wrong way, if seen at all."""
    if not mesh.face_count:
        return np.zeros(0, bool)
    c = mesh.vertices[mesh.faces].mean(axis=1)
    n = mesh.face_normals()
    eyes = np.asarray(eyes, np.float64).reshape(-1, 3)
    away = np.ones(len(c), bool)
    for e in eyes:
        away &= np.einsum("ij,ij->i", n, e - c) <= 0
    return away
