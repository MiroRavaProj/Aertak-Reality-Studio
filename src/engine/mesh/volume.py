# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The 3D mesh of a volume (#60), brick by brick: each brick's triangles are welded, its vertices on the brick's
sides locked, finished on its own (in another process, while the graphics card fuses the next brick), and the
finished bricks joined by the keys of their locked vertices. The locked vertices are the same cut edges, at the
same places, in both bricks that share a side, so the join has no seam and needs no stitching."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ProcessPoolExecutor

import numpy as np

from engine.mesh.finish import FinishLog, FinishSettings, finish
from engine.mesh.mesh import Mesh, concatenate
from engine.mesh.tsdf import BLOCK, Brick, DepthView, RawBrick, key_coordinates, weld

BRICK_BYTES = 2 * 1024 ** 3   # RAM to finish one brick: 1.9 GiB traced on a Charlie brick of 1.57 M faces (32^2 blocks)


def brick_mesh(raw: RawBrick) -> Mesh:
    """The welded mesh of one brick, with its keys, and its vertices on the brick's four sides locked."""
    mesh, keys = weld(raw.keys, raw.points)
    mesh.keys = keys
    mesh.locked = on_brick_sides(keys, raw.brick)
    return mesh


def on_brick_sides(keys: np.ndarray, brick: Brick) -> np.ndarray:
    """Which cut edges lie in one of the brick's x or y sides (a whole edge in the plane): the edges a
    neighbouring brick cuts too. A brick holds every z, so it has no z sides."""
    g, d = key_coordinates(keys)
    lo, hi = np.asarray(brick.lo, np.int64) * BLOCK, np.asarray(brick.hi, np.int64) * BLOCK
    on = np.zeros(len(keys), bool)
    for axis, bit in ((0, 1), (1, 2)):
        flat = (d & bit) == 0
        on |= flat & ((g[:, axis] == lo[axis]) | (g[:, axis] == hi[axis]))
    return on


def join_finished(meshes: Sequence[Mesh]) -> Mesh:
    """Finished bricks as one mesh: locked vertices with one key become one vertex; no other is merged."""
    meshes = [m for m in meshes if m is not None and m.face_count]
    if not meshes:
        return Mesh(np.zeros((0, 3)), np.zeros((0, 3), np.int64))
    m = concatenate(meshes)
    if m.keys is None or m.locked is None:
        return m
    name = np.where(m.locked, m.keys, -1 - np.arange(m.vertex_count, dtype=np.int64))
    _, first, inverse = np.unique(name, return_index=True, return_inverse=True)
    out = m.take_vertices(first)
    out.faces = inverse.reshape(-1)[m.faces]
    return out


def _finish_brick(mesh: Mesh, settings: FinishSettings) -> tuple[Mesh, list]:
    log = FinishLog()
    out = finish(mesh, settings, log)
    return out, log.steps


def free_ram_bytes() -> int | None:
    """The RAM free now, or None when the platform does not say."""
    import sys
    try:
        if sys.platform == "win32":
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                            ("page_total", ctypes.c_ulonglong), ("page_avail", ctypes.c_ulonglong),
                            ("virtual_total", ctypes.c_ulonglong), ("virtual_avail", ctypes.c_ulonglong),
                            ("extended", ctypes.c_ulonglong)]
            status = _Status()
            status.length = ctypes.sizeof(_Status)
            return int(status.avail) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None


def finish_workers(free_bytes: int | None = None) -> int:
    """How many bricks to finish at once: by cores, and by the RAM each may take."""
    if free_bytes is None:
        free_bytes = free_ram_bytes()
        if free_bytes is None:
            free_bytes = 2 * BRICK_BYTES       # unknown: two at a time
    cores = max(1, (os.cpu_count() or 2) - 2)
    return max(1, min(cores, 8, int(free_bytes * 0.5 // BRICK_BYTES)))


class BrickFinisher:
    """Finishes bricks in worker processes as they come from the graphics card; one process means here."""

    def __init__(self, settings: FinishSettings, workers: int | None = None) -> None:
        self.settings = settings
        self.workers = finish_workers() if workers is None else workers
        self._pool = ProcessPoolExecutor(self.workers) if self.workers > 1 else None
        self._pending: list[Future | tuple] = []
        self.logs: list[list] = []

    def add(self, raw: RawBrick) -> None:
        mesh = brick_mesh(raw)
        if not mesh.face_count:
            return
        if self._pool is None:
            self._pending.append(_finish_brick(mesh, self.settings))
        else:
            self._pending.append(self._pool.submit(_finish_brick, mesh, self.settings))

    def results(self, cancelled: Callable[[], bool] = lambda: False) -> list[Mesh]:
        out = []
        try:
            for item in self._pending:
                if cancelled():
                    break
                mesh, rows = item.result() if isinstance(item, Future) else item
                out.append(mesh)
                self.logs.append(rows)
        finally:
            self.close()
        return out

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None


def color_vertices(mesh: Mesh, views: Sequence[DepthView], colours: Callable[[int], np.ndarray],
                   depths: Callable[[int], np.ndarray], near: float) -> np.ndarray:
    """A colour for each vertex from the view that sees it most squarely and closest, among the views where it
    is not hidden (its depth within ``near`` of the view's depth there). Vertices no view sees are grey."""
    v = mesh.vertices
    normals = mesh.normals if mesh.normals is not None else np.zeros_like(v)
    best = np.full(len(v), -np.inf)
    out = np.full((len(v), 3), 128, np.uint8)
    for i, view in enumerate(views):
        m = np.asarray(view.world_to_view, np.float64)
        q = v @ m[:3, :3].T + m[:3, 3]
        z = q[:, 2]
        front = z > 1e-9
        px = np.full(len(v), -1.0)
        py = np.full(len(v), -1.0)
        px[front] = q[front, 0] / z[front] * view.fx + view.cx
        py[front] = q[front, 1] / z[front] * view.fy + view.cy
        inside = front & (px >= 0) & (py >= 0) & (px < view.width) & (py < view.height)
        if not inside.any():
            continue
        idx = np.flatnonzero(inside)
        ix, iy = px[idx].astype(np.int64), py[idx].astype(np.int64)
        d = depths(i)[iy, ix]
        seen = np.abs(d - z[idx]) <= near
        idx, ix, iy = idx[seen], ix[seen], iy[seen]
        if not len(idx):
            continue
        to_eye = view.eye() - v[idx]
        dist = np.linalg.norm(to_eye, axis=1)
        facing = np.einsum("ij,ij->i", normals[idx], to_eye) / np.maximum(dist, 1e-12)
        score = facing / np.maximum(dist, 1e-12)
        better = score > best[idx]
        idx, ix, iy = idx[better], ix[better], iy[better]
        best[idx] = score[better]
        out[idx] = colours(i)[iy, ix]
    return out


def decimate_seams(mesh: Mesh, tolerance: float, rings: int = 2, max_flip_deg: float = 60.0) -> Mesh:
    """After the join: decimate the band around the vertices that were locked on brick sides (``mesh.locked``),
    which each brick had to leave dense. Only the band's faces are worked on, with the vertices they share with
    the rest of the mesh held still, so the rest is untouched and the cost follows the band, not the mesh.
    Returns the mesh unlocked."""
    from engine.mesh.finish import decimate
    out = mesh.with_faces(mesh.faces)
    out.locked = None
    if mesh.locked is None or not mesh.locked.any() or tolerance <= 0:
        return out
    band = mesh.locked.copy()
    for _ in range(rings):
        band[mesh.faces[band[mesh.faces].any(axis=1)].ravel()] = True
    inner = band[mesh.faces].all(axis=1)                 # the faces worked on
    if not inner.any():
        return out
    held = np.zeros(mesh.vertex_count, bool)
    held[mesh.faces[~inner].ravel()] = True              # shared with the faces left alone
    # The faces left alone that touch the band go in too, every corner held: they never change, but the
    # decimation sees their edges, and so never gives one of them a third face.
    context = ~inner & (held & band)[mesh.faces].any(axis=1)
    work = inner | context
    used = np.unique(mesh.faces[work])
    part = mesh.take_vertices(used, faces=mesh.faces[work])
    locked = held.copy()
    locked[mesh.faces[context].ravel()] = True
    part.locked = locked[used]
    part.keys = used.astype(np.int64)                    # which vertex of the mesh each one was
    done = decimate(part, tolerance, max_flip_deg=max_flip_deg)
    # Splice: the band's new faces on the old vertices it kept (held ones never move), the rest as it was.
    vertices = mesh.vertices.copy()
    vertices[done.keys] = done.vertices
    faces = np.concatenate([mesh.faces[~work], done.keys[done.faces]])
    out = Mesh(vertices, faces, texture=mesh.texture, extra=dict(mesh.extra))
    for name in mesh.per_vertex():
        setattr(out, name, getattr(mesh, name))
    out = out.compact()
    out.locked = None
    return out
