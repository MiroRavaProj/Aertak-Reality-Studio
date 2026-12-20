# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The 3D mesh of a volume (#60), brick by brick: each brick's triangles are welded, its vertices on the brick's
sides locked, finished on its own (in another process, while the graphics card fuses the next brick), and the
finished bricks joined by the keys of their locked vertices. The locked vertices are the same cut edges, at the
same places, in both bricks that share a side, so the join has no seam and needs no stitching."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from engine.mesh.finish import FinishLog, FinishSettings, finish, remove_slivers
from engine.mesh.mesh import Mesh, concatenate
from engine.mesh.tsdf import BLOCK, Brick, DepthView, RawBrick, key_coordinates, view_sees_box, weld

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


@dataclass
class Sight:
    """What the training views saw, in a form worker processes can take: each view's camera (world to view,
    fx, fy, cx, cy, width, height) and where its depth starts in one float32 ``.npy`` file on disk."""

    views: list[tuple]
    offsets: list[int]
    depth_file: str
    near: float                 # a point is seen when within this of the view's depth there

    def footprint(self, points: np.ndarray) -> np.ndarray:
        """For each point, the size of one pixel (depth / focal) of the closest view that sees it unhidden;
        inf where no view does."""
        depth = np.load(self.depth_file, mmap_mode="r")
        points = np.asarray(points, np.float64)
        out = np.full(len(points), np.inf)
        if not len(points):
            return out
        lo, hi = points.min(axis=0), points.max(axis=0)
        for (m, fx, fy, cx, cy, w, h), offset in zip(self.views, self.offsets):
            if not view_sees_box(DepthView(m, fx, fy, cx, cy, w, h, None), lo, hi):
                continue
            idx, px, py, z = project(m, fx, fy, cx, cy, w, h, points)
            if not len(idx):
                continue
            d = depth[offset + py * w + px]
            seen = np.abs(d - z) <= self.near
            np.minimum.at(out, idx[seen], z[seen] / fx)
        return out


def project(m: np.ndarray, fx: float, fy: float, cx: float, cy: float, w: int, h: int,
            points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The points in front of a view and inside its image: (ids, pixel x, pixel y, view depth)."""
    m = np.asarray(m, np.float64)
    q = points @ m[:3, :3].T + m[:3, 3]
    z = q[:, 2]
    idx = np.flatnonzero(z > 1e-9)
    px = q[idx, 0] / z[idx] * fx + cx
    py = q[idx, 1] / z[idx] * fy + cy
    inside = (px >= 0) & (py >= 0) & (px < w) & (py < h)
    idx = idx[inside]
    return idx, px[inside].astype(np.int64), py[inside].astype(np.int64), z[idx]


def _finish_brick(mesh: Mesh, settings: FinishSettings, sight: Sight | None = None) -> tuple[Mesh, list]:
    log = FinishLog()
    if sight is not None:
        mesh.footprint = sight.footprint(mesh.vertices)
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

    def __init__(self, settings: FinishSettings, workers: int | None = None, sight: Sight | None = None) -> None:
        self.settings = settings
        self.sight = sight
        self.workers = finish_workers() if workers is None else workers
        self._pool = ProcessPoolExecutor(self.workers) if self.workers > 1 else None
        self._pending: list[Future | tuple] = []
        self.logs: list[list] = []

    def add(self, raw: RawBrick) -> None:
        mesh = brick_mesh(raw)
        if not mesh.face_count:
            return
        if self._pool is None:
            self._pending.append(_finish_brick(mesh, self.settings, self.sight))
        else:
            self._pending.append(self._pool.submit(_finish_brick, mesh, self.settings, self.sight))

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


def decimate_seams(mesh: Mesh, tolerance: float | np.ndarray, rings: int = 2, max_flip_deg: float = 60.0,
                   slivers_deg: float = 2.0) -> Mesh:
    """After the join: decimate the band around the vertices that were locked on brick sides (``mesh.locked``),
    which each brick had to leave dense. Only the band's faces are worked on, with the vertices they share with
    the rest of the mesh held still, so the rest is untouched and the cost follows the band, not the mesh.
    ``tolerance``: one, or one per vertex. Returns the mesh unlocked."""
    from engine.mesh.finish import decimate
    out = mesh.with_faces(mesh.faces)
    out.locked = None
    tolerance = np.broadcast_to(np.asarray(tolerance, np.float64), (mesh.vertex_count,))
    if mesh.locked is None or not mesh.locked.any() or not (tolerance > 0).any():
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
    done = decimate(part, tolerance[used], max_flip_deg=max_flip_deg)
    if slivers_deg > 0:
        done, _, _ = remove_slivers(done, slivers_deg, tolerance[done.keys], max_flip_deg)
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
