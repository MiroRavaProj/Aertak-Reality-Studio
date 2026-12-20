# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Mesh colour from the model's renders (#62), on the graphics card (shaders/mesh/bake.slang): the colour of any
points of the mesh (an atlas's texels, or its vertices) from the views that see them unhidden, the three best per
point. Renders, not photos: they agree from view to view (one colour correction, no exposure steps), so no seams
need levelling, and the mesh has the colours of the orthophoto and the 3D view.

Points go to the card in chunks and views in groups that fit ``budget`` bytes, so a 4 GB card bakes any page."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import slangpy as spy

from engine.backend.compute.gpu import CommandRecorder
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.passes import ComputePass
from engine.mesh.tsdf import DepthView, view_sees_box

_SHADER = "mesh/bake.slang"
_USAGE = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
POINT_BYTES = 16 + 16 + 48 + 4         # position, normal, three slots, the result


@dataclass
class ColourView(DepthView):
    """A view to bake from: as :class:`DepthView`, and its colour (h, w, 3) uint8 or a function returning it."""

    colour: np.ndarray | Callable[[], np.ndarray] | None = None

    def load_colour(self) -> np.ndarray:
        c = self.colour() if callable(self.colour) else self.colour
        return np.asarray(c, np.uint8).reshape(self.height, self.width, 3)


class Baker(ComputePass):
    """``near``/``near_px``: a view sees a point when its rendered depth there is within max(near, near_px
    pixels of the view) of the point's depth. ``budget``: bytes of points and of views on the card at once."""

    KERNELS = {name: (_SHADER, name) for name in ("bakeClear", "bakeViews", "bakeResolve")}

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, *, near: float, near_px: float = 2.0,
                 budget: int = 512 << 20) -> None:
        super().__init__(commands, kernels)
        self.device = kernels.device
        self.near, self.near_px = float(near), float(near_px)
        self.budget = int(budget)
        self._buffers: dict[str, spy.Buffer] = {}
        self.peak_bytes = 0

    def _buffer(self, name: str, nbytes: int) -> spy.Buffer:
        nbytes = max(int(nbytes), 16)
        buf = self._buffers.get(name)
        if buf is None or buf.size < nbytes:
            if buf is not None:
                del self._buffers[name]
            buf = self._buffers[name] = self.device.create_buffer(size=nbytes, usage=_USAGE, label=f"bake_{name}")
            self.peak_bytes = max(self.peak_bytes, sum(int(b.size) for b in self._buffers.values()))
        return buf

    def release(self) -> None:
        self._buffers.clear()

    def _groups(self, views: Sequence[ColourView]) -> list[list[int]]:
        """Consecutive views whose depth and colour fit half the budget together (at least one each)."""
        groups, current, size = [], [], 0
        for i, v in enumerate(views):
            nbytes = v.width * v.height * 8
            if current and size + nbytes > self.budget // 2:
                groups.append(current)
                current, size = [], 0
            current.append(i)
            size += nbytes
        if current:
            groups.append(current)
        return groups

    def _upload(self, views: Sequence[ColourView], group: list[int]) -> None:
        rows, sizes, depths, colours, offset = [], [], [], [], 0
        for i in group:
            v = views[i]
            m = np.asarray(v.world_to_view, np.float64)
            rows += [m[0], m[1], m[2], [v.fx, v.fy, v.cx, v.cy]]
            sizes.append([v.width, v.height, offset, 0])
            depths.append(v.load_depth().ravel())
            rgb = v.load_colour().reshape(-1, 3).astype(np.uint32)
            colours.append(rgb[:, 0] | (rgb[:, 1] << 8) | (rgb[:, 2] << 16) | np.uint32(255 << 24))
            offset += v.width * v.height
        self._buffer("views", 16 * len(rows)).copy_from_numpy(np.asarray(rows, np.float32))
        self._buffer("view_size", 16 * len(sizes)).copy_from_numpy(np.asarray(sizes, np.uint32))
        self._buffer("depth", 4 * offset).copy_from_numpy(np.concatenate(depths).astype(np.float32))
        self._buffer("colour", 4 * offset).copy_from_numpy(np.concatenate(colours).astype(np.uint32))

    def bake(self, points: np.ndarray, normals: np.ndarray | None, views: Sequence[ColourView],
             cancelled: Callable[[], bool] = lambda: False) -> tuple[np.ndarray, np.ndarray]:
        """The colour (n, 3) uint8 of each point, and whether any view saw it (n,) bool. ``normals``: unit,
        per point (or None: every direction alike)."""
        points = np.asarray(points, np.float64)
        n = len(points)
        rgb = np.zeros((n, 3), np.uint8)
        seen = np.zeros(n, bool)
        if not n or not views:
            return rgb, seen
        normals = np.zeros_like(points) if normals is None else np.asarray(normals, np.float64)
        chunk = max(1024, (self.budget // 2) // POINT_BYTES)
        k = self._k
        for start in range(0, n, chunk):
            if cancelled():
                break
            p = points[start:start + chunk]
            count = len(p)
            lo, hi = p.min(axis=0), p.max(axis=0)
            seeing = [v for v in views if view_sees_box(v, lo, hi)]
            if not seeing:
                continue
            pts = self._buffer("points", 16 * count)
            pts.copy_from_numpy(np.c_[p, np.zeros(count)].astype(np.float32))
            nrm = self._buffer("normals", 16 * count)
            nrm.copy_from_numpy(np.c_[normals[start:start + count], np.zeros(count)].astype(np.float32))
            slots = self._buffer("slots", 48 * count)
            out = self._buffer("rgba", 4 * count)
            with self.commands.recording("bake_clear"):
                self._dispatch(k.bakeClear, "bake_clear", thread_count=[3 * count, 1, 1], slots=slots, count=count)
            for group in self._groups(seeing):
                self._upload(seeing, group)
                with self.commands.recording("bake_views"):
                    self._dispatch(k.bakeViews, "bake_views", thread_count=[count, 1, 1], points=pts, normals=nrm,
                                   views=self._buffers["views"], view_size=self._buffers["view_size"],
                                   depth=self._buffers["depth"], colour=self._buffers["colour"], slots=slots,
                                   count=count, view_count=len(group), near=self.near, near_px=self.near_px)
            with self.commands.recording("bake_resolve"):
                self._dispatch(k.bakeResolve, "bake_resolve", thread_count=[count, 1, 1], slots=slots, rgba=out,
                               count=count)
            self.commands.runtime.wait_for_submit(self.commands.last_submit_id)
            packed = out.to_numpy().view(np.uint32)[:count]
            rgb[start:start + count] = np.c_[packed & 255, (packed >> 8) & 255, (packed >> 16) & 255]
            seen[start:start + count] = (packed >> 24) > 0
        return rgb, seen
