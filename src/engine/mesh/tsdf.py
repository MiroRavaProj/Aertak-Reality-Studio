# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""TSDF fusion of rendered depth into a sparse voxel grid, and its zero level as triangles, a brick at a time
(#60). The GPU side is shaders/mesh/tsdf.slang; this file plans the grid, feeds it views and depth in groups
that fit the card, reads the triangles back and joins bricks by the keys of their cut edges.

A voxel's value depends only on its global grid coordinate and on the views that see it, taken in a fixed order,
so bricks fused apart agree on every voxel they share, and a cut edge has one key whichever brick made it."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import slangpy as spy

from engine.backend.compute.algorithms import PrefixScan
from engine.backend.compute.execution import SCAN_BLOCK_SIZE
from engine.backend.compute.gpu import CommandRecorder
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.passes import ComputePass
from engine.backend.memory.buffers import ScanResources
from engine.mesh.mesh import Mesh

BLOCK = 8
BLOCK_VOXELS = BLOCK ** 3
VOXEL_BYTES = 8                    # (value, weight) as float32
KEY_BIAS = 1 << 19                 # global grid coordinates are packed 20 bits each
_SHADER = "mesh/tsdf.slang"
_USAGE = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access


@dataclass
class DepthView:
    """A view to fuse: world -> view (4, 4) (the camera looks along +z), the pinhole in pixels, and its view
    depth (h, w) (the camera's z of what each pixel sees; NaN or <= 0 where there is no surface), or a function
    returning it, so depth can stay on disk until a brick needs it."""

    world_to_view: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    depth: np.ndarray | Callable[[], np.ndarray]
    name: str = ""

    @classmethod
    def of_camera(cls, camera, depth, name: str = "") -> DepthView:
        """From a rasterizer :class:`~engine.data.dataset.Camera` (pixel = (ndc / 2 + 1/2) x size)."""
        w, h = camera.image_size
        p = np.asarray(camera.proj_matrix, np.float64)
        return cls(np.asarray(camera.view_matrix, np.float64), p[0, 0] * w / 2, p[1, 1] * h / 2,
                   (p[0, 2] + 1) * w / 2, (p[1, 2] + 1) * h / 2, int(w), int(h), depth, name)

    def load_depth(self) -> np.ndarray:
        d = self.depth() if callable(self.depth) else self.depth
        d = np.asarray(d, np.float32).reshape(self.height, self.width)
        return np.where(np.isfinite(d) & (d > 0), d, 0.0).astype(np.float32)

    def eye(self) -> np.ndarray:
        m = np.asarray(self.world_to_view, np.float64)
        return -m[:3, :3].T @ m[:3, 3]


@dataclass
class Grid:
    """The voxel grid of a volume: grid point g at ``origin + g * voxel``; ``lo``/``hi`` the global block range
    the volume covers (hi exclusive)."""

    origin: np.ndarray
    voxel: float
    lo: np.ndarray
    hi: np.ndarray

    @classmethod
    def covering(cls, box_lo, box_hi, voxel: float, origin=None) -> Grid:
        box_lo, box_hi = np.asarray(box_lo, np.float64), np.asarray(box_hi, np.float64)
        origin = box_lo if origin is None else np.asarray(origin, np.float64)
        block_w = voxel * BLOCK
        lo = np.floor((box_lo - origin) / block_w).astype(np.int64)
        hi = np.ceil((box_hi - origin) / block_w).astype(np.int64)
        hi = np.maximum(hi, lo + 1)
        if np.any(np.abs(np.r_[lo, hi]) * BLOCK >= KEY_BIAS):
            raise ValueError(f"the volume is too many voxels across ({(hi - lo) * BLOCK}): use larger voxels")
        return cls(origin.astype(np.float32).astype(np.float64), float(np.float32(voxel)), lo, hi)

    def block_box(self, lo, hi) -> tuple[np.ndarray, np.ndarray]:
        """World box of the blocks [lo, hi)."""
        w = self.voxel * BLOCK
        return self.origin + np.asarray(lo) * w, self.origin + np.asarray(hi) * w

    def bricks(self, side: int) -> list[Brick]:
        """Columns of ``side`` x ``side`` blocks over the whole height of the grid."""
        out = []
        for by in range(int(self.lo[1]), int(self.hi[1]), side):
            for bx in range(int(self.lo[0]), int(self.hi[0]), side):
                lo = np.array([bx, by, self.lo[2]], np.int64)
                hi = np.minimum(np.array([bx + side, by + side, self.hi[2]], np.int64), self.hi)
                out.append(Brick(lo, hi))
        return out


@dataclass
class Brick:
    """The blocks [lo, hi) of a grid, as global block coordinates; it owns the cubes whose first corner is in
    them, and fuses one apron block on +x and +y besides."""

    lo: np.ndarray
    hi: np.ndarray

    @property
    def key(self) -> str:
        return "_".join(str(int(v)) for v in self.lo[:2])

    def split(self) -> list[Brick]:
        """Four quarters in the ground plane (two halves when one side is a single block)."""
        size = self.hi - self.lo
        mx = self.lo[0] + max(1, size[0] // 2)
        my = self.lo[1] + max(1, size[1] // 2)
        xs = [(self.lo[0], mx), (mx, self.hi[0])] if size[0] > 1 else [(self.lo[0], self.hi[0])]
        ys = [(self.lo[1], my), (my, self.hi[1])] if size[1] > 1 else [(self.lo[1], self.hi[1])]
        if len(xs) * len(ys) == 1:
            raise ValueError("a brick of one column of blocks cannot be split")
        return [Brick(np.array([x0, y0, self.lo[2]]), np.array([x1, y1, self.hi[2]])) for x0, x1 in xs
                for y0, y1 in ys]


@dataclass
class RawBrick:
    """What one brick extracts: per triangle the global keys of its three cut edges (k, 3) and their points
    (k, 3, 3), wound towards free space."""

    brick: Brick
    keys: np.ndarray
    points: np.ndarray
    live_blocks: int = 0
    views: int = 0
    stats: dict = field(default_factory=dict)


def global_keys(local: np.ndarray, brick_block: np.ndarray, key_dims: np.ndarray) -> np.ndarray:
    """Brick-local edge keys (as the shader names them) to global int64 keys."""
    local = local.astype(np.int64)
    direction = local & 7
    cell = local >> 3
    lx = cell % key_dims[0]
    ly = (cell // key_dims[0]) % key_dims[1]
    lz = cell // (key_dims[0] * key_dims[1])
    base = np.asarray(brick_block, np.int64) * BLOCK
    gx, gy, gz = lx + base[0] + KEY_BIAS, ly + base[1] + KEY_BIAS, lz + base[2] + KEY_BIAS
    return (((gz << 40) | (gy << 20) | gx) << 3) | direction


def key_coordinates(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Global grid coordinate (k, 3) of each key's lower grid point, and the edge direction bits."""
    keys = np.asarray(keys, np.int64)
    cell = keys >> 3
    mask = (1 << 20) - 1
    g = np.stack([cell & mask, (cell >> 20) & mask, (cell >> 40) & mask], axis=-1) - KEY_BIAS
    return g, keys & 7


def weld(keys: np.ndarray, points: np.ndarray) -> tuple[Mesh, np.ndarray]:
    """One mesh of triangles named by cut-edge keys: one vertex per key. Returns the mesh and each vertex's key."""
    keys = np.asarray(keys, np.int64).reshape(-1, 3)
    points = np.asarray(points, np.float64).reshape(-1, 3, 3)
    if not len(keys):
        return Mesh(np.zeros((0, 3)), np.zeros((0, 3), np.int64)), np.zeros(0, np.int64)
    uniq, first, inverse = np.unique(keys.ravel(), return_index=True, return_inverse=True)
    vertices = points.reshape(-1, 3)[first]
    return Mesh(vertices, inverse.reshape(-1, 3)), uniq


def join(bricks: Iterable[RawBrick]) -> tuple[Mesh, np.ndarray]:
    """Bricks extracted apart as one mesh, welded by key: no stitching, the shared edges are the same edges."""
    bricks = list(bricks)
    if not bricks:
        return weld(np.zeros((0, 3), np.int64), np.zeros((0, 3, 3)))
    return weld(np.concatenate([b.keys for b in bricks]), np.concatenate([b.points for b in bricks]))


def view_sees_box(view: DepthView, lo, hi) -> bool:
    """Whether the view's frustum may meet the box: false only when all eight corners lie
    outside one of its planes. Conservative, as fusion needs: an extra view changes no voxel."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    m = np.asarray(view.world_to_view, np.float64)
    q = corners @ m[:3, :3].T + m[:3, 3]
    x, y, z = q[:, 0], q[:, 1], q[:, 2]
    # Image-plane bounds in view coordinates: (px - cx) / fx in [-cx/fx, (w - cx)/fx], times z.
    left, right = -view.cx / view.fx, (view.width - view.cx) / view.fx
    top, bottom = -view.cy / view.fy, (view.height - view.cy) / view.fy
    if np.all(z <= 0):
        return False
    if np.all(x < left * z) or np.all(x > right * z):
        return False
    return not (np.all(y < top * z) or np.all(y > bottom * z))


def view_crop(view: DepthView, lo, hi) -> tuple[int, int, int, int]:
    """The pixels (x0, y0, x1, y1) a box can project to in a view, with a pixel to spare; the whole image when
    the box reaches behind the camera."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    m = np.asarray(view.world_to_view, np.float64)
    q = corners @ m[:3, :3].T + m[:3, 3]
    if (q[:, 2] <= 1e-9).any():
        return 0, 0, view.width, view.height
    px = q[:, 0] / q[:, 2] * view.fx + view.cx
    py = q[:, 1] / q[:, 2] * view.fy + view.cy
    x0 = int(np.clip(np.floor(px.min()) - 1, 0, view.width))
    x1 = int(np.clip(np.ceil(px.max()) + 2, 0, view.width))
    y0 = int(np.clip(np.floor(py.min()) - 1, 0, view.height))
    y1 = int(np.clip(np.ceil(py.max()) + 2, 0, view.height))
    return x0, y0, max(x1, x0), max(y1, y0)


class TsdfFusion(ComputePass):
    """Fuses and extracts one brick at a time through the shared command recorder.

    ``mu_vox``/``mu_px``: the truncation band, never thinner than that many voxels nor than that many pixels of
    the view. ``group_bytes``: depth of at most this many bytes goes to the card at once."""

    KERNELS = {name: (_SHADER, name) for name in (
        "markBands", "compactBlocks", "clearVoxels", "fuseVoxels", "countTriangles", "emitTriangles")}

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, *, mu_vox: float = 3.0,
                 mu_px: float = 4.0, group_bytes: int = 256 << 20) -> None:
        super().__init__(commands, kernels)
        self.device = kernels.device
        self.mu_vox, self.mu_px = float(mu_vox), float(mu_px)
        self.group_bytes = int(group_bytes)
        self._buffers: dict[str, spy.Buffer] = {}
        self._scan: PrefixScan | None = None
        self._kernels = kernels
        self.peak_bytes = 0

    # ---- buffers ----

    def _buffer(self, name: str, nbytes: int) -> spy.Buffer:
        nbytes = max(int(nbytes), 16)
        buf = self._buffers.get(name)
        if buf is None or buf.size < nbytes:
            if buf is not None:
                del self._buffers[name]
            buf = self._buffers[name] = self.device.create_buffer(size=nbytes, usage=_USAGE, label=f"tsdf_{name}")
            self.peak_bytes = max(self.peak_bytes, self.allocated_bytes())
        return buf

    def allocated_bytes(self) -> int:
        return sum(int(b.size) for b in self._buffers.values())

    def release(self) -> None:
        self._buffers.clear()
        self._scan = None

    def _scanner(self, n: int) -> PrefixScan:
        blocks = max(1, -(-n // SCAN_BLOCK_SIZE))
        res = self._scan.resources if self._scan is not None else None
        if res is None or res.block_sums.shape[0] < blocks:
            size = max(blocks, 1024)

            def nd(count: int) -> spy.Tensor:
                return spy.Tensor.empty(device=self.device, dtype="uint", shape=(max(count, 1),), usage=_USAGE)
            res = ScanResources(work=None, block_sums=nd(size), block_sums_l2=nd(-(-size // SCAN_BLOCK_SIZE) + 1),
                                total=nd(1))
            self._scan = PrefixScan(self.commands, self._kernels, res)
        return self._scan

    def _wait(self) -> None:
        self.commands.runtime.wait_for_submit(self.commands.last_submit_id)

    def _read_uint(self, buf, count: int = 1) -> np.ndarray:
        self._wait()
        return buf.to_numpy().view(np.uint32)[:count].copy()

    # ---- views ----

    def _groups(self, views: Sequence[DepthView], crops: list) -> list[list[int]]:
        """Consecutive views whose depth crops fit ``group_bytes`` together (at least one each)."""
        groups, current, size = [], [], 0
        for i, (x0, y0, x1, y1) in enumerate(crops):
            nbytes = (x1 - x0) * (y1 - y0) * 4
            if current and size + nbytes > self.group_bytes:
                groups.append(current)
                current, size = [], 0
            current.append(i)
            size += nbytes
        if current:
            groups.append(current)
        return groups

    def _upload_group(self, views: Sequence[DepthView], depths: dict[int, np.ndarray],
                      crops: dict[int, tuple[int, int, int, int]]) -> tuple[int, int]:
        """Send the views of a group and the crop (x0, y0, x1, y1) of each one's depth that the brick needs.
        Returns (views, most pixels of one crop)."""
        rows, sizes, chunks, offset, most = [], [], [], 0, 1
        for i in sorted(depths):
            view = views[i]
            x0, y0, x1, y1 = crops[i]
            m = np.asarray(view.world_to_view, np.float64)
            rows += [m[0], m[1], m[2], [view.fx, view.fy, view.cx, view.cy]]
            sizes.append([x1 - x0, y1 - y0, offset, x0 | (y0 << 16)])
            chunks.append(depths[i][y0:y1, x0:x1].ravel())
            offset += (x1 - x0) * (y1 - y0)
            most = max(most, (x1 - x0) * (y1 - y0))
        self._buffer("views", 16 * len(rows)).copy_from_numpy(np.asarray(rows, np.float32))
        self._buffer("view_size", 16 * len(sizes)).copy_from_numpy(np.asarray(sizes, np.uint32))
        depth = np.concatenate(chunks).astype(np.float32) if offset else np.zeros(4, np.float32)
        self._buffer("depth", 4 * max(offset, 1)).copy_from_numpy(depth)
        return len(sizes), most

    def _common(self, brick_block: np.ndarray, dims: np.ndarray, grid: Grid) -> dict:
        return dict(grid_origin=spy.float3(*grid.origin.astype(np.float32)), voxel=float(grid.voxel),
                    brick_block=spy.int3(*(int(v) for v in brick_block)), dims=spy.uint3(*(int(v) for v in dims)))

    # ---- one brick ----

    def brick(self, grid: Grid, brick: Brick, views: Sequence[DepthView], *, depth_cache: dict | None = None,
              max_blocks: int | None = None) -> RawBrick:
        """Fuse ``views`` (in this order) into ``brick`` and extract its triangles. ``max_blocks``: a brick with
        more live blocks raises :class:`BrickTooLarge` (the caller splits it)."""
        dims = (brick.hi - brick.lo) + np.array([1, 1, 0])          # the apron on +x and +y
        block_count = int(np.prod(dims))
        key_dims = dims * BLOCK
        if int(np.prod(key_dims)) * 8 >= 1 << 32:
            raise BrickTooLarge(f"brick {dims} blocks is too large for 32-bit edge keys")
        common = self._common(brick.lo, dims, grid)
        band = dict(mu_vox=self.mu_vox, mu_px=self.mu_px)
        box = grid.block_box(brick.lo, brick.hi + np.array([1, 1, 0]))
        crops = [view_crop(v, *box) for v in views]
        groups = self._groups(views, crops)
        cache = {} if depth_cache is None else depth_cache

        def depth_of(i: int) -> np.ndarray:
            key = views[i].name or id(views[i])
            if key not in cache:
                cache[key] = views[i].load_depth()
            return cache[key]

        marks = self._buffer("marks", 4 * block_count)
        slots = self._buffer("slots", 4 * block_count)
        k = self._k
        with self.commands.recording("tsdf_clear_marks"):
            self.commands.batch.encoder.clear_buffer(marks)      # all of it: it may be larger than this brick
        for group in groups:
            n, max_pixels = self._upload_group(views, {i: depth_of(i) for i in group}, dict(enumerate(crops)))
            with self.commands.recording("tsdf_mark"):
                self._dispatch(k.markBands, "tsdf_mark", thread_count=[max_pixels, n, 1],
                               views=self._buffers["views"], view_size=self._buffers["view_size"],
                               depth=self._buffers["depth"], marks=marks, view_count=n, max_pixels=max_pixels,
                               **common, **band)
        scan = self._scanner(block_count)
        with self.commands.recording("tsdf_scan"):
            scan.scan(block_count, _AsTensor(marks), _AsTensor(slots), scan.resources.total)
        live_count = int(self._read_uint(scan.resources.total.storage)[0])
        if max_blocks is not None and live_count > max_blocks:
            raise BrickTooLarge(f"{live_count:,} live blocks, {max_blocks:,} fit")
        out = RawBrick(brick, np.zeros((0, 3), np.int64), np.zeros((0, 3, 3), np.float32), live_count, len(views))
        if live_count == 0:
            return out
        live = self._buffer("live", 4 * live_count)
        tsdf = self._buffer("tsdf", VOXEL_BYTES * BLOCK_VOXELS * live_count)
        voxels = live_count * BLOCK_VOXELS
        with self.commands.recording("tsdf_compact"):
            self._dispatch(k.compactBlocks, "tsdf_compact", thread_count=[block_count, 1, 1], marks=marks,
                           slots=slots, live=live, block_count=block_count)
            self._dispatch(k.clearVoxels, "tsdf_clear", thread_count=[voxels, 1, 1], tsdf=tsdf, voxel_count=voxels)
        for group in groups:
            n, _ = self._upload_group(views, {i: depth_of(i) for i in group}, dict(enumerate(crops)))
            with self.commands.recording("tsdf_fuse"):
                self._dispatch(k.fuseVoxels, "tsdf_fuse", thread_count=[voxels, 1, 1],
                               views=self._buffers["views"], view_size=self._buffers["view_size"],
                               depth=self._buffers["depth"], live=live, tsdf=tsdf, view_count=n,
                               live_count=live_count, **common, **band)
        counts = self._buffer("block_triangles", 4 * live_count)
        first = self._buffer("block_first", 4 * live_count)
        extract = dict(slots=slots, tsdf=tsdf, live=live, live_count=live_count, brick_block=common["brick_block"],
                       dims=common["dims"])
        with self.commands.recording("tsdf_count"):
            self._dispatch(k.countTriangles, "tsdf_count", thread_count=[voxels, 1, 1], block_triangles=counts,
                           **extract)
            scan = self._scanner(live_count)
            scan.scan(live_count, _AsTensor(counts), _AsTensor(first), scan.resources.total)
        triangles = int(self._read_uint(scan.resources.total.storage)[0])
        if triangles == 0:
            return out
        keys = self._buffer("keys", 12 * triangles)
        points = self._buffer("points", 36 * triangles)
        with self.commands.recording("tsdf_emit"):
            self._dispatch(k.emitTriangles, "tsdf_emit", thread_count=[voxels, 1, 1], block_first=first, keys=keys,
                           points=points, grid_origin=common["grid_origin"], voxel=common["voxel"], **extract)
        self._wait()
        local = keys.to_numpy().view(np.uint32)[:3 * triangles].reshape(-1, 3)
        out.points = points.to_numpy().view(np.float32)[:9 * triangles].reshape(-1, 3, 3).copy()
        out.keys = global_keys(local, brick.lo, key_dims)
        return out


class BrickTooLarge(RuntimeError):
    """A brick holds more live blocks than the card has room for: split it."""


class _AsTensor:
    """A raw buffer where PrefixScan expects a tensor (it only reads ``.storage``)."""

    def __init__(self, buffer: spy.Buffer) -> None:
        self.storage = buffer


def fuse_volume(fusion: TsdfFusion, grid: Grid, views: Sequence[DepthView], *, brick_blocks: int = 32,
                max_blocks: int | None = None, depth_cache: dict | None = None,
                on_brick: Callable[[RawBrick], None] | None = None,
                cancelled: Callable[[], bool] = lambda: False) -> list[RawBrick]:
    """Every brick of ``grid`` with the views that may see it, in view order. A brick with more live blocks than
    ``max_blocks`` is split into quarters until it fits. ``on_brick`` gets each brick as it is done (to stream
    it to disk); the returned list then holds only their statistics."""
    todo = grid.bricks(brick_blocks)
    done: list[RawBrick] = []
    while todo:
        if cancelled():
            break
        brick = todo.pop(0)
        lo, hi = grid.block_box(brick.lo, brick.hi + np.array([1, 1, 0]))
        seeing = [i for i, v in enumerate(views) if view_sees_box(v, lo, hi)]
        if not seeing:
            continue
        try:
            raw = fusion.brick(grid, brick, [views[i] for i in seeing], depth_cache=depth_cache,
                               max_blocks=max_blocks)
        except BrickTooLarge:
            todo[:0] = brick.split()
            continue
        if on_brick is not None:
            on_brick(raw)
            raw = RawBrick(raw.brick, raw.keys[:0], raw.points[:0], raw.live_blocks, raw.views,
                           dict(raw.stats, triangles=len(raw.keys)))
        done.append(raw)
    return done
