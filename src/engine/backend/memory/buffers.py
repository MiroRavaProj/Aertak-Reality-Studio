# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""GPU resources grouped by owner, including backend-sized fixed-point gradient accumulators."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields

import numpy as np
import slangpy as spy

from engine.backend.compute.execution import (
    CLUSTER_SIZE,
    RADIX_GLOBAL_HIST_SIZE,
    RADIX_PART_SIZE,
    RASTER_BUCKET_SIZE,
    SCAN_BLOCK_SIZE,
    TILE_AREA,
    TILE_HEIGHT,
    TILE_WIDTH,
)
from engine.backend.compute.fixed_point import FIXED_POINT_INT64, fixed_point_format
from engine.backend.memory.layout import StructLayout

# One fixed-point gradient accumulator per optimized scalar, in GaussianChannel order.
GRAD_SCALAR_COMPONENTS = (
    "mean_x", "mean_y", "mean_z",
    "log_scale_x", "log_scale_y", "log_scale_z",
    "rot_w", "rot_x", "rot_y", "rot_z",
    "opacity",
    "color_r", "color_g", "color_b",
)
# Written by projectionBackward / shBackward / addRegularization and read by adamStep only: the split chain.
# The fused step (#94) keeps them in registers, so they are allocated at full size only when that chain runs.
GRAD_GEOMETRY_COMPONENTS = GRAD_SCALAR_COMPONENTS[:10]
GRAD_2D_SEED_COMPONENTS = ("mean2d_x", "mean2d_y", "conic_a", "conic_b", "conic_c", "amplitude")
ETA_ACCUM_COMPONENTS = ("n_high", "n_low", "max_x", "max_y", "max_z")

# Full-resolution indoor training can exceed 15.5M splat/tile pairs in one view.
DEFAULT_MAX_SORT_PAIRS = 16_776_960
PPISP_PARAMS = 12  # shaders/losses/ppisp.slang and engine/common/isp.py
PPISP_GRADIENT_SHARDS = 64
# The per-photo bilateral grid (#76), as shaders/losses/ppisp.slang has it: 16 x 16 x 8 cells of 9 values; per
# cell 10 sums (the 9 gradients and a weight), in 4 shards.
PPISP_GRID_CELLS = 16 * 16 * 8
PPISP_GRID_CHANNELS = 9
PPISP_GRID_SUMS = PPISP_GRID_CHANNELS + 1
PPISP_GRID_SHARDS = 4
# The calibration warp (#77), as shaders/losses/calibration_warp.slang has it: 5 sums per control point.
WARP_SUMS = 5
WARP_SHARDS = 32  # shaders/losses/calibration_warp.slang
# A view distance no camera has set yet (common/view_size.slang).
VIEW_DISTANCE_UNSEEN = 0xFFFFFFFF
DEAD_RULES = 3   # the dead-splat counters: peak weight, not rendered, not finite
RECYCLE_PLAN_WORDS = 8   # engine.backend.densify.recycle.PLAN_WORDS and recycle.slang's PLAN_WORDS


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def max_raster_buckets(max_sort_pairs: int, num_tiles: int) -> int:
    """Upper bound on sum over tiles of ceil(len / RASTER_BUCKET_SIZE)."""
    return ceil_div(max_sort_pairs, RASTER_BUCKET_SIZE) + num_tiles


_DEFAULT_BUFFER_USAGE = (
    spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access)


def _make_labeled_tensor(device, dtype, shape, label, usage):
    """A Tensor whose storage carries a debug label (Nsight memory view).

    Metal and Vulkan name a buffer only at creation, so this builds the labeled storage
    first and views it as a tensor, falling back to an unlabeled tensor if slangpy's
    internals change. The probe only resolves the dtype, so it has one element: the GPU
    frees a dropped buffer later, and full-size probes would double the memory in use.
    """
    try:
        element = spy.Tensor.empty(device, shape=(1,), dtype=dtype, usage=usage).dtype
        buffer = device.create_buffer(
            size=math.prod(shape) * int(element.buffer_layout.reflection.stride), usage=usage,
            memory_type=spy.MemoryType.device_local, label=label)
        return spy.Tensor(storage=buffer, dtype=element, shape=tuple(shape))
    except Exception:
        return spy.Tensor.empty(device, shape=shape, dtype=dtype, usage=usage)


@dataclass
class PrimitiveStorage:
    values: spy.Tensor
    active_count: spy.Tensor
    filter_3d: spy.Tensor
    layout: StructLayout


@dataclass
class AdamResources:
    state: spy.Tensor
    dispatch_args: spy.Tensor


@dataclass
class ScratchArena:
    """Raw buffer every compaction / Morton scatter stages through, one resource at a time.

    Sized for the largest whole-resource scatter; SH moment planes go in batches that fit.
    """
    buffer: spy.Tensor
    capacity_bytes: int
    copy_dispatch_args: spy.Tensor

    @property
    def storage(self):
        return self.buffer.storage


@dataclass
class ScanResources:
    work: spy.Tensor | None
    block_sums: spy.Tensor
    block_sums_l2: spy.Tensor
    total: spy.Tensor


@dataclass
class SortResources:
    """Ping-pong (key_lo, key_hi, value) pairs plus radix-sort scratch."""
    keys_lo: spy.Tensor
    keys_hi: spy.Tensor
    values: spy.Tensor
    keys_lo_alt: spy.Tensor
    keys_hi_alt: spy.Tensor
    values_alt: spy.Tensor
    global_hist: spy.Tensor
    pass_hist: spy.Tensor
    dispatch_args: spy.Tensor
    stats: spy.Tensor         # [peak requested pairs, sorts that dropped pairs]
    capacity: int
    # Keys wider than 32 bits fit only for the first ``wide_capacity`` pairs: keys_hi holds no more words.
    wide_capacity: int = 1


@dataclass
class RasterResources:
    """Per-frame forward intermediates, kept for the backward pass."""
    projected_2d: spy.Tensor
    blend_data: spy.Tensor
    tile_count_per_gaussian: spy.Tensor
    # Splats sorted front to back once per view; pairs are then emitted in that order.
    depth_sort: SortResources
    depth_count: spy.Tensor
    # [splats the current view sees, most any view saw]: counted when the pairs are laid out (#119 #122).
    visible_stats: spy.Tensor
    tile_count_by_depth: spy.Tensor
    pair_offset_by_depth: spy.Tensor
    tile_start: spy.Tensor
    tile_end: spy.Tensor
    bucket_count: spy.Tensor
    bucket_offsets: spy.Tensor
    bucket_offset_total: spy.Tensor
    raster_checkpoints: spy.Tensor
    output_image: spy.Texture     # .a = 1 - final transmittance
    gaussian_count_per_pixel: spy.Texture
    cluster_visible: spy.Tensor
    cluster_aabb_min: spy.Tensor | None = None
    cluster_aabb_max: spy.Tensor | None = None


@dataclass
class BackwardResources:
    """Live-bucket compaction for the warp-per-bucket backward."""
    live_bucket_count: spy.Tensor
    live_bucket_offsets: spy.Tensor
    live_bucket_total: spy.Tensor
    live_buckets: spy.Tensor
    dispatch_args: spy.Tensor


@dataclass
class GradientResources:
    params: dict[str, spy.Tensor]   # GRAD_SCALAR_COMPONENTS
    seeds: dict[str, spy.Tensor]    # GRAD_2D_SEED_COMPONENTS, blend -> projection
    screen_x: spy.Tensor            # this step's screen-space gradient
    screen_y: spy.Tensor

    def param_kwargs(self) -> dict:
        return {f"grad_{name}": buffer.storage for name, buffer in self.params.items()}

    def seed_kwargs(self) -> dict:
        return {f"grad_{name}": buffer.storage for name, buffer in self.seeds.items()}


@dataclass
class DepthResources:
    """The depth losses' images (#50, #52): the forward's depth, its median's splat and dL/d(median depth)."""
    image: spy.Texture                # rg32_float (sum w_i d_i, median depth), forward_depth.slang
    median_slot: spy.Texture          # r32_uint, the median's splat: its place in the tile's list + 1
    gradient: spy.Texture             # r32_float, dL/d(median depth), written by the depth loss
    # The depth distortion (#52), when it is on: (sum w c, sum w c^2) with c = ln(depth), forward_depth.slang;
    # the same at each bucket's start, beside raster_checkpoints; dL/dD per pixel, written by the depth loss.
    distortion_image: spy.Texture | None = None         # rg32_float
    distortion_checkpoints: spy.Tensor | None = None    # float2, max_buckets * TILE_AREA
    distortion_gradient: spy.Texture | None = None      # r32_float
    # The normal consistency (#52), when it is on.
    normals: NormalResources | None = None


@dataclass
class NormalResources:
    """The normal consistency's (#52): each splat's view normal (splat_normals.slang), the rendered normal
    sum w_i n_i and (it, sum w_i d_i) at each bucket's start (forward_depth.slang), and the loss's per-pixel
    (dL/dN, dL/dz / W) and (E / W, z, dot(dL/dN, N)) (losses/depth_normal.slang)."""
    splat_normals: spy.Tensor      # float4, max_splats
    image: spy.Texture             # rgba32_float
    checkpoints: spy.Tensor        # float4, max_buckets * TILE_AREA
    gradient: spy.Texture          # rgba32_float
    aux: spy.Texture               # rgba32_float


@dataclass
class LossResources:
    target_image: spy.Texture         # rgba8_unorm sRGB
    image_gradient: spy.Texture       # dL/dC
    ssim_m1: spy.Texture
    ssim_m2: spy.Texture
    ssim_m3: spy.Texture


@dataclass
class PpispResources:
    image: spy.Texture
    params: spy.Tensor             # one row per training view, then the parameter mean
    moments: spy.Tensor
    gradients: spy.Tensor          # sharded sums for the active view
    # The bilateral grid (#76), one element each when it is off.
    grid_cells: spy.Tensor | None = None       # one grid per view
    grid_accumulator: spy.Tensor | None = None # AdaGrad, per view
    grid_gradients: spy.Tensor | None = None   # sharded sums for the active view
    grid_step: spy.Tensor | None = None        # the active view's step, and its cells' weights


@dataclass
class DensificationResources:
    grad_mean_2d_mag: spy.Tensor
    visibility_count: spy.Tensor
    blend_weight: spy.Tensor
    scratch_arena: ScratchArena
    actions: spy.Tensor
    valid_mask: spy.Tensor
    pre_count: spy.Tensor
    post_count: spy.Tensor
    dispatch_args: spy.Tensor
    # View-relative size limit (#71): each splat's nearest camera distance (float bits) in this step and over
    # the densify window. One element each when the run does not track it.
    view_distance: spy.Tensor | None = None
    view_distance_window: spy.Tensor | None = None
    # The dead-splat test (#68): one word per splat each when the run uses them, else one word in all, so
    # they cost no memory when off. Float bits of the decayed peak blend weight, and the last rendered step.
    peak_weight: spy.Tensor | None = None
    last_rendered: spy.Tensor | None = None
    dead_count: spy.Tensor | None = None   # splats found dead on a tick: [weight, not rendered, not finite]
    # A recycling tick's counts (#69), engine.backend.densify.recycle.PLAN_*: 32 bytes in all. Its sort keys and
    # dead list use the idle sort buffers, so recycling costs no memory per splat.
    recycle_plan: spy.Tensor | None = None


@dataclass
class EtaResources:
    """Structure-aware multiview accumulators, double-buffered for slot permutations."""
    components: dict[str, spy.Tensor]
    n_total: spy.Tensor
    scratch_components: dict[str, spy.Tensor]
    scratch_n_total: spy.Tensor

    def kwargs(self) -> dict:
        kwargs = {f"eta_{name}": buffer.storage for name, buffer in self.components.items()}
        kwargs["eta_n_total"] = self.n_total.storage
        return kwargs

    def scatter_kwargs(self) -> dict:
        primary = {"n_total": self.n_total, **self.components}
        scratch = {"n_total": self.scratch_n_total, **self.scratch_components}
        kwargs = {f"eta_{name}_in": buffer.storage for name, buffer in primary.items()}
        kwargs.update(
            {f"eta_{name}_out": buffer.storage for name, buffer in scratch.items()})
        return kwargs

    def swap(self) -> None:
        self.n_total, self.scratch_n_total = self.scratch_n_total, self.n_total
        self.components, self.scratch_components = \
            self.scratch_components, self.components


@dataclass
class StructureSplitResources:
    split_factor_x: spy.Tensor
    split_factor_y: spy.Tensor
    split_factor_z: spy.Tensor
    children_sum: spy.Tensor        # requested tail growth, read back for the overflow warning


@dataclass
class MipResources:
    dispatch_args: spy.Tensor       # compute + tail-clear records
    previous_count: spy.Tensor      # [live count, clear end]


@dataclass
class SphericalHarmonicsResources:
    """SH rest coefficients (bands 1..degree), stored apart from Gaussian3D.

    Features are fp16 pairs (``feat_uints`` words per splat). Adam moments are
    ``moment_planes`` SoA planes of max_splats words each.
    """
    rest_floats: int
    feat_uints: int
    features_rest: spy.Tensor
    adam_rest: spy.Tensor
    moment_planes: int


@dataclass
class GaussianBuffers:
    """Every GPU resource of one pipeline. Training-only groups are None on the viewer."""
    max_splats: int
    max_sort_pairs: int
    width: int
    height: int
    num_tiles_x: int
    num_tiles_y: int
    primitive: PrimitiveStorage
    scan: ScanResources
    sort: SortResources
    raster: RasterResources
    sh: SphericalHarmonicsResources | None = None
    backward: BackwardResources | None = None
    gradients: GradientResources | None = None
    loss: LossResources | None = None
    ppisp: PpispResources | None = None
    warp: WarpResources | None = None
    adam: AdamResources | None = None
    densification: DensificationResources | None = None
    mip: MipResources | None = None
    eta: EtaResources | None = None
    structure: StructureSplitResources | None = None
    depth: DepthResources | None = None   # only with a depth loss

    @property
    def num_tiles(self) -> int:
        return self.num_tiles_x * self.num_tiles_y

    @property
    def sh_enabled(self) -> bool:
        return self.sh is not None


@dataclass
class _ShaderTypes:
    gaussian: object
    projected: object
    blend: object
    adam: object
    sh_moments: object
    gaussian_layout: StructLayout
    # The 8-bit SH-rest moments (#98): two coefficients per word.
    sh8: bool = False


def _reflect_types(module: spy.Module) -> _ShaderTypes:
    def need(name: str) -> object:
        slang_type = module.layout.find_type_by_name(name)
        if slang_type is None:
            raise RuntimeError(f"shader module does not expose type '{name}'")
        return slang_type

    gaussian = need("Gaussian3D")
    return _ShaderTypes(
        gaussian=gaussian,
        projected=need("Projected2DGaussian"),
        blend=need("BlendData"),
        adam=need("AdamState"),
        sh_moments=need("ShRestMoments"),
        sh8=module.layout.find_type_by_name("ShRestMomentPair") is not None,
        gaussian_layout=StructLayout.of(gaussian),
    )


@dataclass
class _Alloc:
    """Buffer/texture factory bound to the device and frame size.

    New device memory holds whatever was there before, and that differs from one process to the next, so a
    read before the first write made two runs with the same seed differ (#107). :meth:`complete` clears
    everything allocated here once, then writes the starting values given to :meth:`fill`.
    """
    device: spy.Device
    width: int
    height: int
    fixed_dtype: str = FIXED_POINT_INT64.buffer_dtype
    created: list = field(default_factory=list)
    starts: list = field(default_factory=list)

    def typed_buffer(self, label: str, dtype, *shape) -> spy.Tensor:
        tensor = _make_labeled_tensor(
            self.device, dtype, shape, label, _DEFAULT_BUFFER_USAGE)
        self.created.append(tensor.storage)
        return tensor

    def uint_buffer(self, label: str, *shape) -> spy.Tensor:
        return self.typed_buffer(label, "uint", *shape)

    def fixed_buffer(self, label: str, *shape) -> spy.Tensor:
        return self.typed_buffer(label, self.fixed_dtype, *shape)

    def indirect_buffer(self, label: str, records: int = 1) -> spy.Tensor:
        tensor = _make_labeled_tensor(
            self.device, "uint", (3 * records,), label,
            _DEFAULT_BUFFER_USAGE | spy.BufferUsage.indirect_argument)
        self.created.append(tensor.storage)
        return tensor

    def fill(self, tensor: spy.Tensor, values: np.ndarray) -> None:
        """Give ``tensor`` its starting ``values``, written after the clear."""
        self.starts.append((tensor.storage, np.ascontiguousarray(values)))

    def complete(self, commands) -> None:
        """Clear every buffer to zero, then write the starting values, in one batch on the GPU queue.

        Without ``commands`` (the old callers) only the starting values are written.
        """
        if commands is None:
            for buffer, values in self.starts:
                buffer.copy_from_numpy(values)
            return
        with commands.recording("clear_allocation"):
            encoder = commands.batch.encoder
            for buffer in self.created:
                encoder.clear_buffer(buffer)
            for buffer, values in self.starts:
                encoder.upload_buffer_data(buffer, 0, values)

    def tex(self, fmt: spy.Format, label: str,
            usage: spy.TextureUsage | None = None) -> spy.Texture:
        return self.device.create_texture(
            type=spy.TextureType.texture_2d,
            format=fmt,
            width=self.width,
            height=self.height,
            usage=usage if usage is not None else (
                spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access),
            label=label,
        )


def scratch_resource_bytes(types: _ShaderTypes, max_splats: int,
                           sh_rest_floats: int) -> int:
    """Largest whole-resource scatter: gaussians, main Adam, or SH features."""
    g_stride = int(types.gaussian.buffer_layout.reflection.stride)
    a_stride = int(types.adam.buffer_layout.reflection.stride)
    candidates = [max_splats * g_stride, max_splats * a_stride]
    if sh_rest_floats > 0:
        feat_uints = (sh_rest_floats + 1) // 2
        candidates.append(max_splats * feat_uints * 4)
    return max(candidates)


def _make_scratch_arena(allocator: _Alloc, nbytes: int, checkpoints: spy.Tensor) -> ScratchArena:
    """The arena, inside the raster checkpoints' buffer (#121)."""
    return ScratchArena(
        buffer=checkpoints, capacity_bytes=(nbytes + 3) // 4 * 4,
        copy_dispatch_args=allocator.indirect_buffer("densification.arena_copy_args"))


def _checkpoint_records(max_sort_pairs: int, num_tiles: int, arena_bytes: int) -> int:
    """uint2 records of the raster checkpoints, enough to hold the scratch arena too (``arena_bytes``, 0: none).

    They share one buffer (#121): the checkpoints live from a step's forward pass to its backward pass, the arena
    only inside a densification, a Morton reorder or a compaction, which run between steps."""
    return max(max_raster_buckets(max_sort_pairs, num_tiles) * TILE_AREA, ceil_div(arena_bytes, 8))


def _allocate_sort(allocator: _Alloc, capacity: int, name: str = "sort",
                   wide_capacity: int = 1) -> SortResources:
    """Sort buffers for ``capacity`` pairs; keys wider than 32 bits only for the first ``wide_capacity``.

    32-bit keys never touch keys_hi. The tile-pair sort's keys are 32 bits; only the Morton reorder sorts 64-bit
    keys, one per splat, so keys_hi needs a word per splat, not per pair (#100).
    """
    max_blocks = ceil_div(capacity, RADIX_PART_SIZE)
    high_words = max(1, min(wide_capacity, capacity))
    return SortResources(
        keys_lo=allocator.uint_buffer(f"{name}_keys_lo_a", capacity),
        keys_hi=allocator.uint_buffer(f"{name}_keys_hi_a", high_words),
        values=allocator.uint_buffer(f"{name}_values_a", capacity),
        keys_lo_alt=allocator.uint_buffer(f"{name}_keys_lo_b", capacity),
        keys_hi_alt=allocator.uint_buffer(f"{name}_keys_hi_b", high_words),
        values_alt=allocator.uint_buffer(f"{name}_values_b", capacity),
        global_hist=allocator.uint_buffer(f"{name}_global_hist", RADIX_GLOBAL_HIST_SIZE),
        pass_hist=allocator.uint_buffer(f"{name}_pass_hist", 256 * max_blocks),
        dispatch_args=allocator.indirect_buffer(f"{name}_dispatch_args"),
        stats=allocator.uint_buffer(f"{name}_stats", 2),
        capacity=capacity,
        wide_capacity=high_words,
    )


def _allocate_depth_order(allocator: _Alloc, max_splats: int) -> dict:
    """Front-to-back splat order and the depth-ordered pair offsets bin_emit writes at."""
    return {
        "depth_sort": _allocate_sort(allocator, max_splats, "depth_sort"),
        "depth_count": allocator.uint_buffer("depth_count", 1),
        "visible_stats": allocator.uint_buffer("visible_stats", 2),
        "tile_count_by_depth": allocator.uint_buffer("tile_count_by_depth", max_splats),
        "pair_offset_by_depth": allocator.uint_buffer("pair_offset_by_depth", max_splats),
    }


def _allocate_scan(allocator: _Alloc, max_splats: int, num_tiles: int, with_work: bool) -> ScanResources:
    # One scan runs over the splats, another over the tiles: a small model in a large picture has more tiles.
    num_l1_blocks = max(1, ceil_div(max(max_splats, num_tiles), SCAN_BLOCK_SIZE))
    num_l2_blocks = max(1, ceil_div(num_l1_blocks, SCAN_BLOCK_SIZE))
    return ScanResources(
        work=allocator.uint_buffer("scan.work", max_splats) if with_work else None,
        block_sums=allocator.uint_buffer("scan.block_sums", num_l1_blocks),
        block_sums_l2=allocator.uint_buffer("scan.block_sums_l2", num_l2_blocks),
        total=allocator.uint_buffer("scan.total", 1),
    )


def _all_clusters_visible(allocator: _Alloc, max_splats: int) -> spy.Tensor:
    """bin_count reads it every frame; all-ones until a cluster cull overwrites it."""
    max_clusters = ceil_div(max_splats, CLUSTER_SIZE)
    visible = allocator.uint_buffer("cluster_visible", max_clusters)
    allocator.fill(visible, np.ones(max_clusters, dtype=np.uint32))
    return visible


@dataclass
class WarpResources:
    """The calibration warp (#77)."""
    table: spy.Tensor              # per view, n x n displacements in milliradians (float2)
    sums: spy.Tensor               # the active view's Gauss-Newton sums per control point
    warped: spy.Texture            # the photo through the warp, which the loss reads (rgba16_float)


def _allocate_warp(allocator, view_count: int, grid: int) -> WarpResources:
    # 8 B per pixel for the warped photo, 8 B per control point and view (648 B at 9 x 9).
    return WarpResources(
        table=allocator.typed_buffer("warp.table", "float2", view_count * grid * grid),
        sums=allocator.fixed_buffer("warp.sums", WARP_SHARDS * grid * grid * WARP_SUMS),
        warped=allocator.tex(spy.Format.rgba16_float, "warp.warped"),
    )


def allocate_warp(device: spy.Device, session, width: int, height: int, view_count: int,
                  grid: int) -> WarpResources:
    """Calibration warp resources of their own, for aligning held-out photos in the evaluation (#77); the
    fixed-point sums take the format of ``session``, the kernels' own."""
    allocator = _Alloc(device, width, height, fixed_point_format(session).buffer_dtype)
    return _allocate_warp(allocator, view_count, grid)


def _tile_grid(width: int, height: int) -> tuple[int, int]:
    return ceil_div(width, TILE_WIDTH), ceil_div(height, TILE_HEIGHT)


def allocate(
    device: spy.Device,
    shared_data_module: spy.Module,
    max_splats: int,
    width: int,
    height: int,
    max_sort_pairs: int = DEFAULT_MAX_SORT_PAIRS,
    sh_rest_floats: int = 0,
    structure_aware: bool = False,
    _allocator=None,
    *,
    ppisp_view_count: int = 0,
    ppisp_grid: bool = False,
    warp_view_count: int = 0,
    warp_grid: int = 9,
    view_size: bool = False,
    peak_weight: bool = False,
    last_rendered: bool = False,
    geometry_gradients: bool = True,
    depth_gradients: bool = False,
    depth_distortion: bool = False,
    depth_normals: bool = False,
    commands=None,
) -> GaussianBuffers:
    """Allocate everything forward, backward, Adam and densification use.

    ``commands``: the pipeline's CommandRecorder, which clears every new buffer (see :class:`_Alloc`).

    ``geometry_gradients``: the ten 3D gradient buffers at full size (80 B per splat with int64 accumulators),
    for the split chain (``--fused-step off`` or the per-pixel backward); one element each for the
    fused step.

    ``view_size``: keep each splat's nearest camera distance for the view-relative size limit (8 B per splat).

    ``depth_gradients``: a depth loss is on (#52): the depth seed per splat and three images.
    ``depth_distortion``: also the distortion's two images and checkpoints (#52).
    ``depth_normals``: also the normal consistency's (#52): three seeds and a normal per splat, three images and
    checkpoints.
    """
    types = _reflect_types(shared_data_module)
    fixed_dtype = fixed_point_format(shared_data_module or device).buffer_dtype
    allocator = _allocator if _allocator is not None else _Alloc(device, width, height, fixed_dtype)
    num_tiles_x, num_tiles_y = _tile_grid(width, height)
    num_tiles = num_tiles_x * num_tiles_y
    max_buckets = max_raster_buckets(max_sort_pairs, num_tiles)

    primitive_values = allocator.typed_buffer("primitive.values", types.gaussian, max_splats)
    active_count = allocator.uint_buffer("primitive.active_count", 1)
    projected_2d = allocator.typed_buffer("projected_2d", types.projected, max_splats)
    blend_data = allocator.typed_buffer("blend_data", types.blend, max_splats)
    tile_count = allocator.uint_buffer("tile_count_per_gaussian", max_splats)
    depth_order = _allocate_depth_order(allocator, max_splats)
    sort = _allocate_sort(allocator, max_sort_pairs, wide_capacity=max_splats)  # Morton: a 64-bit key per splat
    tile_start = allocator.uint_buffer("tile_start", num_tiles)
    tile_end = allocator.uint_buffer("tile_end", num_tiles)
    bucket_count = allocator.uint_buffer("bucket_count", num_tiles)
    bucket_offsets = allocator.uint_buffer("bucket_offsets", num_tiles)
    bucket_offset_total = allocator.uint_buffer("bucket_offset_total", 1)
    arena_bytes = scratch_resource_bytes(types, max_splats, sh_rest_floats)
    raster_checkpoints = allocator.typed_buffer("raster_checkpoints", "uint2", _checkpoint_records(
        max_sort_pairs, num_tiles, arena_bytes))
    backward = BackwardResources(
        live_bucket_count=allocator.uint_buffer("live_bucket_count", num_tiles),
        live_bucket_offsets=allocator.uint_buffer("live_bucket_offsets", num_tiles),
        live_bucket_total=allocator.uint_buffer("live_bucket_total", 1),
        live_buckets=allocator.typed_buffer("live_buckets", "uint2", 1 + max_buckets),  # [0]: their number
        dispatch_args=allocator.indirect_buffer("bucket_dispatch_args"),
    )
    output_image = allocator.tex(spy.Format.rgba32_float, "output_image")
    gaussian_count_per_pixel = allocator.tex(spy.Format.r32_uint, "gaussian_count_per_pixel")

    loss = LossResources(
        target_image=allocator.tex(spy.Format.rgba8_unorm, "target_image"),
        image_gradient=allocator.tex(spy.Format.rgba32_float, "dL_dC"),
        ssim_m1=allocator.tex(spy.Format.rgba32_float, "ssim_m1"),
        ssim_m2=allocator.tex(spy.Format.rgba32_float, "ssim_m2"),
        ssim_m3=allocator.tex(spy.Format.rgba32_float, "ssim_m3"),
    )
    ppisp = None
    if ppisp_view_count:
        ppisp = PpispResources(
            image=allocator.tex(spy.Format.rgba32_float, "ppisp_image"),
            # One row per view, then the running mean and the anchor.
            params=allocator.typed_buffer("ppisp.params", "float", (ppisp_view_count + 2) * PPISP_PARAMS),
            moments=allocator.typed_buffer("ppisp.moments", "float", ppisp_view_count * PPISP_PARAMS * 2),
            gradients=allocator.fixed_buffer("ppisp.gradients", PPISP_GRADIENT_SHARDS * PPISP_PARAMS),
        )
        # 147 KiB per view for the bilateral grid (#76): its cells and AdaGrad's accumulator.
        grid_values = ppisp_view_count * PPISP_GRID_CELLS * PPISP_GRID_CHANNELS if ppisp_grid else 1
        ppisp.grid_cells = allocator.typed_buffer("ppisp.grid_cells", "float", grid_values)
        ppisp.grid_accumulator = allocator.typed_buffer("ppisp.grid_accumulator", "float", grid_values)
        ppisp.grid_gradients = allocator.fixed_buffer(
            "ppisp.grid_gradients", PPISP_GRID_SHARDS * PPISP_GRID_CELLS * PPISP_GRID_SUMS if ppisp_grid else 1)
        ppisp.grid_step = allocator.typed_buffer(
            "ppisp.grid_step", "float", PPISP_GRID_CELLS * PPISP_GRID_SUMS if ppisp_grid else 1)
    warp = _allocate_warp(allocator, warp_view_count, warp_grid) if warp_view_count else None
    grad_params = {name: allocator.fixed_buffer(
                       f"grad_buffers[{name}]",
                       max_splats if geometry_gradients or name not in GRAD_GEOMETRY_COMPONENTS else 1)
                   for name in GRAD_SCALAR_COMPONENTS}
    seed_names = GRAD_2D_SEED_COMPONENTS + (("depth",) if depth_gradients else ())
    grad_seeds = {name: allocator.fixed_buffer(f"grad_2d_seed_buffers[{name}]", max_splats)
                  for name in seed_names}
    if depth_gradients and depth_normals:  # x y z in one buffer: Metal binds at most 31 per kernel (#151)
        grad_seeds["normal"] = allocator.fixed_buffer("grad_2d_seed_buffers[normal]", 3 * max_splats)
    depth = None
    if depth_gradients:
        depth = DepthResources(
            image=allocator.tex(spy.Format.rg32_float, "depth_image"),
            median_slot=allocator.tex(spy.Format.r32_uint, "median_slot"),
            gradient=allocator.tex(spy.Format.r32_float, "dL_dM"))
        if depth_distortion:
            depth.distortion_image = allocator.tex(spy.Format.rg32_float, "distortion_image")
            depth.distortion_checkpoints = allocator.typed_buffer(
                "distortion_checkpoints", "float2", max_buckets * TILE_AREA)
            depth.distortion_gradient = allocator.tex(spy.Format.r32_float, "dL_dDist")
        if depth_normals:
            depth.normals = NormalResources(
                splat_normals=allocator.typed_buffer("splat_normals", "float4", max_splats),
                image=allocator.tex(spy.Format.rgba32_float, "normal_image"),
                checkpoints=allocator.typed_buffer("normal_checkpoints", "float4", max_buckets * TILE_AREA),
                gradient=allocator.tex(spy.Format.rgba32_float, "normal_grad"),
                aux=allocator.tex(spy.Format.rgba32_float, "normal_aux"))
    adam_state = allocator.typed_buffer("adam.state", types.adam, max_splats)

    grad_mean_2d_mag = allocator.fixed_buffer("densification.grad_mean_2d_mag", max_splats)
    visibility_count = allocator.uint_buffer("densification.visibility_count", max_splats)
    blend_weight = allocator.fixed_buffer("densification.blend_weight", max_splats)
    gradients = GradientResources(
        params=grad_params, seeds=grad_seeds,
        screen_x=allocator.fixed_buffer("grad_2d_x_iter", max_splats),
        screen_y=allocator.fixed_buffer("grad_2d_y_iter", max_splats),
    )
    filter_3d = allocator.typed_buffer("primitive.filter_3d", "float", max_splats)
    primitive = PrimitiveStorage(primitive_values, active_count, filter_3d, types.gaussian_layout)

    scratch_arena = _make_scratch_arena(allocator, arena_bytes, raster_checkpoints)
    actions = allocator.uint_buffer("densification.actions", max_splats)
    valid_mask = allocator.uint_buffer("densification.valid_mask", max_splats)
    scan = _allocate_scan(allocator, max_splats, num_tiles, with_work=True)
    view_slots = max_splats if view_size else 1
    view_distance = allocator.uint_buffer("densification.view_distance", view_slots)
    # Filled with VIEW_DISTANCE_UNSEEN on the GPU by DensifyStatistics.reset_view_distances.
    view_distance_window = allocator.uint_buffer("densification.view_distance_window", view_slots)
    densification = DensificationResources(
        grad_mean_2d_mag=grad_mean_2d_mag,
        visibility_count=visibility_count,
        blend_weight=blend_weight,
        scratch_arena=scratch_arena,
        actions=actions,
        valid_mask=valid_mask,
        pre_count=allocator.uint_buffer("densification.pre_count", 1),
        post_count=allocator.uint_buffer("densification.post_count", 1),
        dispatch_args=allocator.indirect_buffer("densification.dispatch_args"),
        view_distance=view_distance,
        view_distance_window=view_distance_window,
        peak_weight=allocator.uint_buffer("densification.peak_weight", max_splats if peak_weight else 1),
        last_rendered=allocator.uint_buffer(
            "densification.last_rendered", max_splats if last_rendered else 1),
        dead_count=allocator.uint_buffer("densification.dead_count", DEAD_RULES),
        recycle_plan=allocator.uint_buffer("densification.recycle_plan", RECYCLE_PLAN_WORDS),
    )
    adam = AdamResources(adam_state, allocator.indirect_buffer("adam_dispatch_args"))
    mip = MipResources(
        dispatch_args=allocator.indirect_buffer("mip_filter_dispatch_args", records=2),
        previous_count=allocator.uint_buffer("mip_filter_previous_count", 2),
    )
    # The first recomputation clears the whole dead tail; later ones only the slots that died.
    allocator.fill(mip.previous_count, np.array([max_splats, max_splats], dtype=np.uint32))

    eta = structure = None
    if structure_aware:
        eta = EtaResources(
            components={name: allocator.uint_buffer(f"eta.components[{name}]", max_splats)
                        for name in ETA_ACCUM_COMPONENTS},
            n_total=allocator.uint_buffer("eta.n_total", max_splats),
            scratch_components={
                name: allocator.uint_buffer(f"eta.scratch_components[{name}]", max_splats)
                for name in ETA_ACCUM_COMPONENTS},
            scratch_n_total=allocator.uint_buffer("eta.scratch_n_total", max_splats),
        )
        structure = StructureSplitResources(
            split_factor_x=allocator.uint_buffer("split_factor_x", max_splats),
            split_factor_y=allocator.uint_buffer("split_factor_y", max_splats),
            split_factor_z=allocator.uint_buffer("split_factor_z", max_splats),
            children_sum=allocator.uint_buffer("densify_children_sum", 1),
        )

    sh = None
    if sh_rest_floats > 0:
        feat_uints = (sh_rest_floats + 1) // 2
        # restMomentPlanes in adam_precision.slang.
        moment_planes = ((sh_rest_floats + 1) // 2 if types.sh8
                         else sh_rest_floats * int(types.sh_moments.buffer_layout.reflection.stride) // 4)
        sh = SphericalHarmonicsResources(
            rest_floats=sh_rest_floats,
            feat_uints=feat_uints,
            features_rest=allocator.uint_buffer("sh.features_rest", max_splats * feat_uints),
            # fp32, bf16-pair or 8-bit (#98) moments: fp16 underflows the tiny SH v = g^2.
            adam_rest=allocator.uint_buffer("sh.adam_rest", max_splats * moment_planes),
            moment_planes=moment_planes,
        )

    max_clusters = ceil_div(max_splats, CLUSTER_SIZE)
    raster = RasterResources(
        projected_2d=projected_2d,
        blend_data=blend_data,
        tile_count_per_gaussian=tile_count,
        **depth_order,
        tile_start=tile_start,
        tile_end=tile_end,
        bucket_count=bucket_count,
        bucket_offsets=bucket_offsets,
        bucket_offset_total=bucket_offset_total,
        raster_checkpoints=raster_checkpoints,
        output_image=output_image,
        gaussian_count_per_pixel=gaussian_count_per_pixel,
        cluster_aabb_min=allocator.typed_buffer("cluster_aabb_min", "float4", max_clusters),
        cluster_aabb_max=allocator.typed_buffer("cluster_aabb_max", "float4", max_clusters),
        cluster_visible=_all_clusters_visible(allocator, max_splats),
    )

    allocator.fill(active_count, np.zeros(1, dtype=np.uint32))
    allocator.fill(sort.stats, np.zeros(2, dtype=np.uint32))
    allocator.fill(raster.depth_sort.stats, np.zeros(2, dtype=np.uint32))
    allocator.fill(raster.visible_stats, np.zeros(2, dtype=np.uint32))
    allocator.complete(commands)

    return GaussianBuffers(
        max_splats=max_splats, max_sort_pairs=max_sort_pairs, width=width, height=height,
        num_tiles_x=num_tiles_x, num_tiles_y=num_tiles_y,
        primitive=primitive, scan=scan, sort=sort, raster=raster, sh=sh,
        backward=backward, gradients=gradients, loss=loss, adam=adam,
        densification=densification, mip=mip, eta=eta, structure=structure,
        ppisp=ppisp, warp=warp, depth=depth,
    )


def allocate_viewer(
    device: spy.Device,
    shared_data_module: spy.Module,
    max_splats: int,
    width: int,
    height: int,
    max_sort_pairs: int = DEFAULT_MAX_SORT_PAIRS,
    sh_rest_floats: int = 0,
    _allocator=None,
    commands=None,
) -> GaussianBuffers:
    """Allocate only what the forward pass reads (several GB less than :func:`allocate`)."""
    types = _reflect_types(shared_data_module)
    allocator = _allocator if _allocator is not None else _Alloc(device, width, height)
    num_tiles_x, num_tiles_y = _tile_grid(width, height)
    num_tiles = num_tiles_x * num_tiles_y
    max_buckets = max_raster_buckets(max_sort_pairs, num_tiles)

    primitive_values = allocator.typed_buffer("primitive.values", types.gaussian, max_splats)
    active_count = allocator.uint_buffer("primitive.active_count", 1)
    # Never computed here (mip is off in the viewer), but bin_count binds it.
    filter_3d = allocator.typed_buffer("primitive.filter_3d", "float", max_splats)
    primitive = PrimitiveStorage(primitive_values, active_count, filter_3d, types.gaussian_layout)

    projected_2d = allocator.typed_buffer("projected_2d", types.projected, max_splats)
    blend_data = allocator.typed_buffer("blend_data", types.blend, max_splats)
    tile_count = allocator.uint_buffer("tile_count_per_gaussian", max_splats)
    depth_order = _allocate_depth_order(allocator, max_splats)
    sort = _allocate_sort(allocator, max_sort_pairs)  # No Morton reorder in the viewer: 32-bit keys only
    tile_start = allocator.uint_buffer("tile_start", num_tiles)
    tile_end = allocator.uint_buffer("tile_end", num_tiles)
    bucket_count = allocator.uint_buffer("bucket_count", num_tiles)
    bucket_offsets = allocator.uint_buffer("bucket_offsets", num_tiles)
    bucket_offset_total = allocator.uint_buffer("bucket_offset_total", 1)
    raster_checkpoints = allocator.typed_buffer(
        "raster_checkpoints", "uint2", max_buckets * TILE_AREA)
    output_image = allocator.tex(spy.Format.rgba32_float, "output_image")
    gaussian_count_per_pixel = allocator.tex(spy.Format.r32_uint, "gaussian_count_per_pixel")
    scan = _allocate_scan(allocator, max_splats, num_tiles, with_work=False)
    raster = RasterResources(
        projected_2d=projected_2d,
        blend_data=blend_data,
        tile_count_per_gaussian=tile_count,
        **depth_order,
        tile_start=tile_start,
        tile_end=tile_end,
        bucket_count=bucket_count,
        bucket_offsets=bucket_offsets,
        bucket_offset_total=bucket_offset_total,
        raster_checkpoints=raster_checkpoints,
        output_image=output_image,
        gaussian_count_per_pixel=gaussian_count_per_pixel,
        cluster_visible=_all_clusters_visible(allocator, max_splats),
    )

    sh = None
    if sh_rest_floats > 0:
        feat_uints = (sh_rest_floats + 1) // 2
        sh = SphericalHarmonicsResources(
            rest_floats=sh_rest_floats,
            feat_uints=feat_uints,
            features_rest=allocator.uint_buffer("sh.features_rest", max_splats * feat_uints),
            adam_rest=allocator.uint_buffer("sh.adam_rest", 1),
            moment_planes=0,
        )

    allocator.fill(active_count, np.zeros(1, dtype=np.uint32))
    allocator.fill(sort.stats, np.zeros(2, dtype=np.uint32))
    allocator.fill(raster.depth_sort.stats, np.zeros(2, dtype=np.uint32))
    allocator.fill(raster.visible_stats, np.zeros(2, dtype=np.uint32))
    allocator.complete(commands)

    return GaussianBuffers(
        max_splats=max_splats, max_sort_pairs=max_sort_pairs, width=width, height=height,
        num_tiles_x=num_tiles_x, num_tiles_y=num_tiles_y,
        primitive=primitive, scan=scan, sort=sort, raster=raster, sh=sh,
    )


def pair_buffer_bytes(max_sort_pairs: int, num_tiles: int, max_splats: int) -> int:
    """Bytes of the buffers sized by the pair capacity: the sort's ping-pong halves and pass histogram, the
    raster checkpoints and the live bucket list. The sort's 64-bit key words are one per splat, not per pair."""
    max_buckets = max_raster_buckets(max_sort_pairs, num_tiles)
    sort_words = 4 * max_sort_pairs + 256 * ceil_div(max_sort_pairs, RADIX_PART_SIZE)
    return 4 * sort_words + 8 * max_buckets * TILE_AREA + 8 * max_buckets


def grow_pair_buffers(device: spy.Device, shared_data_module: spy.Module, b: GaussianBuffers,
                      max_sort_pairs: int, commands=None) -> None:
    """Give a training pipeline's pair buffers room for ``max_sort_pairs`` pairs, in place (#120).

    Every pass reads these buffers from the resource objects when it is recorded, so replacing the tensors inside
    the objects is enough. Their contents do not outlive a step, except the sort's statistics, which are kept.
    Call it with the GPU idle: the old buffers are released here. ``commands`` clears the new ones (#107)."""
    if max_sort_pairs <= b.max_sort_pairs:
        return
    fixed_dtype = fixed_point_format(shared_data_module or device).buffer_dtype
    allocator = _Alloc(device, b.width, b.height, fixed_dtype)
    old = b.sort
    new = _allocate_sort(allocator, max_sort_pairs, wide_capacity=b.max_splats)
    allocator.fill(new.stats, old.stats.storage.to_numpy())
    max_buckets = max_raster_buckets(max_sort_pairs, b.num_tiles)
    arena = b.densification.scratch_arena if b.densification is not None else None
    checkpoints = allocator.typed_buffer("raster_checkpoints", "uint2", _checkpoint_records(
        max_sort_pairs, b.num_tiles, arena.capacity_bytes if arena is not None else 0))
    live_buckets = (allocator.typed_buffer("live_buckets", "uint2", 1 + max_buckets)
                    if b.backward is not None else None)
    allocator.complete(commands)
    for resource in fields(SortResources):
        setattr(old, resource.name, getattr(new, resource.name))
    b.raster.raster_checkpoints = checkpoints
    if arena is not None:
        arena.buffer = checkpoints
    if live_buckets is not None:
        b.backward.live_buckets = live_buckets
    b.max_sort_pairs = max_sort_pairs


class _AllocationCounter:
    """Runs the real allocation recipe, counting bytes instead of allocating."""

    def __init__(self, width: int, height: int,
                 fixed_dtype: str = FIXED_POINT_INT64.buffer_dtype) -> None:
        self.pixels = width * height
        self.fixed_dtype = fixed_dtype
        self.total = 0
        self.largest: tuple[str, int] = ("", 0)

    def typed_buffer(self, label, dtype, *shape):
        from types import SimpleNamespace
        stride = ({"uint": 4, "int": 4, "float": 4, "int64_t": 8, "uint2": 8, "float2": 8, "float4": 16}[dtype]
                  if isinstance(dtype, str)
                  else int(dtype.buffer_layout.reflection.stride))
        size = int(np.prod(shape)) * stride
        self.total += size
        if size > self.largest[1]:
            self.largest = (str(label), size)
        return SimpleNamespace(storage=SimpleNamespace(size=size, copy_from_numpy=lambda _data: None))

    def uint_buffer(self, label, *shape):
        return self.typed_buffer(label, "uint", *shape)

    def fixed_buffer(self, label, *shape):
        return self.typed_buffer(label, self.fixed_dtype, *shape)

    def indirect_buffer(self, label, records=1):
        return self.uint_buffer(label, 3 * records)

    def fill(self, tensor, values):
        pass

    def complete(self, commands):
        pass

    def tex(self, fmt, label, usage=None):
        self.total += self.pixels * {
            spy.Format.rgba32_float: 16,
            spy.Format.rgba8_unorm: 4,
            spy.Format.rgba16_float: 8,
            spy.Format.rg32_float: 8,
            spy.Format.r32_uint: 4,
            spy.Format.r32_float: 4,
        }[fmt]


def _count_allocation(shared_data_module, viewer_only: bool, sizes: dict) -> _AllocationCounter:
    fixed_dtype = fixed_point_format(shared_data_module).buffer_dtype
    counter = _AllocationCounter(sizes["width"], sizes["height"], fixed_dtype)
    allocator = allocate_viewer if viewer_only else allocate
    allocator(device=None, shared_data_module=shared_data_module,
              _allocator=counter, **sizes)
    return counter


def estimate_allocation_bytes(shared_data_module, *, viewer_only=False, **sizes) -> int:
    """Base buffer/texture bytes; excludes sampler resources and driver overhead."""
    return _count_allocation(shared_data_module, viewer_only, sizes).total


def estimate_largest_buffer(shared_data_module, *, viewer_only=False, **sizes) -> tuple[str, int]:
    """The label and bytes of the largest single buffer the same recipe allocates."""
    return _count_allocation(shared_data_module, viewer_only, sizes).largest
