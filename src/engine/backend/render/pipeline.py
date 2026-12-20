# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The training pipeline: composes the GPU components and records one training step."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import slangpy as spy

from engine.backend.compute.algorithms import PrefixScan, RadixSort
from engine.backend.compute.device import SHADERS_DIR
from engine.backend.compute.gpu import CommandRecorder, GpuRuntime
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.densify.morton import MortonReorder
from engine.backend.densify.opacity import OpacityReset
from engine.backend.densify.peak import PeakTracker
from engine.backend.densify.removal import RemovalPruner
from engine.backend.densify.simple_densifier import SimpleDensifier
from engine.backend.densify.statistics import DensifyStatistics
from engine.backend.densify.structure_densifier import StructureDensifier
from engine.backend.memory import buffers
from engine.backend.memory.arena import ArenaCommitter
from engine.backend.memory.primitive_io import PrimitiveIO, gaussian_records
from engine.backend.optimize.adam import AdamOptimizer
from engine.backend.optimize.colour_stats import colour_gradient_statistics
from engine.backend.optimize.regularization import Regularizer
from engine.backend.render.backward import RasterBackward
from engine.backend.render.calibration_warp import CalibrationWarp
from engine.backend.render.losses import DepthLoss, ImageLoss
from engine.backend.render.mip_filter import MipFilter
from engine.backend.render.ppisp import Ppisp
from engine.backend.render.rasterizer import Rasterizer
from engine.backend.render.stbn_mask import StbnMask
from engine.backend.render.targets import TargetImages
from engine.common.limits import MAX_SORT_PAIRS
from engine.common.sh import sh_degree_from_rest_floats, sh_rest_coeffs
from engine.config.config import (
    AdamLRs,
    AppearanceConfig,
    DeadSplatConfig,
    IspConfig,
    IterationContextualVariables,
    LossConfig,
    MeanNoiseConfig,
    RasterConfig,
    RegularizationConfig,
    StbnConfig,
    ViewSizeConfig,
    WarpConfig,
    tracking_buffers,
)
from engine.config.config_types import DensificationMode
from engine.data.dataset import Camera


def _module_for_reflection(device: spy.Device,
                           session: spy.SlangSession | None = None) -> spy.Module:
    """The shared-layout module whose struct types size the buffers (bf16 Adam changes them)."""
    session = device.slang_session if session is None else session
    return spy.Module(session.load_module(str(SHADERS_DIR / "common" / "types.slang")))


def default_sort_pairs(max_splats: int, viewer_only: bool = False) -> int:
    """Sort-pair capacity for ``max_splats``; pairs past it are dropped (and counted)."""
    if viewer_only:
        return min(12_000_000, max(2_000_000, max_splats * 6))
    # A splat may overlap many tiles even when the population fits its growth budget; the sort never takes more
    # than MAX_SORT_PAIRS, so a larger buffer would only hold pairs it drops (#99).
    return min(MAX_SORT_PAIRS, max(buffers.DEFAULT_MAX_SORT_PAIRS, max_splats * 6))


SORT_STATS_RING = 16  # steps of sort statistics kept readable on the host (more than the queue depth)
PAIR_GROW_AT = 0.9   # grow once a view needed this share of the pair capacity
PAIR_GROWTH = 1.25   # to this much more than the most pairs a view needed


def next_sort_pairs(peak: int, capacity: int, *, num_tiles: int, max_splats: int,
                    headroom_bytes: int | None) -> int:
    """The pair capacity for the steps to come (#120): unchanged while the most pairs any view needed stay under
    90 % of it, else 1.25 times that peak, at most ``MAX_SORT_PAIRS`` and at most what ``headroom_bytes`` of free
    graphics memory hold (None: not known, no limit)."""
    if peak <= PAIR_GROW_AT * capacity:
        return capacity
    want = min(MAX_SORT_PAIRS, math.ceil(peak * PAIR_GROWTH))
    if headroom_bytes is not None:
        base = buffers.pair_buffer_bytes(capacity, num_tiles, max_splats)
        while want > capacity and buffers.pair_buffer_bytes(want, num_tiles, max_splats) - base > headroom_bytes:
            want = capacity + (want - capacity) // 2
    return max(capacity, want)


def _pipeline_sizes(max_splats: int, width: int, height: int, sh_degree: int, structure_aware: bool,
                    viewer_only: bool, max_sort_pairs: int | None, ppisp_view_count: int,
                    tracking: dict | None = None) -> dict:
    sizes = {"max_splats": max_splats, "width": width, "height": height,
             "max_sort_pairs": max_sort_pairs or default_sort_pairs(max_splats, viewer_only),
             "sh_rest_floats": sh_rest_coeffs(sh_degree) * 3}
    if not viewer_only:
        sizes["structure_aware"] = structure_aware
        sizes["ppisp_view_count"] = ppisp_view_count
        sizes.update(tracking or {})
    return sizes


def estimate_pipeline_bytes(module: spy.Module, *, max_splats: int, width: int,
                            height: int, sh_degree: int, structure_aware: bool = False,
                            viewer_only: bool = False, max_sort_pairs: int | None = None,
                            ppisp_view_count: int = 0, tracking: dict | None = None) -> int:
    """Base GPU bytes a pipeline of this shape allocates (no GPU work).

    ``tracking`` names the per-splat tracking buffers the run uses (``config.tracking_buffers``)."""
    sizes = _pipeline_sizes(max_splats, width, height, sh_degree, structure_aware, viewer_only,
                            max_sort_pairs, ppisp_view_count, tracking)
    return buffers.estimate_allocation_bytes(module, viewer_only=viewer_only, **sizes)


def estimate_pipeline_largest_buffer(module: spy.Module, *, max_splats: int, width: int,
                                     height: int, sh_degree: int, structure_aware: bool = False,
                                     viewer_only: bool = False, max_sort_pairs: int | None = None,
                                     ppisp_view_count: int = 0,
                                     tracking: dict | None = None) -> tuple[str, int]:
    """The label and bytes of the largest single buffer a pipeline of this shape allocates."""
    sizes = _pipeline_sizes(max_splats, width, height, sh_degree, structure_aware, viewer_only,
                            max_sort_pairs, ppisp_view_count, tracking)
    return buffers.estimate_largest_buffer(module, viewer_only=viewer_only, **sizes)


class TrainingPipeline:
    """Owns the GPU resources and components of one scene at one resolution.

    ``viewer_only`` builds just the forward path, for the live viewer. ``slang_session``
    carries the shader specialization (default: the device's own).
    """

    def __init__(
        self,
        device: spy.Device,
        width: int,
        height: int,
        max_splats: int = 500_000,
        max_sort_pairs: int | None = None,
        gpu_lock: contextlib.AbstractContextManager | None = None,
        raster_config: RasterConfig | None = None,
        loss_config: LossConfig | None = None,
        regularization_config: RegularizationConfig | None = None,
        appearance_config: AppearanceConfig | None = None,
        stbn_config: StbnConfig | None = None,
        viewer_only: bool = False,
        initial_state: dict | None = None,
        use_persplat_backward: bool = True,
        use_flat_bucket_backward: bool = True,
        densify_mode: DensificationMode = DensificationMode.SIMPLE,
        slang_session: spy.SlangSession | None = None,
        ppisp_views: Sequence[int] = (),
        ppisp_config: IspConfig | None = None,
        warp_views: Sequence[int] = (),
        warp_config: WarpConfig | None = None,
        view_size_config: ViewSizeConfig | None = None,
        dead_splats: DeadSplatConfig | None = None,
        peak_half_life: float = 1.0,
        mean_noise: MeanNoiseConfig | None = None,
        fused_step: bool = False,
        view_pixels: float | None = None,
    ) -> None:
        self.device = device
        self.slang_session = device.slang_session if slang_session is None else slang_session
        self.gpu_lock = gpu_lock if gpu_lock is not None else contextlib.nullcontext()
        self.runtime = GpuRuntime(device, self.gpu_lock)
        self.commands = CommandRecorder(self.runtime)
        self.kernels = KernelLibrary(device, self.slang_session)
        self.width = width
        self.height = height
        self.max_splats = max_splats
        self.max_sort_pairs = max_sort_pairs or default_sort_pairs(max_splats, viewer_only)
        self.viewer_only = viewer_only
        self.shared_data_module = _module_for_reflection(device, self.slang_session)

        if raster_config is None and initial_state and "mip_kernel_size" in initial_state:
            raster_config = RasterConfig(mip_enabled=True, kernel_size=initial_state["mip_kernel_size"])
        raster_config = raster_config or RasterConfig()
        if viewer_only and raster_config.cluster_cull:
            raster_config = replace(raster_config, cluster_cull=False)
        self.raster_config = raster_config
        self.loss_config = loss_config or LossConfig()
        self.regularization_config = regularization_config or RegularizationConfig()
        # The view-relative size limit (#71); the viewer renders and never tracks it.
        self.view_size_config = ViewSizeConfig() if viewer_only else (view_size_config or ViewSizeConfig())
        # Debug (--colour-grad-stats): Adam steps whose colour gradients are read back first.
        self.colour_grad_stats_at: frozenset[int] = frozenset()
        self.colour_grad_stats: tuple[int, dict] | None = None
        rest = (initial_state or {}).get("features_rest")
        if appearance_config is None and rest is not None and "active_sh_degree" in initial_state:
            appearance_config = AppearanceConfig(sh_degree=sh_degree_from_rest_floats(rest.shape[1]))
        self.appearance_config = appearance_config or AppearanceConfig()
        self.stbn_config = stbn_config or StbnConfig()
        self.use_persplat_backward = use_persplat_backward
        self.use_flat_bucket_backward = use_flat_bucket_backward
        # The fused per-splat step (#94) needs the per-splat backward's summed seeds; else the split chain.
        self.fused_step = bool(fused_step) and use_persplat_backward and not viewer_only
        self._sort_stats_ring = None  # host-readable copies of the pair sort's statistics, one per step (#120)
        self.steps_recorded = 0
        self._sh_rest_floats = sh_rest_coeffs(self.appearance_config.sh_degree) * 3
        self._structure_aware = densify_mode == DensificationMode.STRUCTURE_AWARE
        self._ppisp_views = () if viewer_only else tuple(ppisp_views)
        self._ppisp_config = ppisp_config or IspConfig()
        # The calibration warp (#77) of each training view.
        self._warp_config = warp_config or WarpConfig()
        self._warp_views = () if viewer_only or not self._warp_config.enabled else tuple(warp_views)
        self.dead_splats = dead_splats or DeadSplatConfig()
        # Exploration noise on faint splats (#72); the viewer never trains.
        self.mean_noise = MeanNoiseConfig() if viewer_only else (mean_noise or MeanNoiseConfig())
        # The optional per-splat buffers (#68, #70, #71, #72), at full size only when the run uses them.
        self._tracking = tracking_buffers(self.dead_splats, self.regularization_config.opacity_weight,
                                          self.view_size_config, self.mean_noise,
                                          depth_loss=self.loss_config.depth_points_weight > 0.0,
                                          depth_distortion=self.loss_config.depth_distortion_weight > 0.0,
                                          depth_normals=self.loss_config.normal_consistency_weight > 0.0)
        self._peak_half_life = peak_half_life
        # Views of several sizes (#53): thresholds over many views use the mean view's pixels.
        self._view_pixels = float(width * height) if view_pixels is None else float(view_pixels)

        self._loss_target: spy.Texture | None = None
        self.stbn = (StbnMask.disabled(device) if viewer_only
                     else StbnMask.for_config(device, self.stbn_config))
        self.buffers = self._allocate()
        self._build_components()

        # Render state of the last training step; renders outside one inherit it.
        self.active_sh_degree = 0
        self.extinction_hardness = 1.0

        if initial_state is not None:
            self.load_snapshot(**initial_state)
            if not self.viewer_only:
                self.optimizer.zero_grad()
                self.densify_stats.clear()
        elif self.ppisp is not None:
            self.ppisp.reset()
        if self.structure_densifier is not None:
            self.structure_densifier.clear_scores()

    def _allocation_sizes(self) -> dict:
        sizes = dict(max_splats=self.max_splats, width=self.width, height=self.height,
                     max_sort_pairs=self.max_sort_pairs, sh_rest_floats=self._sh_rest_floats)
        if not self.viewer_only:
            sizes["structure_aware"] = self._structure_aware
            sizes["geometry_gradients"] = not self.fused_step
            sizes["ppisp_view_count"] = len(self._ppisp_views)
            sizes["ppisp_grid"] = self._ppisp_config.grid
            sizes["warp_view_count"] = len(self._warp_views)
            sizes["warp_grid"] = self._warp_config.grid
            sizes.update(self._tracking)
        return sizes

    def _allocate(self) -> buffers.GaussianBuffers:
        sizes = self._allocation_sizes()
        planned = buffers.estimate_allocation_bytes(
            self.shared_data_module, viewer_only=self.viewer_only, **sizes)
        role = "viewer" if self.viewer_only else "trainer"
        print(f"[memory] {role} base GPU resources: {planned / 1024**3:.2f} GiB "
              "(sampler resources and driver overhead excluded)")
        allocate = buffers.allocate_viewer if self.viewer_only else buffers.allocate
        return allocate(device=self.device, shared_data_module=self.shared_data_module, commands=self.commands,
                        **sizes)

    def _build_components(self) -> None:
        b, commands, kernels = self.buffers, self.commands, self.kernels
        capacity = self.max_splats
        self.scan = PrefixScan(commands, kernels, b.scan)
        self.sort = RadixSort(commands, kernels, b.sort)
        self.primitives = PrimitiveIO(commands, kernels, b.primitive, capacity, b.sh)
        self.rasterizer = Rasterizer(
            self.device, commands, kernels, primitive=b.primitive, raster=b.raster,
            sh=b.sh, scan=self.scan, sort=self.sort, config=self.raster_config,
            width=self.width, height=self.height, num_tiles_x=b.num_tiles_x,
            num_tiles_y=b.num_tiles_y, capacity=capacity)
        self.targets = self.loss = self.backward = self.regularizer = None
        self.optimizer = self.densify_stats = self.mip_filter = self.opacity_reset = None
        self.simple_densifier = self.structure_densifier = self.morton = None
        self.removal_pruner = None
        self.ppisp = None
        self.warp = None
        self.depth_loss = None
        self.peak = None
        if self.viewer_only:
            return

        visible = b.raster.cluster_visible
        self.targets = TargetImages(self.device, commands, b.loss.target_image,
                                    self.width, self.height)
        self.loss = ImageLoss(commands, kernels, resources=b.loss, width=self.width,
                              height=self.height, config=self.loss_config)
        # The depth losses (#52): the forward then renders depth into b.depth.
        if b.depth is not None:
            self.rasterizer.depth_image = b.depth.image
            self.rasterizer.median_slot = b.depth.median_slot
            self.rasterizer.distortion_image = b.depth.distortion_image
            self.rasterizer.distortion_checkpoints = b.depth.distortion_checkpoints
            self.rasterizer.normals = b.depth.normals
            self.depth_loss = DepthLoss(commands, kernels, resources=b.depth, width=self.width,
                                        height=self.height, config=self.loss_config)
        if b.ppisp is not None:
            self.ppisp = Ppisp(commands, kernels, resources=b.ppisp, width=self.width,
                              height=self.height, views=self._ppisp_views, config=self._ppisp_config)
        if b.warp is not None:
            self.warp = CalibrationWarp(commands, kernels, resources=b.warp, width=self.width, height=self.height,
                                        views=self._warp_views, config=self._warp_config,
                                        ssim_weight=self.loss_config.ssim_weight,
                                        alpha_supervised=self.loss_config.alpha_weight > 0.0)
        self.backward = RasterBackward(
            commands, kernels, rasterizer=self.rasterizer, primitive=b.primitive,
            raster=b.raster, backward=b.backward, gradients=b.gradients,
            image_gradient=b.loss.image_gradient, tracking=b.densification, sh=b.sh, depth=b.depth,
            scan=self.scan, capacity=capacity, max_sort_pairs=self.max_sort_pairs,
            per_splat=self.use_persplat_backward, per_bucket=self.use_flat_bucket_backward,
            stbn_compacted=self.stbn_config.backward_compacted,
            track_view_distance=self.view_size_config.tracked)
        self.regularizer = Regularizer(
            commands, kernels, primitive=b.primitive, gradients=b.gradients,
            cluster_visible=visible, config=self.regularization_config, capacity=capacity)
        self.optimizer = AdamOptimizer(
            commands, kernels, primitive=b.primitive, adam=b.adam, gradients=b.gradients,
            sh=b.sh, cluster_visible=visible, capacity=capacity,
            width=self.width, height=self.height, regularization=self.regularization_config,
            view_size=self.view_size_config, tracking=b.densification,
            last_rendered=b.densification.last_rendered, mean_noise=self.mean_noise,
            camera=self.rasterizer, fused=self.fused_step)
        self.backward.fused = self.fused_step
        self.densify_stats = DensifyStatistics(
            commands, kernels, primitive=b.primitive, resources=b.densification,
            gradients=b.gradients, cluster_visible=visible, capacity=capacity,
            width=self.width, height=self.height, track_view_distance=self.view_size_config.tracked)
        self.densify_stats.reset_view_distances()
        self.mip_filter = MipFilter(self.device, commands, kernels, primitive=b.primitive,
                                    resources=b.mip, capacity=capacity)
        self.peak = PeakTracker(commands, kernels, primitive=b.primitive, resources=b.densification,
                                capacity=capacity, half_life_steps=self._peak_half_life)
        peak = self.peak if self.peak.carries else None
        self.opacity_reset = OpacityReset(commands, kernels, primitive=b.primitive,
                                          adam=b.adam, capacity=capacity, peak=peak)
        arena = ArenaCommitter(commands, kernels, b.densification.scratch_arena, capacity)
        self.simple_densifier = SimpleDensifier(
            commands, kernels, primitive=b.primitive, adam=b.adam,
            resources=b.densification, eta=b.eta, sh=b.sh, scan=self.scan, arena=arena,
            width=self.width, height=self.height, capacity=capacity, sort=self.sort)
        self.simple_densifier.peak = peak
        if b.eta is not None:
            self.structure_densifier = StructureDensifier(
                commands, kernels, primitive=b.primitive, adam=b.adam,
                resources=b.densification, eta=b.eta, split=b.structure,
                gradients=b.gradients, raster=b.raster, sh=b.sh, scan=self.scan,
                arena=arena, opacity=self.opacity_reset, width=self.width,
                height=self.height, capacity=capacity)
            self.structure_densifier.peak = peak
        for densifier in (self.simple_densifier, self.structure_densifier):
            if densifier is not None:
                densifier.view_size_clip(self.view_size_config)
                densifier.set_view_pixels(self._view_pixels)
        self.morton = MortonReorder(
            commands, kernels, primitive=b.primitive, adam=b.adam, eta=b.eta, sh=b.sh,
            sort=self.sort, scan=self.scan, arena=arena, capacity=capacity, peak=peak)
        self.removal_pruner = RemovalPruner(
            commands, kernels, rasterizer=self.rasterizer, raster=b.raster,
            scores=b.densification.blend_weight, primitives=self.primitives,
            densifier=self.simple_densifier, capacity=capacity)

    @property
    def last_submit_id(self) -> int:
        return self.commands.last_submit_id

    @property
    def iteration(self) -> int:
        """Adam step count; densification uses it as a decorrelation seed."""
        return self.optimizer.step_count if self.optimizer is not None else 0

    @property
    def stbn_slices(self) -> int:
        """Temporal period of the mask; per-camera visit counters wrap at it."""
        return self.stbn.slices

    def set_active_sh_degree(self, degree: int) -> None:
        self.active_sh_degree = max(0, min(int(degree), self.appearance_config.sh_degree))

    def set_extinction_hardness(self, hardness: float) -> None:
        self.extinction_hardness = float(hardness)

    def _current_render_state(self) -> IterationContextualVariables:
        return IterationContextualVariables(hardness_value=self.extinction_hardness,
                                            sh_degree=self.active_sh_degree)

    def _stbn_kwargs(self, contextual: IterationContextualVariables | None) -> dict:
        return self.stbn.step_kwargs(contextual.contextual_stbn if contextual is not None else None)

    def load_snapshot(self, means: np.ndarray, log_scales: np.ndarray,
                      rot_quats: np.ndarray, opacities: np.ndarray,
                      color_logits: np.ndarray, features_rest: np.ndarray | None = None,
                      natural_vignetting: float = 0.0, filter_3d: np.ndarray | None = None,
                      mip_kernel_size: float | None = None, active_sh_degree: int | None = None,
                      opacity_logits: np.ndarray | None = None, *, reset_optimizer: bool = True) -> None:
        """Replace all primitives. Offline rendering can skip resetting unused optimizer buffers."""
        self.rasterizer.natural_vignetting = natural_vignetting
        if filter_3d is not None:
            self.buffers.primitive.filter_3d.storage.copy_from_numpy(np.ascontiguousarray(filter_3d))
        if active_sh_degree is not None:
            self.set_active_sh_degree(active_sh_degree)
        self.set_gaussians(means, log_scales, rot_quats, opacities, color_logits, opacity_logits)
        if not self.viewer_only and reset_optimizer:
            self.optimizer.clear_state()
            self.optimizer.reset()
            self.peak.reset()
            if self.ppisp is not None:
                self.ppisp.reset()
            if self.warp is not None:
                self.warp.reset()
        if self.buffers.sh_enabled:
            if (not self.viewer_only and reset_optimizer) or features_rest is None:
                self.primitives.clear_features_rest()
            self.primitives.write_features_rest(features_rest)

    def set_gaussians(self, means: np.ndarray, log_scales: np.ndarray,
                      rot_quats: np.ndarray, opacities: np.ndarray,
                      color_logits: np.ndarray, opacity_logits: np.ndarray | None = None) -> None:
        """Upload primitives without touching optimizer state (valid on the viewer)."""
        records = gaussian_records(
            self.primitives.dtype, means=means, log_scales=log_scales,
            rot_quats=rot_quats, opacities=opacities, color_logits=color_logits)
        if opacity_logits is not None:
            records["opacity"] = opacity_logits
        self.primitives.write(records)

    def resize(self, max_splats: int, max_sort_pairs: int | None = None) -> None:
        """Re-allocate a render-only pipeline for ``max_splats``; contents are lost."""
        assert self.viewer_only, "resizing a training pipeline would drop its state"
        self.max_splats = max_splats
        self.max_sort_pairs = max_sort_pairs or default_sort_pairs(max_splats, viewer_only=True)
        # Release the old set first so both never coexist in VRAM.
        self.buffers = self.scan = self.sort = self.primitives = self.rasterizer = None
        self.buffers = buffers.allocate_viewer(
            device=self.device, shared_data_module=self.shared_data_module, commands=self.commands,
            **self._allocation_sizes())
        self._build_components()

    def grow_sort_pairs(self, max_sort_pairs: int) -> None:
        """Make room for ``max_sort_pairs`` tile pairs in a training pipeline, keeping its state (#120)."""
        assert not self.viewer_only, "the viewer re-allocates with resize()"
        if max_sort_pairs <= self.max_sort_pairs:
            return
        self.runtime.wait_for_idle()  # no recorded pass may still use the buffers released here
        buffers.grow_pair_buffers(self.device, self.shared_data_module, self.buffers, max_sort_pairs,
                                  commands=self.commands)
        self.max_sort_pairs = max_sort_pairs
        self.backward.max_sort_pairs = max_sort_pairs

    def restore(self, old: buffers.GaussianBuffers) -> None:
        """Go back to the buffers from before a :meth:`resize` that failed, with their sizes set again."""
        self.buffers = old
        self._build_components()

    def resize_frame(self, width: int, height: int) -> None:
        """Re-allocate a render-only pipeline for a larger maximum frame; contents are lost.

        Callers that must keep the splats hold a reference to the old ``buffers`` and copy them over.
        """
        assert self.viewer_only, "resizing a training pipeline would drop its state"
        self.width, self.height = int(width), int(height)
        self.resize(self.max_splats, self.max_sort_pairs)

    def on_hot_reload(self) -> None:
        """Refresh the reflection module after ``device.reload_all_programs()``."""
        self.shared_data_module = _module_for_reflection(self.device, self.slang_session)

    @property
    def frame(self) -> tuple[int, int]:
        """The size of the frames being rendered now (at most ``width`` x ``height``)."""
        return self.rasterizer.width, self.rasterizer.height

    def set_frame(self, width: int, height: int) -> None:
        """Render, compare and step frames of this size from now on: each training view has its own
        (#53). The buffers are allocated for the largest, so nothing is re-allocated."""
        width, height = int(width), int(height)
        if (width, height) == self.frame:
            return
        self.rasterizer.set_frame_size(width, height)
        for component in (self.loss, self.ppisp, self.optimizer, self.densify_stats, self.targets,
                          self.depth_loss):
            if component is not None:
                component.set_frame(width, height)

    def set_view_pixels(self, pixels: float) -> None:
        """The pixels of a training view on average, for thresholds over many views."""
        self._view_pixels = float(pixels)
        for densifier in (self.simple_densifier, self.structure_densifier):
            if densifier is not None:
                densifier.set_view_pixels(pixels)

    def record_forward(self, camera: Camera, contextual: IterationContextualVariables) -> None:
        self.set_frame(*camera.image_size)
        if self.depth_loss is None:
            self.rasterizer.record(camera, contextual)
            return
        # With a depth loss the forward also writes the depth and the median's splat (#52).
        raster = self.rasterizer
        raster.depth, raster.depth_origin = True, 0.0
        try:
            raster.record(camera, contextual)
        finally:
            raster.depth = False

    def record_loss(self, contextual: IterationContextualVariables, *,
                    rendered: spy.Texture | None = None, target: spy.Texture | None = None) -> None:
        """``target``: what the loss compares with instead of the active photo (the photo through the
        calibration warp, #77)."""
        self.targets.flush()
        target = self.targets.active if target is None else target
        self.loss.record(rendered=self.buffers.raster.output_image if rendered is None else rendered,
                         target=target, stbn_kwargs=self._stbn_kwargs(contextual))
        if self.depth_loss is not None:
            self.depth_loss.record(camera=self.rasterizer.camera_buffer,
                                   depth_origin=self.rasterizer.depth_origin, target=target,
                                   rendered=self.buffers.raster.output_image,
                                   stbn_kwargs=self._stbn_kwargs(contextual))

    def record_backward(self, contextual: IterationContextualVariables, step: int | None = None) -> None:
        """``step`` is the training step being taken (the Adam step that follows); the dead-splat tracking
        (#68) stamps it on the splats it renders."""
        variables = contextual.densification_variables
        track_peak = variables is not None and variables.track_peak
        # The opacity regularizer (#70) and the exploration noise (#72) act only on the splats rendered this step.
        track_rendered = ((variables is not None and variables.track_rendered) or contextual.opacity_reg > 0.0
                          or contextual.mean_noise > 0.0)
        peak = None
        if track_peak or track_rendered:
            peak = self.peak.begin_step(self.iteration + 1 if step is None else step,
                                        track_peak=track_peak, track_rendered=track_rendered)
        self.backward.record(contextual, self._stbn_kwargs(contextual), peak)
        if variables is not None and variables.structure_tensor_texture is not None:
            structure = variables.structure_tensor_texture
            if not isinstance(structure, spy.Texture):
                structure = self.targets.structure_texture(structure, self._loss_target)
            kwargs = dict(variables.structure_kwargs or {})
            if kwargs.get("pass_idx") is None:
                kwargs["pass_idx"] = self.iteration
            with self.commands.marker_group("structure_accum"):
                self.structure_densifier.accumulate_scores(
                    structure, self.rasterizer.camera_buffer, lens=self.rasterizer.lens, **kwargs)
        if self.backward.tracks_screen_gradient(contextual):
            with self.commands.marker_group("accumulate_iter"):
                self.densify_stats.accumulate()

    def train_step(self, camera: Camera, *, lrs: AdamLRs,
                   contextual: IterationContextualVariables | None = None) -> None:
        """Forward, loss, backward, regularization and Adam in one submit."""
        if contextual is None:
            contextual = self._current_render_state()
        self.set_extinction_hardness(contextual.hardness_value)
        self.set_active_sh_degree(contextual.sh_degree)
        step = self.iteration
        ppisp, warp = self.ppisp, self.warp
        slot = ppisp.slot(contextual.ppisp_view_index, step) if ppisp is not None else None
        warp_slot = warp.slot(contextual.ppisp_view_index, step) if warp is not None else None
        output = self.buffers.raster.output_image
        gradient = self.buffers.loss.image_gradient
        group = self.commands.marker_group
        read_stats = step + 1 in self.colour_grad_stats_at
        with self.commands.recording("train_step"):
            with group("forward"):
                self.record_forward(camera, contextual)
                self._record_sort_stats_copy()
            with group("loss"):
                rendered = output
                if slot is not None:
                    with group("isp_forward"):
                        rendered = ppisp.record_forward(output, slot, step)
                self._loss_target = None
                if warp_slot is not None:
                    self.targets.flush()
                    with group("warp_target"):
                        self._loss_target = warp.record_target(self.targets.active, rendered, warp_slot, camera)
                self.record_loss(contextual, rendered=rendered, target=self._loss_target)
            with group("backward"):
                # The warp reads the loss's gradient on the photo's own colours, before the ISP's backward
                # rewrites it for the render.
                if warp_slot is not None:
                    with group("warp_accumulate"):
                        warp.record_accumulate(rendered, gradient, warp_slot)
                if slot is not None:
                    with group("isp_backward"):
                        ppisp.record_backward(output, gradient, slot, step)
                self.record_backward(contextual)
            if not self.fused_step:  # The fused step adds the regularizers itself (#94).
                with group("regularization"):
                    self.regularizer.record()
            if not read_stats:
                self._record_adam(lrs, contextual, slot, step)
            if warp_slot is not None:
                with group("warp_solve"):
                    warp.record_solve(warp_slot)
        if read_stats:
            # Debug: read the gradients before Adam consumes them, then step.
            self.runtime.wait_for_idle()
            self.colour_grad_stats = (step + 1, colour_gradient_statistics(self, contextual.sh_degree, camera.view_matrix))
            with self.commands.recording("train_step_adam"):
                self._record_adam(lrs, contextual, slot, step)

    def _record_sort_stats_copy(self) -> None:
        """Copy the pair sort's statistics into this step's slot of a host-readable ring (#120): once the queue
        limiter has waited for a step, its copy is read without waiting for the steps still running."""
        if self._sort_stats_ring is None:
            self._sort_stats_ring = self.device.create_buffer(
                size=8 * SORT_STATS_RING, usage=spy.BufferUsage.copy_destination,
                memory_type=spy.MemoryType.read_back, label="sort_stats_ring")
        slot = self.steps_recorded % SORT_STATS_RING
        self.commands.batch.encoder.copy_buffer(self._sort_stats_ring, 8 * slot,
                                                self.buffers.sort.stats.storage, 0, 8)
        self.steps_recorded += 1

    def sort_stats_of_step(self, ago: int) -> tuple[int, int] | None:
        """``(most pairs a view needed, sorts that dropped pairs)`` up to the step recorded ``ago`` steps before the
        last one, or None before that step. The caller makes sure that step has finished on the GPU."""
        index = self.steps_recorded - 1 - ago
        if self._sort_stats_ring is None or index < 0 or ago >= SORT_STATS_RING:
            return None
        words = self._sort_stats_ring.to_numpy().view(np.uint32)
        slot = index % SORT_STATS_RING
        return int(words[2 * slot]), int(words[2 * slot + 1])

    def _record_adam(self, lrs: AdamLRs, contextual: IterationContextualVariables, slot, step: int) -> None:
        with self.commands.marker_group("adam"):
            self.optimizer.record(lrs, contextual.sh_degree, contextual.opacity_reg,
                                  contextual.mean_noise, self._peak_scale(step + 1, contextual),
                                  fused=self.backward.fused_kwargs() if self.fused_step else None)
            if slot is not None:
                with self.commands.marker_group("isp_step"):
                    self.ppisp.record_step(slot, step, update=lrs.color != 0.0)

    def _peak_scale(self, step: int, contextual: IterationContextualVariables) -> float:
        """The factor from stored to true peak weights at ``step`` (the unit the backward stamps), for the
        exploration noise's peak gate (#72); 0 when the noise is off this step or no peak is kept yet."""
        tracker = self.peak
        if contextual.mean_noise <= 0.0 or not self.mean_noise.peak_gate or tracker is None:
            return 0.0
        if not tracker.tracks_peak or not tracker.clock.started:
            return 0.0
        return 1.0 / tracker.clock.step_scale(step)

    def rasterize(self, camera: Camera,
                  contextual: IterationContextualVariables | None = None) -> None:
        if contextual is None:
            contextual = self._current_render_state()
        self.record_forward(camera, contextual)

    def render(self, camera: Camera) -> None:
        with self.commands.recording("render"):
            self.rasterize(camera)
        self.runtime.wait_for_idle()

    def read_output_image(self) -> np.ndarray:
        """The last frame rendered, at its own size."""
        width, height = self.frame
        with self.gpu_lock:
            return self.buffers.raster.output_image.to_numpy()[:height, :width]

    def read_depth_image(self) -> tuple[np.ndarray, np.ndarray]:
        """(expected, median) view depth of the last frame rendered with ``rasterizer.depth`` on, in scene
        units, NaN where nothing was drawn or, for the median, nothing hid half the light (#50)."""
        with self.gpu_lock:
            alpha = self.buffers.raster.output_image.to_numpy()[..., 3]
            return self.rasterizer.read_depth(alpha)

    def read_bin_debug(self) -> tuple[np.ndarray, np.ndarray, int, int]:
        r = self.buffers.raster
        with self.gpu_lock:
            starts = r.tile_start.storage.to_numpy().view(np.uint32)
            ends = r.tile_end.storage.to_numpy().view(np.uint32)
            overlap = r.gaussian_count_per_pixel.to_numpy().view(np.uint32)
        n = self.rasterizer.num_tiles
        tile_counts = np.clip(ends[:n].astype(np.int64) - starts[:n].astype(np.int64),
                              0, None).astype(np.uint32)
        width, height = self.frame
        overlap = overlap.reshape(self.height, self.width)[:height, :width]
        return tile_counts, overlap, self.rasterizer.num_tiles_x, self.rasterizer.num_tiles_y
