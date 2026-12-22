# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Adam update of the packed primitive parameters and the SH rest coefficients."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import slangpy as spy

from engine.backend.compute.gpu import CommandRecorder
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.passes import ComputePass
from engine.backend.memory.buffers import (
    AdamResources,
    DensificationResources,
    GradientResources,
    PrimitiveStorage,
    SphericalHarmonicsResources,
)
from engine.backend.optimize.mean_noise import mean_noise_adam_fields
from engine.common.sh import sh_rest_coeffs

if TYPE_CHECKING:
    from engine.config.config import AdamLRs, MeanNoiseConfig, RegularizationConfig, ViewSizeConfig

# Must match optimizers/adam.slang.
_BETA1 = 0.9
_BETA2 = 0.999


def view_size_adam_fields(view_size: ViewSizeConfig | None) -> dict:
    """The view-size fields of AdamConfig (optimizers/adam.slang); all 0 when it is off or not given."""
    tracked = view_size is not None and view_size.tracked
    penalty = view_size.hinge_penalty if tracked else 0.0
    return {
        "view_size_track": int(tracked),
        # No hinge (off, or penalty 0): Adam only keeps the distances.
        "view_size_limit": float(view_size.limit) if penalty > 0.0 else 0.0,
        "view_size_penalty": penalty,
        "view_size_coupled": int(penalty > 0.0 and view_size.hinge == "coupled"),
    }


class AdamOptimizer(ComputePass):
    """Owns the Adam dispatches, the moments and the bias-correction step count."""

    LENS_KERNELS = frozenset({"fused"})   # the fused step projects splats (#54)
    KERNELS = {
        "prepare_args": ("densify/densify_dispatch.slang", "prepareDensifyArgs"),
        "adam": ("optimizers/adam.slang", "adamStep"),
        "adam_rest": ("optimizers/adam.slang", "adamStepRest"),
        "clear_state": ("optimizers/grad_utils.slang", "clearAdamState"),
        "clear_grad": ("optimizers/grad_utils.slang", "clearGradBuffer"),
        "clear_uint": ("optimizers/grad_utils.slang", "clearUintBuffer"),
    }

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, *,
                 primitive: PrimitiveStorage, adam: AdamResources,
                 gradients: GradientResources, sh: SphericalHarmonicsResources | None,
                 cluster_visible: spy.Tensor, capacity: int,
                 width: int, height: int,
                 regularization: RegularizationConfig | None = None,
                 view_size: ViewSizeConfig | None = None,
                 tracking: DensificationResources | None = None,
                 last_rendered: spy.Tensor | None = None,
                 mean_noise: MeanNoiseConfig | None = None,
                 camera=None, fused: bool = False) -> None:
        """``camera``: what holds this step's ``camera_buffer`` (the rasterizer); the SH rest step needs it.
        ``fused``: build the fused step (#94) too, which :meth:`record` runs when given its bindings."""
        super().__init__(commands, kernels, extra_kernels=(
            {"fused": ("optimizers/fused_step.slang", "fusedBackwardAdam")},) if fused else ())
        self._camera = camera
        self._regularization = regularization
        # The fused kernel binds the SH rest buffers unconditionally: a placeholder when the run has none.
        self._placeholders = None
        if fused and sh is None:
            self._placeholders = tuple(commands.runtime.device.create_buffer(
                size=16, usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access) for _ in range(2))
        self._primitive = primitive
        self._adam = adam
        self._gradients = gradients
        self._sh = sh
        self._cluster_visible = cluster_visible
        self._capacity = capacity
        self._pixels = float(width * height)  # The frame's pixels: the loss is their mean.
        # The step each splat was last rendered (#68): the opacity regularizer's gate. A one-word buffer when
        # the run does not track it, and then the regularizer stays off.
        self._last_rendered = last_rendered
        self._gates_opacity = (last_rendered is not None
                               and last_rendered.storage.size >= 4 * capacity)
        # Exploration noise on the means of faint rendered splats (#72); it needs the rendered step as well, and
        # its peak gate the peak weights. Off (all 0) is today's step, bit for bit.
        self._mean_noise = mean_noise
        self._has_peak = (tracking is not None and tracking.peak_weight is not None
                          and tracking.peak_weight.storage.size >= 4 * capacity)
        # The colour terms Adam applies itself (both 0 = today's step, bit for bit).
        if regularization is None:
            self._colour_range, self._sh_decay = (0.0, 0.0), 0.0
        else:
            self._colour_range = regularization.colour_range_weights
            self._sh_decay = max(float(regularization.sh_smoothness), 0.0)
        # The view-relative size limit (#71): Adam folds each step's view distance into the window and applies
        # the hinge. Off (all 0) is today's step, bit for bit.
        self._view_buffers = tracking
        self._view_size_cfg = view_size_adam_fields(view_size)
        if self._view_size_cfg["view_size_track"] and (tracking is None or tracking.view_distance is None):
            raise ValueError("the view-size limit needs the densification resources' view distances")
        self.step_count = 0

    def set_frame(self, width: int, height: int) -> None:
        """The frames from now on have this size: the loss averages over their pixels."""
        self._pixels = float(int(width) * int(height))

    def reset(self) -> None:
        self.step_count = 0

    def view_size_kwargs(self) -> dict:
        """The view-distance buffers adamStep binds (one-element placeholders when the run does not track them)."""
        r = self._view_buffers
        if r is None or r.view_distance is None:
            raise RuntimeError("AdamOptimizer was built without the densification resources")
        return {"view_distance": r.view_distance.storage,
                "view_distance_window": r.view_distance_window.storage}

    def mean_noise_kwargs(self) -> dict:
        """The peak-weight buffer adamStep binds for the noise's peak gate (a placeholder when not tracked)."""
        r = self._view_buffers
        if r is not None and r.peak_weight is not None:
            return {"peak_weight": r.peak_weight.storage}
        return {"peak_weight": self._cluster_visible.storage}

    def record(self, lrs: AdamLRs, sh_degree: int, opacity_reg: float = 0.0,
               mean_noise: float = 0.0, peak_scale: float = 0.0, gradient_degree: int | None = None,
               fused: dict | None = None) -> None:
        """``opacity_reg``: this step's lambda(t), applied to the splats the backward rendered this step.
        ``mean_noise``: this step's exploration-noise scale (``MeanNoiseConfig.scale_at``), on the same splats;
        ``peak_scale``: the factor from stored to true peak weights for its peak gate, 0 when not tracked.
        ``gradient_degree``: the SH degree the forward rendered with, when a test steps a different width.
        ``fused``: the backward's bindings (``RasterBackward.fused_kwargs``) to run the fused step (#94), which
        also does the projection and SH backward and the regularizers; None runs the split chain's Adam."""
        self.step_count += 1
        if not self._gates_opacity:
            opacity_reg = 0.0
            mean_noise = 0.0
        noise_fields = mean_noise_adam_fields(self._mean_noise, mean_noise,
                                              peak_scale if self._has_peak else 0.0)
        bc1 = 1.0 - _BETA1 ** float(self.step_count)
        bc2 = 1.0 - _BETA2 ** float(self.step_count)
        count = self._primitive.active_count
        args = self._adam.dispatch_args

        self._dispatch(self._k.prepare_args, "adam_prepare_args",
            thread_count=[1, 1, 1],
            count_buf=count.storage,
            dispatch_args=args.storage,
            max_splats=self._capacity)
        cfg = {
            "lr_mean": lrs.mean,
            "lr_scale": lrs.scale,
            "lr_rot": lrs.rot,
            "lr_opacity": lrs.opacity,
            "lr_color": lrs.color,
            "bias_correction1": bc1,
            "bias_correction2": bc2,
            "step": self.step_count,
            "colour_range_hi": self._colour_range[0],
            "colour_range_lo": self._colour_range[1],
            **self._view_size_cfg,
            "opacity_reg": float(opacity_reg),
            **noise_fields,
        }
        if fused is not None:
            self._record_fused(lrs, sh_degree, args, count, cfg, fused)
            return
        # The SH rest step first: it reads the colour gradient adamStep resets and the mean it moves (#88).
        if self._sh is not None:
            self._record_rest(lrs, sh_degree, args, count, bc1, bc2,
                              sh_degree if gradient_degree is None else gradient_degree)
        with self._marker_group("adam_main"):
            self._dispatch_indirect(self._k.adam, "adam", args,
                gaussians=self._primitive.values.storage,
                adam_state=self._adam.state.storage,
                num_gaussians_counter=count.storage,
                **self._gradients.param_kwargs(),
                cluster_visible=self._cluster_visible.storage,
                **self.view_size_kwargs(),
                last_rendered=(self._last_rendered if self._last_rendered is not None
                               else self._cluster_visible).storage,
                **self.mean_noise_kwargs(),
                cfg=cfg,
                pixels_per_step=self._pixels)

    def _record_fused(self, lrs: AdamLRs, sh_degree: int, args, count, cfg: dict, backward: dict) -> None:
        grads = self._gradients.params
        reg = self._regularization
        sh = self._sh
        rest_floats = sh.rest_floats if sh is not None else 0
        active_rest = min(sh_rest_coeffs(sh_degree) * 3, rest_floats) if sh_degree else 0
        with self._marker_group("fused_step"):
            self._dispatch_indirect(self._kernels(int(getattr(self._camera, "lens", 0))).fused, "fused_step", args,
                gaussians=self._primitive.values.storage,
                adam_state=self._adam.state.storage,
                num_gaussians_counter=count.storage,
                camera=backward["camera"],
                **backward["seeds"],
                grad_opacity=grads["opacity"].storage,
                grad_color_r=grads["color_r"].storage,
                grad_color_g=grads["color_g"].storage,
                grad_color_b=grads["color_b"].storage,
                filter_3D=backward["filter_3D"],
                cluster_visible=self._cluster_visible.storage,
                **self.view_size_kwargs(),
                tile_count_per_gaussian=backward["tile_count_per_gaussian"],
                last_rendered=(self._last_rendered if self._last_rendered is not None
                               else self._cluster_visible).storage,
                **self.mean_noise_kwargs(),
                features_rest=self._placeholders[0] if sh is None else sh.features_rest.storage,
                adam_rest=self._placeholders[1] if sh is None else sh.adam_rest.storage,
                cfg=cfg,
                fc={
                    "position_unit": float(backward["position_unit"]),
                    "kernel_size": float(backward["kernel_size"]),
                    "mip_enabled": int(backward["mip_enabled"]),
                    "sh_enabled": int(sh is not None),
                    "active_sh_degree": int(sh_degree),
                    "rest_floats": rest_floats,
                    "active_rest_floats": active_rest,
                    "lr_rest": float(lrs.sh_rest),
                    "sh_decay": float(self._sh_decay),
                    "w_scale": float(reg.scale_weight) if reg is not None else 0.0,
                    "w_anisotropy": float(reg.anisotropy_weight) if reg is not None else 0.0,
                    "log_max_anisotropy": math.log(max(reg.max_anisotropy, 1.0)) if reg is not None else 0.0,
                    "w_flatness": float(reg.flatness_weight) if reg is not None else 0.0,
                    "pixels_per_step": self._pixels,
                    "max_splats": self._capacity,
                })

    def _record_rest(self, lrs: AdamLRs, sh_degree: int, args, count, bc1: float, bc2: float,
                     gradient_degree: int) -> None:
        if self._camera is None:
            raise RuntimeError("the SH rest step needs this step's camera: build AdamOptimizer with camera=")
        grads = self._gradients.params
        rest_floats = self._sh.rest_floats
        active_rest = min(sh_rest_coeffs(sh_degree) * 3, rest_floats) if sh_degree else 0
        with self._marker_group("adam_rest"):
            self._dispatch_indirect(self._k.adam_rest, "adam_rest", args,
                features_rest=self._sh.features_rest.storage,
                adam_rest=self._sh.adam_rest.storage,
                gaussians=self._primitive.values.storage,
                camera=self._camera.camera_buffer,
                grad_color_r=grads["color_r"].storage,
                grad_color_g=grads["color_g"].storage,
                grad_color_b=grads["color_b"].storage,
                active_sh_degree=gradient_degree,
                num_gaussians_counter=count.storage,
                cluster_visible=self._cluster_visible.storage,
                lr_rest=lrs.sh_rest,
                bias_correction1=bc1,
                bias_correction2=bc2,
                pixels_per_step=self._pixels,
                rest_floats=rest_floats,
                active_rest_floats=active_rest,
                max_splats=self._capacity,
                step=self.step_count,
                sh_decay=self._sh_decay)

    def clear_state(self) -> None:
        """Zero every moment (after a wholesale parameter replacement)."""
        self._dispatch(self._k.clear_state, "clear_adam_state",
            thread_count=[self._capacity, 1, 1],
            adam_state=self._adam.state.storage,
            max_splats=self._capacity)
        if self._sh is not None:
            count = self._capacity * self._sh.moment_planes
            self._dispatch(self._k.clear_uint, "clear_adam_rest",
                thread_count=[count, 1, 1],
                buffer=self._sh.adam_rest.storage, count=count)

    def zero_grad(self) -> None:
        """Zero the parameter gradients and 2D seeds, for isolated forward/backward probes.

        Training steps never need it: projection and Adam reset what they consume.
        """
        for buffer in (*self._gradients.params.values(), *self._gradients.seeds.values()):
            # Its own length: one element for the fused step's unused ones. Metal writes past an end (#151).
            count = buffer.shape[0]
            self._dispatch(self._k.clear_grad, "grad_clear",
                thread_count=[count, 1, 1],
                grad_buffer=buffer.storage,
                max_splats=count)
