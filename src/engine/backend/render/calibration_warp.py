# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The calibration warp (#77): each training photo resampled through a smooth warp fitted to the render."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import slangpy as spy

from engine.backend.compute.fixed_point import fixed_point_format
from engine.backend.compute.gpu import CommandRecorder
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.passes import ComputePass
from engine.backend.memory.buffers import WarpResources, allocate_warp
from engine.backend.render.losses import ImageLoss
from engine.config.config import LossConfig, WarpConfig
from engine.data.dataset import Camera

# Robust residual scale of the fit (shaders/losses/calibration_warp.slang).
_ROBUST_EPS = 0.03
# The pull to zero and the damping, relative to the photo's mean curvature.
_PRIOR = 0.01
_DAMPING = 0.1
# What one linearised step holds, and the most a calibration residual may move a point: beyond it is a pose
# error, which the alignment must fix and the report shows.
_MAX_STEP_PX = 1.5
_MAX_TOTAL_PX = 3.0


def pixels_per_mrad(camera: Camera) -> spy.float2:
    """Pixels per milliradian at the camera's centre, from its focal lengths."""
    width, height = camera.image_size
    fx = abs(float(camera.proj_matrix[0, 0])) * width * 0.5
    fy = abs(float(camera.proj_matrix[1, 1])) * height * 0.5
    return spy.float2(fx * 1e-3, fy * 1e-3)


class CalibrationWarp(ComputePass):
    """Warps the active photo onto the render before the loss and fits the warp of each training view."""

    KERNELS = {
        "warp": ("losses/calibration_warp.slang", "warpTarget"),
        "accumulate": ("losses/calibration_warp.slang", "warpAccumulate"),
        "solve": ("losses/calibration_warp.slang", "warpSolve"),
    }

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, *, resources: WarpResources,
                 width: int, height: int, views: Sequence[int], config: WarpConfig,
                 ssim_weight: float = 0.0, alpha_supervised: bool = False) -> None:
        super().__init__(commands, kernels)
        if not 2 <= config.grid <= 16:
            raise ValueError(f"calibration warp grid must be 2 to 16 points per side, got {config.grid}")
        self._r = resources
        self.config = config
        self._slots = {index: slot for slot, index in enumerate(views)}
        self._threads = [width, height, 1]
        self._frame_dim = spy.uint2(width, height)
        self._gradient_dtype = fixed_point_format(kernels.session).dtype
        # The loss's colour gradient is (1 - ssim weight) sign(r) per channel where a Charbonnier residual's is
        # eps sign(r): this brings it to that unit, whatever the SSIM weight.
        self._loss_scale = _ROBUST_EPS / max(1.0 - ssim_weight, 0.1)
        self._alpha_supervised = int(alpha_supervised)
        self._pixels = {}
        self.reset()

    @property
    def views(self) -> list[int]:
        return list(self._slots)

    def reset(self) -> None:
        r = self._r
        r.table.storage.copy_from_numpy(np.zeros(tuple(r.table.shape) + (2,), np.float32))
        r.sums.storage.copy_from_numpy(np.zeros(tuple(r.sums.shape), self._gradient_dtype))

    def slot(self, view_index: int | None, step: int) -> int | None:
        if view_index is None or step < self.config.start:
            return None
        return self._slots.get(view_index)

    def record_target(self, target: spy.Texture, rendered: spy.Texture, slot: int, camera: Camera) -> spy.Texture:
        """The photo through its view's warp, for the loss and the structure field."""
        r = self._r
        self._pixels[slot] = pixels_per_mrad(camera)
        self._dispatch(self._k.warp, "warp_target", thread_count=self._threads,
            target=target, rendered=rendered, table=r.table.storage, warped=r.warped,
            frame_dim=self._frame_dim, view=slot, n=self.config.grid, px_per_mrad=self._pixels[slot],
            alpha_supervised=self._alpha_supervised)
        return r.warped

    def record_accumulate(self, rendered: spy.Texture, gradient: spy.Texture, slot: int) -> None:
        """The Gauss-Newton sums from the loss's gradient; before the ISP backward overwrites it."""
        r = self._r
        self._dispatch(self._k.accumulate, "warp_accumulate", thread_count=self._threads,
            warped=r.warped, rendered=rendered, image_gradient=gradient, table=r.table.storage,
            sums=r.sums.storage, frame_dim=self._frame_dim, view=slot, n=self.config.grid,
            px_per_mrad=self._pixels[slot], loss_scale=self._loss_scale)

    def record_solve(self, slot: int) -> None:
        r, c = self._r, self.config
        self._dispatch(self._k.solve, "warp_solve", thread_count=[256, 1, 1],
            table=r.table.storage, sums=r.sums.storage, view=slot, n=c.grid,
            px_per_mrad=self._pixels[slot], step_fraction=c.step, smooth=c.smooth, prior=_PRIOR,
            damping=_DAMPING, max_step_px=_MAX_STEP_PX, max_total_px=_MAX_TOTAL_PX)

    def read_table(self) -> np.ndarray:
        """Every view's control points in milliradians, (views, n, n, 2) as (x, y). Waits for the GPU."""
        n = self.config.grid
        return self._r.table.storage.to_numpy().view(np.float32).reshape(len(self._slots), n, n, 2).copy()

    def report(self) -> dict:
        """Per training view, the mean and largest displacement of its control points in pixels, and how much
        of it is a common shift (the part a pose error would explain); views never fitted are left out."""
        table = self.read_table()
        views = []
        for slot, view in enumerate(self._slots):
            scale = self._pixels.get(slot)
            if scale is None:
                continue
            px = table[slot].reshape(-1, 2) * np.array([scale.x, scale.y])
            length = np.linalg.norm(px, axis=1)
            views.append({"view": int(view), "mean_px": float(length.mean()), "max_px": float(length.max()),
                          "shift_px": float(np.linalg.norm(px.mean(axis=0)))})
        return {"grid": self.config.grid, "views": views}


class PhotoAligner:
    """Held-out photos brought onto the frozen render by the same warp, for the aligned scores (#77): a sharper
    model pays more for each held-out photo's own small misalignment, which no training can know. The fit runs
    on the GPU with an L1 residual, from zero, for a fixed number of Gauss-Newton steps."""

    ITERATIONS = 40

    def __init__(self, pipeline, grid: int = WarpConfig.grid) -> None:
        self._pipeline = pipeline
        commands, kernels = pipeline.commands, pipeline.kernels
        resources = allocate_warp(pipeline.device, kernels.session, pipeline.width, pipeline.height, 1, grid)
        self._warp = CalibrationWarp(commands, kernels, resources=resources, width=pipeline.width,
                                     height=pipeline.height, views=(0,),
                                     config=WarpConfig(enabled=True, grid=grid, start=0))
        self._loss = ImageLoss(commands, kernels, resources=pipeline.buffers.loss, width=pipeline.width,
                               height=pipeline.height, config=LossConfig(ssim_weight=0.0))

    def align(self, camera: Camera, photo: np.ndarray) -> np.ndarray:
        """The photo (H, W, 4 sRGB with alpha codes) warped onto the render of ``camera``, which the pipeline
        has just drawn. Where the warp reads off the photo, the photo's own pixel stays."""
        pipeline, warp = self._pipeline, self._warp
        rendered = pipeline.buffers.raster.output_image
        target = pipeline.targets.create(photo)
        warp.reset()
        dense = pipeline._stbn_kwargs(None)
        with pipeline.commands.recording("align_photo"):
            for _ in range(self.ITERATIONS):
                warped = warp.record_target(target, rendered, 0, camera)
                self._loss.record(rendered=rendered, target=warped, stbn_kwargs=dense)
                warp.record_accumulate(rendered, self._loss.image_gradient, 0)
                warp.record_solve(0)
            warped = warp.record_target(target, rendered, 0, camera)
        pipeline.runtime.wait_for_idle()
        with pipeline.gpu_lock:
            aligned = warped.to_numpy().astype(np.float32)
        off = aligned[..., 3] == 0.0
        aligned[off] = photo[off]
        return aligned
