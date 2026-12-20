# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Photometric loss: writes dL/dC for the backward pass."""

from __future__ import annotations

import numpy as np
import slangpy as spy

from engine.backend.compute.gpu import CommandRecorder
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.passes import ComputePass
from engine.backend.memory.buffers import DepthResources, LossResources
from engine.config.config import LossConfig


class ImageLoss(ComputePass):
    """SSIM + L1 (+ L2) when ``ssim_weight > 0``, otherwise L1 + L2.

    The STBN mask applies here: unsampled pixels get zero gradient, sampled ones are reweighted.
    """

    KERNELS = {
        "loss": ("losses/l1_l2_loss.slang", "computeLossGrad"),
        "ssim_maps": ("losses/ssim_loss.slang", "ssimComputeMaps"),
        "ssim_grad": ("losses/ssim_loss.slang", "ssimGradient"),
    }

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, *,
                 resources: LossResources, width: int, height: int,
                 config: LossConfig) -> None:
        super().__init__(commands, kernels)
        self._r = resources
        self._width = width
        self._height = height
        self.config = config

    def set_frame(self, width: int, height: int) -> None:
        """Compare frames of this size from now on (at most the allocated one)."""
        self._width, self._height = int(width), int(height)

    @property
    def image_gradient(self) -> spy.Texture:
        return self._r.image_gradient

    def record(self, *, rendered: spy.Texture, target: spy.Texture, stbn_kwargs: dict) -> None:
        config, r = self.config, self._r
        threads = [self._width, self._height, 1]
        dims = spy.uint2(self._width, self._height)
        if config.ssim_weight > 0:
            with self._marker_group("ssim_maps"):
                self._dispatch(self._k.ssim_maps, "ssim_maps",
                    thread_count=threads,
                    output_image=rendered,
                    target_image=target,
                    ssim_m1=r.ssim_m1,
                    ssim_m2=r.ssim_m2,
                    ssim_m3=r.ssim_m3,
                    frame_dim=dims,
                    w_alpha=config.alpha_weight)
            with self._marker_group("ssim_grad"):
                self._dispatch(self._k.ssim_grad, "ssim_grad",
                    thread_count=threads,
                    output_image=rendered,
                    target_image=target,
                    ssim_m1=r.ssim_m1,
                    ssim_m2=r.ssim_m2,
                    ssim_m3=r.ssim_m3,
                    dL_dC=r.image_gradient,
                    frame_dim=dims,
                    lambda_ssim=config.ssim_weight,
                    w_alpha=config.alpha_weight,
                    w_solid=config.solid_weight,
                    lambda_l2=config.l2_weight,
                    **stbn_kwargs)
        else:
            with self._marker_group("l1_l2_loss"):
                self._dispatch(self._k.loss, "loss",
                    thread_count=threads,
                    output_image=rendered,
                    target_image=target,
                    dL_dC=r.image_gradient,
                    frame_dim=dims,
                    w_alpha=config.alpha_weight,
                    w_solid=config.solid_weight,
                    lambda_l2=config.l2_weight,
                    **stbn_kwargs)


def pack_depth_points(views: list[np.ndarray | None], width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """The alignment's points of every training view in one array for :class:`DepthLoss`.

    ``views[k]``: (n, 5) rows of pixel x, pixel y (in this resolution) and world x, y, z, or None. Returns the
    float4 rows (world x, y, z, the pixel packed as x | y << 16) and each view's (first, count). Points outside
    the image are left out, and of several points on one pixel only the first is kept, so the loss writes
    each pixel once."""
    rows, ranges = [], np.zeros((len(views), 2), dtype=np.int64)
    first = 0
    for k, obs in enumerate(views):
        if obs is None or len(obs) == 0:
            ranges[k] = (first, 0)
            continue
        obs = np.asarray(obs, dtype=np.float64)
        px = np.floor(obs[:, 0]).astype(np.int64)
        py = np.floor(obs[:, 1]).astype(np.int64)
        inside = (px >= 0) & (py >= 0) & (px < width) & (py < height) & np.isfinite(obs[:, 2:5]).all(axis=1)
        pixel = (py[inside] * width + px[inside])
        _, keep = np.unique(pixel, return_index=True)
        keep = np.sort(keep)
        sel = obs[inside][keep]
        packed = (px[inside][keep].astype(np.uint32) | (py[inside][keep].astype(np.uint32) << 16))
        row = np.empty((len(sel), 4), dtype=np.float32)
        row[:, :3] = sel[:, 2:5]
        row[:, 3] = packed.view(np.float32)
        rows.append(row)
        ranges[k] = (first, len(sel))
        first += len(sel)
    data = np.concatenate(rows) if rows else np.zeros((0, 4), dtype=np.float32)
    return data, ranges


class DepthLoss(ComputePass):
    """The depth losses (#52). The alignment-points loss writes dL/d(median depth) at the points this photo saw:
    the points of all training views are uploaded once (:func:`pack_depth_points`), ``select`` picks the step's
    view, and without points the step writes zeros only. The distortion loss, when on, writes its dL/dD where
    the colour loss looks."""

    KERNELS = {
        "clear": ("losses/depth_points.slang", "clearDepthGradient"),
        "grad": ("losses/depth_points.slang", "depthPointsGrad"),
        "distortion": ("losses/depth_distortion.slang", "depthDistortionGrad"),
        "normals": ("losses/depth_normal.slang", "normalConsistencyGrad"),
    }

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, *,
                 resources: DepthResources, width: int, height: int, config: LossConfig) -> None:
        super().__init__(commands, kernels)
        self._r = resources
        self._width = width
        self._height = height
        self._size = (width, height)  # the allocated frame: the points' pixels are in it
        self.config = config
        self._points: spy.Buffer | None = None
        self._ranges = np.zeros((0, 2), dtype=np.int64)
        self._view = -1

    def set_frame(self, width: int, height: int) -> None:
        """The losses cover frames of this size from now on (views of several sizes, #53)."""
        self._width, self._height = int(width), int(height)

    def upload(self, views: list[np.ndarray | None]) -> int:
        """Every training view's points, in training-view order; returns how many are kept."""
        data, self._ranges = pack_depth_points(views, *self._size)
        self._points = None
        if len(data):
            self._points = self._commands.runtime.device.create_buffer(
                size=data.nbytes, struct_size=16, usage=spy.BufferUsage.shader_resource,
                data=np.ascontiguousarray(data), label="depth_points")
        return len(data)

    def select(self, view: int | None) -> None:
        self._view = -1 if view is None else int(view)

    def record(self, *, camera: spy.Buffer, depth_origin: float, target: spy.Texture, stbn_kwargs: dict,
               rendered: spy.Texture | None = None) -> None:
        r = self._r
        if r.normals is not None:
            self._dispatch(self._k.normals, "normal_consistency_grad",
                thread_count=[self._width, self._height, 1],
                target_image=target, output_image=rendered, depth_image=r.image, normal_image=r.normals.image,
                camera=camera, normal_grad=r.normals.gradient, normal_aux=r.normals.aux,
                frame_dim=spy.uint2(self._width, self._height), depth_origin=float(depth_origin),
                weight=float(self.config.normal_consistency_weight), **stbn_kwargs)
        if r.distortion_gradient is not None:
            self._dispatch(self._k.distortion, "depth_distortion_grad",
                thread_count=[self._width, self._height, 1],
                target_image=target, dL_dDist=r.distortion_gradient,
                frame_dim=spy.uint2(self._width, self._height),
                weight=float(self.config.depth_distortion_weight), **stbn_kwargs)
        with self._marker_group("depth_points"):
            self._dispatch(self._k.clear, "depth_clear",
                thread_count=[self._width, self._height, 1],
                dL_dM=r.gradient, frame_dim=spy.uint2(self._width, self._height))
            if self._points is None or not 0 <= self._view < len(self._ranges):
                return
            first, count = (int(v) for v in self._ranges[self._view])
            if count == 0:
                return
            self._dispatch(self._k.grad, "depth_points_grad",
                thread_count=[count, 1, 1],
                points=self._points, camera=camera,
                depth_image=r.image, dL_dM=r.gradient,
                first=first, count=count, depth_origin=float(depth_origin),
                weight=float(self.config.depth_points_weight),
                **stbn_kwargs)
