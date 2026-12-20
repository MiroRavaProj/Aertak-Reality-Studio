# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Per-view photometric compensation for the training loss."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import slangpy as spy

from engine.backend.compute.fixed_point import fixed_point_format
from engine.backend.compute.gpu import CommandRecorder
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.passes import ComputePass
from engine.backend.memory.buffers import (
    PPISP_GRID_CELLS,
    PPISP_GRID_CHANNELS,
    PPISP_GRID_SUMS,
    PPISP_PARAMS,
    PpispResources,
)
from engine.config.config import IspConfig

_START_STEP = 100
_WARMUP_STEPS = 100
# Steps between exact recomputations of the running means (float rounding of the sparse updates).
_RECENTRE_EVERY = 256
_WHITE_BALANCE_LR = 0.02
_RESPONSE_LR = 0.002
# The bilateral grid's rate ramps up over this many steps from its start (#76).
_GRID_RAMP_STEPS = 500


def gauge_code(config: IspConfig) -> int:
    return 1 if config.gauge == "gain" else 0


def colour_code(config: IspConfig) -> int:
    return 1 if config.colour == "chroma" else 0


def centred(params: np.ndarray, anchor: np.ndarray | None, gauge: str) -> np.ndarray:
    """Per-view parameters (views, 12) as the ISP uses them: minus the views' mean (exposure in the gain
    gauge: minus log2 of the mean gain), plus the anchor."""
    p = np.asarray(params, np.float64)
    out = p - p.mean(axis=0)
    if gauge == "gain":
        out[:, 0] = p[:, 0] - np.log2(np.mean(np.exp2(p[:, 0])))
    return out + (0.0 if anchor is None else np.asarray(anchor, np.float64))


class Ppisp(ComputePass):
    """Fits the nuisance parameters of the sampled training view."""

    KERNELS = {
        "forward": ("losses/ppisp.slang", "ppispForward"),
        "backward": ("losses/ppisp.slang", "ppispBackward"),
        "backward_grid": ("losses/ppisp.slang", "ppispBackwardGrid"),
        "adam": ("losses/ppisp.slang", "ppispAdamStep"),
        "recentre": ("losses/ppisp.slang", "ppispRecentre"),
        "grid_gradient": ("losses/ppisp.slang", "gridGradient"),
        "grid_adagrad": ("losses/ppisp.slang", "gridAdagradStep"),
        "grid_gauge": ("losses/ppisp.slang", "gridGauge"),
    }

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, *,
                 resources: PpispResources, width: int, height: int,
                 views: Sequence[int], config: IspConfig | None = None) -> None:
        super().__init__(commands, kernels)
        self._r = resources
        self.config = config or IspConfig()
        self._gauge = gauge_code(self.config)
        self._colour = colour_code(self.config)
        self._gradient_dtype = fixed_point_format(kernels.session).dtype
        self._slots = {index: slot for slot, index in enumerate(views)}
        self._visits = [0] * len(views)
        self.set_frame(width, height)
        self._start = np.zeros((len(views), PPISP_PARAMS), np.float32)
        self._anchor = np.zeros(PPISP_PARAMS, np.float32)
        self._grid = self.config.grid

    def set_frame(self, width: int, height: int) -> None:
        """Fit frames of this size from now on (at most the allocated one)."""
        self._threads = [int(width), int(height), 1]
        self._frame_dim = spy.uint2(int(width), int(height))
        self._inv_pixels = 1.0 / (int(width) * int(height))

    @property
    def views(self) -> list[int]:
        """The training view of each slot."""
        return list(self._slots)

    def set_start(self, start: np.ndarray | None = None, anchor: np.ndarray | None = None) -> None:
        """Where each view's parameters begin (views, 12), e.g. from the camera's exposure or a survey-wide
        solve, and the anchor its centred values are moved to; then :meth:`reset`."""
        n = len(self._slots)
        self._start = (np.zeros((n, PPISP_PARAMS), np.float32) if start is None
                       else np.asarray(start, np.float32).reshape(n, PPISP_PARAMS))
        self._anchor = (np.zeros(PPISP_PARAMS, np.float32) if anchor is None
                        else np.asarray(anchor, np.float32).reshape(PPISP_PARAMS))
        self.reset()

    def initial_params(self) -> np.ndarray:
        """The parameter buffer's first contents: the starts, their running mean, the anchor."""
        start = self._start.astype(np.float64)
        mean = start.mean(axis=0) if len(start) else np.zeros(PPISP_PARAMS)
        if self._gauge and len(start):
            mean[0] = np.mean(np.exp2(start[:, 0]))
        return np.concatenate([start, mean[None], self._anchor[None].astype(np.float64)]).astype(np.float32)

    def reset(self) -> None:
        r = self._r
        r.params.storage.copy_from_numpy(self.initial_params().ravel())
        for buffer, dtype in ((r.moments, np.float32), (r.gradients, self._gradient_dtype),
                              (r.grid_cells, np.float32), (r.grid_accumulator, np.float32),
                              (r.grid_gradients, self._gradient_dtype)):
            buffer.storage.copy_from_numpy(np.zeros(tuple(buffer.shape), dtype=dtype))
        self._visits = [0] * len(self._slots)

    def slot(self, view_index: int | None, step: int) -> int | None:
        slot = self._slots.get(view_index) if view_index is not None else None
        if slot is None:
            raise ValueError(f"PPISP requires a training view index, got {view_index}")
        return slot if step >= _START_STEP else None

    def grid_active(self, step: int) -> bool:
        """Whether the bilateral grid takes part in this step (#76): from its start, once the global ISP has
        settled and the splats have a first geometry. Before it the grid is zero, the identity."""
        return self._grid and step >= self.config.grid_start

    def record_forward(self, output: spy.Texture, slot: int, step: int | None = None) -> spy.Texture:
        r = self._r
        self._dispatch(self._k.forward, "ppisp_forward",
            thread_count=self._threads,
            output_image=output, ppisp_image=r.image, params=r.params.storage,
            frame_dim=self._frame_dim, view_slot=slot, num_views=len(self._slots),
            gauge=self._gauge, colour_model=self._colour,
            grid_cells=r.grid_cells.storage, use_grid=int(step is not None and self.grid_active(step)))
        return r.image

    def record_backward(self, output: spy.Texture, gradient: spy.Texture, slot: int,
                        step: int | None = None) -> None:
        r = self._r
        args = dict(output_image=output, image_gradient=gradient, params=r.params.storage,
                    gradients=r.gradients.storage, frame_dim=self._frame_dim,
                    view_slot=slot, num_views=len(self._slots), gauge=self._gauge, colour_model=self._colour)
        if step is not None and self.grid_active(step):
            self._dispatch(self._k.backward_grid, "ppisp_backward_grid", thread_count=self._threads,
                           grid_cells=r.grid_cells.storage, grid_gradients=r.grid_gradients.storage, **args)
        else:
            self._dispatch(self._k.backward, "ppisp_backward", thread_count=self._threads, **args)

    def record_step(self, slot: int, step: int, *, update: bool) -> None:
        r, c = self._r, self.config
        visits = self._visits[slot] + 1
        # Delay the ISP until the splats have begun to fit geometry and opacity.
        warmup = min(1.0, (step - _START_STEP + 1) / _WARMUP_STEPS) if update else 0.0
        self._dispatch(self._k.adam, "ppisp_adam",
            thread_count=[PPISP_PARAMS, 1, 1],
            params=r.params.storage, moments=r.moments.storage, gradients=r.gradients.storage,
            view_slot=slot, num_views=len(self._slots), inv_pixels=self._inv_pixels,
            lr_scale=warmup, visit=visits, gauge=self._gauge,
            lr_chroma=c.chroma_lr if c.colour == "chroma" else _WHITE_BALANCE_LR,
            lr_response=_RESPONSE_LR if c.response else 0.0,
            adagrad=int(c.optimizer == "adagrad"), colour_model=self._colour)
        if self.grid_active(step):
            self._record_grid_step(slot, step, update)
        if update and step % _RECENTRE_EVERY == 0:
            self._dispatch(self._k.recentre, "ppisp_recentre", thread_count=[PPISP_PARAMS, 1, 1],
                           params=r.params.storage, num_views=len(self._slots), gauge=self._gauge)
        if update:
            def commit() -> None:
                self._visits[slot] = visits
            self.commands.after_submit(commit)

    def _record_grid_step(self, slot: int, step: int, update: bool) -> None:
        """The active view's grid: gradient and smoothness, AdaGrad, then the gauge that moves its weighted
        mean into the view's global ISP (after the ISP's own step, so both act on this visit)."""
        r, c = self._r, self.config
        ramp = min(1.0, (step - c.grid_start + 1) / _GRID_RAMP_STEPS) if update else 0.0
        self._dispatch(self._k.grid_gradient, "ppisp_grid_gradient",
            thread_count=[PPISP_GRID_CELLS * PPISP_GRID_SUMS, 1, 1],
            grid_cells=r.grid_cells.storage, grid_gradients=r.grid_gradients.storage,
            grid_step=r.grid_step.storage, view_slot=slot, inv_pixels=self._inv_pixels, tv_weight=c.grid_tv)
        self._dispatch(self._k.grid_adagrad, "ppisp_grid_adagrad",
            thread_count=[PPISP_GRID_CELLS * PPISP_GRID_CHANNELS, 1, 1],
            grid_cells=r.grid_cells.storage, grid_accumulator=r.grid_accumulator.storage,
            grid_step=r.grid_step.storage, view_slot=slot, lr=c.grid_lr * ramp)
        self._dispatch(self._k.grid_gauge, "ppisp_grid_gauge", thread_count=[256, 1, 1],
            grid_cells=r.grid_cells.storage, grid_step=r.grid_step.storage, params=r.params.storage,
            view_slot=slot, num_views=len(self._slots), gauge=self._gauge, colour_model=self._colour)

    def read_grid(self) -> np.ndarray:
        """Every view's grid cells (views, 8, 16, 16, 9): luma bin, y, x, channel. Waits for the GPU."""
        if not self._grid:
            return np.zeros((len(self._slots), 8, 16, 16, PPISP_GRID_CHANNELS), np.float32)
        return self._r.grid_cells.storage.to_numpy().view(np.float32).reshape(
            len(self._slots), 8, 16, 16, PPISP_GRID_CHANNELS).copy()

    def read_params(self) -> np.ndarray:
        """The raw parameter rows (views + 2, 12): views, running mean, anchor. Waits for the GPU."""
        return self._r.params.storage.to_numpy().view(np.float32).reshape(-1, PPISP_PARAMS).copy()

    def appearance(self) -> dict:
        """Each training view's fitted parameters, centred as the ISP uses them, and its visit count."""
        rows = self.read_params()
        n = len(self._slots)
        used = centred(rows[:n], rows[n + 1], self.config.gauge)
        return {"params": used, "visits": list(self._visits), "views": self.views}
