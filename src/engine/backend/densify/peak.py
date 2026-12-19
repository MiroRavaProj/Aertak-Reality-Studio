# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Per-splat peak contribution with a half-life, and the dead-splat test it drives (#68).

The backward keeps, per splat, the largest blend weight alpha * T it reached on any pixel, decayed with a
half-life of one epoch, and the last step it rendered the splat. A densify tick prunes the splats that are
never the main contribution to any pixel, or that no view rendered for a while (shaders/densify/dead_splat.slang).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import slangpy as spy

from engine.backend.compute.gpu import CommandRecorder
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.passes import ComputePass
from engine.backend.memory.buffers import DEAD_RULES, DensificationResources, PrimitiveStorage

_PEAK = "densify/peak_weight.slang"

# Past this many half-lives since the base the stored peaks are rescaled: alpha * T <= 1, so W stays below
# 2^24 and keeps full float precision. Every densify tick rebases too.
REBASE_HALF_LIVES = 24.0


class PeakWeightClock:
    """W is stored as w * 2^((step - base) / half_life); the true value is W * 2^(-(step - base) / half_life)."""

    def __init__(self, half_life_steps: float) -> None:
        self.half_life = max(float(half_life_steps), 1.0)
        self.base: int | None = None

    @property
    def started(self) -> bool:
        return self.base is not None

    def start(self, step: int) -> None:
        self.base = int(step)

    def step_scale(self, step: int) -> float:
        """The factor a contribution at ``step`` is stored with."""
        return 2.0 ** ((step - self.base) / self.half_life)

    def due_for_rebase(self, step: int) -> bool:
        return (step - self.base) / self.half_life > REBASE_HALF_LIVES

    def rebase(self, step: int) -> float:
        """Move the base to ``step``; returns the factor that brings the stored values to true ones."""
        factor = 2.0 ** (-(step - self.base) / self.half_life)
        self.base = int(step)
        return factor


def adapt_dead_weight(floor: float, dead_by_weight: int, live: int, *, start: float,
                      max_fraction: float = 0.02, lowest: float = 0.005) -> float:
    """The floor for the next tick. Where more than ``max_fraction`` of the splats die by their peak, every
    splat weighs little (fog, glass, thin foliage) and there are few to spare: back off. Otherwise creep
    back up to ``start``."""
    fraction = dead_by_weight / max(live, 1)
    if fraction > max_fraction:
        factor = max(math.sqrt(max_fraction / fraction), 0.5)
    else:
        factor = 1.1
    return min(max(floor * factor, min(lowest, start)), start)


def dead_test_off() -> dict:
    """The decide kernels' ``dead_test`` with every rule off (nothing is read)."""
    return {"min_weight": 0.0, "stale_steps": 0, "step": 0, "enabled": 0}


@dataclass
class DeadSplatStats:
    """Phase 1 of #68: what the test would remove, before anything is."""
    live: int
    by_opacity: int
    by_weight: int
    by_stale: int
    not_finite: int
    weight_p10: float
    weight_p50: float
    weight_p90: float
    large: int
    large_faint: int

    def line(self, step: int, floor: float) -> str:
        share = 100.0 / max(self.live, 1)
        return (f"[dead-splats] iter {step}: {self.live:,} splats; dead by opacity {self.by_opacity * share:.1f}%, "
                f"peak < {floor:.3f} {self.by_weight * share:.1f}%, not rendered {self.by_stale * share:.1f}%, "
                f"not finite {self.not_finite * share:.2f}%; peak p10/p50/p90 {self.weight_p10:.3f}/"
                f"{self.weight_p50:.3f}/{self.weight_p90:.3f}; large splats {self.large * share:.1f}%, "
                f"of them faint (peak < 0.05) {100.0 * self.large_faint / max(self.large, 1):.1f}%")

    def record(self) -> dict:
        return {key: value for key, value in vars(self).items()}


def dead_splat_stats(weights: np.ndarray, last_rendered: np.ndarray, opacity_logits: np.ndarray,
                     log_scales: np.ndarray, *, step: int, floor: float, stale_steps: int,
                     t_opacity: float, large_scale: float) -> DeadSplatStats:
    """Counts by the rules in their order (a splat counts once), and the peak's spread.

    ``large_scale`` is a world length relative to the scene (``LARGE_SPLAT_PER_EXTENT * extent``)."""
    weights = np.asarray(weights, np.float64)
    live = int(weights.shape[0])
    opacity = 1.0 / (1.0 + np.exp(-np.asarray(opacity_logits, np.float64)))
    log_scales = np.asarray(log_scales, np.float64).reshape(live, 3)
    finite = np.isfinite(log_scales).all(axis=1)
    by_opacity = opacity < t_opacity
    alive = ~by_opacity
    not_finite = alive & ~finite
    alive &= finite
    by_weight = alive & (weights < floor) if floor > 0.0 else np.zeros(live, bool)
    alive &= ~by_weight
    last = np.asarray(last_rendered, np.int64)
    stale = (step >= last) & (step - last >= stale_steps) if stale_steps > 0 else np.zeros(live, bool)
    by_stale = alive & stale
    large = finite & (np.exp(np.where(finite[:, None], log_scales, 0.0)).max(axis=1) > large_scale)
    spread = np.percentile(weights, (10, 50, 90)) if live else np.zeros(3)
    return DeadSplatStats(
        live=live, by_opacity=int(by_opacity.sum()), by_weight=int(by_weight.sum()),
        by_stale=int(by_stale.sum()), not_finite=int(not_finite.sum()),
        weight_p10=float(spread[0]), weight_p50=float(spread[1]), weight_p90=float(spread[2]),
        large=int(large.sum()), large_faint=int((large & (weights < 0.05)).sum()))


class PeakTracker(ComputePass):
    """Owns the peak clock, the tracking kernels, and the per-tick test parameters.

    ``tracks_peak`` / ``tracks_rendered`` say which buffers are allocated at full size; when neither is,
    nothing is ever dispatched and the backward and the decide kernels see their rules off.
    """

    KERNELS = {
        "init": (_PEAK, "initPeak"),
        "rescale": (_PEAK, "rescalePeak"),
        "inherit": (_PEAK, "inheritPeak"),
        "scale_for_opacity": (_PEAK, "scalePeakForOpacity"),
        "clear_uint": ("optimizers/grad_utils.slang", "clearUintBuffer"),
    }

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, *,
                 primitive: PrimitiveStorage, resources: DensificationResources, capacity: int,
                 half_life_steps: float = 1.0) -> None:
        super().__init__(commands, kernels)
        self._primitive = primitive
        self._resources = resources
        self._capacity = capacity
        self.tracks_peak = resources.peak_weight.storage.size >= 4 * capacity
        self.tracks_rendered = resources.last_rendered.storage.size >= 4 * capacity
        self.clock = PeakWeightClock(half_life_steps)
        self._rendered_started = False
        self._tick: dict | None = None

    @property
    def carries(self) -> bool:
        """Whether slot permutations and splits must carry the tracking buffers."""
        return self.tracks_peak or self.tracks_rendered

    def set_half_life(self, steps: float) -> None:
        """One epoch: the number of training photos at batch size 1."""
        self.clock = PeakWeightClock(steps)

    def reset(self) -> None:
        """Start over (after the splats were replaced wholesale): the next tracked step seeds again."""
        self.clock = PeakWeightClock(self.clock.half_life)
        self._rendered_started = False
        self._tick = None

    def buffers(self) -> dict:
        r = self._resources
        return {"peak_weight": r.peak_weight.storage, "last_rendered": r.last_rendered.storage}

    def begin_step(self, step: int, *, track_peak: bool, track_rendered: bool) -> dict:
        """Seed or rebase as this step needs, inside the step's recording; returns the backward's kwargs."""
        track_peak = track_peak and self.tracks_peak
        track_rendered = track_rendered and self.tracks_rendered
        init_peak = track_peak and not self.clock.started
        init_rendered = track_rendered and not self._rendered_started
        if init_peak or init_rendered:
            self._dispatch(self._k.init, "peak_init",
                thread_count=[self._capacity, 1, 1],
                gaussians=self._primitive.values.storage,
                num_gaussians_counter=self._primitive.active_count.storage,
                **self.buffers(),
                init_peak=int(init_peak), init_rendered=int(init_rendered),
                rendered_step=max(int(step) - 1, 0))
            if init_peak:
                self.clock.start(step)
            self._rendered_started |= init_rendered
        elif track_peak and self.clock.due_for_rebase(step):
            self._rescale(self.clock.rebase(step))
        return {
            **self.buffers(),
            "track_peak": int(track_peak),
            "track_rendered": int(track_rendered),
            "peak_step_scale": float(self.clock.step_scale(step)) if track_peak else 1.0,
            "render_step": int(step),
        }

    def arm_tick(self, *, min_weight: float, stale_steps: int) -> None:
        """Run the dead test on the next densify tick (rule 2 off at ``min_weight`` 0, rule 3 at 0 steps)."""
        self._tick = {"min_weight": float(min_weight) if self.tracks_peak else 0.0,
                      "stale_steps": int(stale_steps) if self.tracks_rendered else 0}

    def record_tick(self, step: int) -> dict:
        """Inside a densify tick, before its decide kernel: rebase the peaks to true values, clear the
        counters, and return the decide kernels' ``dead_test`` and buffers."""
        r = self._resources
        kwargs = {"peak_weight": r.peak_weight.storage, "last_rendered": r.last_rendered.storage,
                  "dead_count": r.dead_count.storage}
        tick, self._tick = self._tick, None
        if tick is None:
            return {**kwargs, "dead_test": dead_test_off()}
        if self.tracks_peak and self.clock.started:
            factor = self.clock.rebase(step)
            if factor != 1.0:
                self._rescale(factor)
        min_weight = tick["min_weight"] if self.clock.started else 0.0
        self._dispatch(self._k.clear_uint, "dead_count_clear",
            thread_count=[DEAD_RULES, 1, 1], buffer=r.dead_count.storage, count=DEAD_RULES)
        return {**kwargs, "dead_test": {
            "min_weight": min_weight, "stale_steps": tick["stale_steps"] if self._rendered_started else 0,
            "step": int(step), "enabled": 1}}

    def rebase_now(self, step: int) -> None:
        """Bring the peaks to true values in a submission of their own and wait (to read them back)."""
        if self.tracks_peak and self.clock.started:
            with self._commands.recording("peak_rebase"):
                factor = self.clock.rebase(step)
                if factor != 1.0:
                    self._rescale(factor)
            self._commands.runtime.wait_for_submit(self._commands.last_submit_id)

    def read_dead_counts(self) -> np.ndarray:
        """[by peak, not rendered, not finite] of the last tick; the caller has waited for it."""
        return np.frombuffer(self._resources.dead_count.storage.to_numpy().tobytes(),
                             dtype=np.uint32)[:DEAD_RULES].astype(np.int64)

    def read(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        """True peaks (right after a tick's rebase) and last rendered steps of the first ``count`` splats."""
        r = self._resources
        peaks = np.frombuffer(r.peak_weight.storage.to_numpy().tobytes(), dtype=np.float32)
        last = np.frombuffer(r.last_rendered.storage.to_numpy().tobytes(), dtype=np.uint32)
        return peaks[:count].copy(), last[:count].copy()

    def inherit(self, tail_offsets: spy.Tensor, split_peak_scale: float = 1.0) -> None:
        """Children take their parent's values; right after a split, while the scan still holds.

        ``split_peak_scale`` is the opacity factor of a SPLIT's halves (k of the long-axis split, #69): the
        parent's peak is scaled by it in both slots. 1 leaves the peaks as they are."""
        if not self.carries:
            return
        r = self._resources
        self._dispatch(self._k.inherit, "peak_inherit",
            thread_count=[self._capacity, 1, 1],
            tail_offsets=tail_offsets.storage,
            pre_count_buf=r.pre_count.storage,
            post_count_buf=r.post_count.storage,
            **self.buffers(),
            action=r.actions.storage,
            carry_peak=int(self.tracks_peak), carry_rendered=int(self.tracks_rendered),
            split_peak_scale=float(split_peak_scale),
            max_splats=self._capacity)

    def permute(self, arena, kernel, marker: str, live_count: spy.Tensor, **permutation) -> None:
        """Carry the tracking buffers through a compaction or a Morton re-sort, as one SoA plane each."""
        r = self._resources
        if self.tracks_peak:
            arena.reorder_planes(r.peak_weight, kernel, f"{marker}_peak", 1, live_count, **permutation)
        if self.tracks_rendered:
            arena.reorder_planes(r.last_rendered, kernel, f"{marker}_rendered", 1, live_count, **permutation)

    def scale_for_opacity(self, reset_value: float, mode: int) -> None:
        """Before an opacity reset or cap: the peaks follow the opacity they were earned with."""
        if not (self.tracks_peak and self.clock.started):
            return
        self._dispatch(self._k.scale_for_opacity, "peak_scale_for_opacity",
            thread_count=[self._capacity, 1, 1],
            gaussians=self._primitive.values.storage,
            num_gaussians_counter=self._primitive.active_count.storage,
            peak_weight=self._resources.peak_weight.storage,
            reset_value=float(reset_value), mode=int(mode))

    def _rescale(self, factor: float) -> None:
        self._dispatch(self._k.rescale, "peak_rescale",
            thread_count=[self._capacity, 1, 1],
            num_gaussians_counter=self._primitive.active_count.storage,
            peak_weight=self._resources.peak_weight.storage,
            factor=float(factor))
