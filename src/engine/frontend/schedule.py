# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Pure per-iteration training schedule: ``TrainingSchedule.events_at(it)`` says which
events fire at iteration ``it``, with no GPU or I/O so its invariants are unit-testable."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from engine.config.config import (
    AdamLRs, AppearanceConfig, IterationContextualVariables, IterationEvents, LossConfig,
)
from engine.config.config import ScheduleConfig
from engine.config.config_types import DensificationMode
from engine.data.colmap import ColmapImageEntry


@dataclass(frozen=True)
class IterationContext:
    step_number: int
    camera_index: int
    camera_entry: ColmapImageEntry
    learning_rates: AdamLRs
    events: IterationEvents
    iteration_contextual_variables: IterationContextualVariables


class TrainingSchedule:

    def __init__(self, cfg: ScheduleConfig) -> None:
        self._cfg = cfg
        self._last_structure: int | None = None

    @property
    def config(self) -> ScheduleConfig:
        return self._cfg

    def events_at(self, it: int) -> IterationEvents:
        c = self._cfg

        do_densify = (c.densify_mode != DensificationMode.NONE
                  and c.densify_from < it <= c.densify_to
                      and (it - c.densify_from) % c.densify_every == 0)
        do_opacity_reset = self.resets_at(it)
        # Reset wins: a reset iter never also densifies.
        if do_densify and do_opacity_reset:
            do_densify = False
        # The first densify tick at or after each multiple of sad_structure_every: scaled schedules start their
        # ticks off the hundreds (densify_from 130: 230, 330, ...), and would otherwise never land on one (#66).
        period = c.sad_structure_every
        do_structure = (c.densify_mode == DensificationMode.STRUCTURE_AWARE
                        and do_densify and it // period != (it - c.densify_every) // period)

        do_preview = False
        if c.preview_every > 0:
            # A preview follows its scheduled tick by 350 steps after reset, otherwise 50.
            do_preview = it == c.iterations or any(
                tick > 0 and tick % c.preview_every == 0
                and (not c.iterations or tick < c.iterations)
                and it - tick == (350 if self.resets_at(tick, windowed=False) else 50)
                for tick in (it - 50, it - 350))

        if c.render_all_every > 0:
            do_render_all = (it % c.render_all_every == 0) or (it == c.iterations)
        else:
            do_render_all = do_preview and c.render_all_on_preview

        do_log = (c.log_every > 0
                  and ((it % c.log_every == 0) or (it == 1) or (it == c.iterations)))
        do_eval = ((c.eval_every > 0 and (it % c.eval_every == 0))
                   or (it in c.eval_iters))
        do_psnr = (c.psnr_curve_enabled
                   and ((it + 1) % max(1, c.psnr_curve_every) == 0))
        do_morton = (c.morton_every > 0 and it % c.morton_every == 0
                     and not do_densify)
        mip_after_densify = c.mip_enabled and do_densify
        mip_periodic = (c.mip_enabled and it > c.densify_to and it % 100 == 0
                        and (it < c.optimization_steps - 100 or (c.until_convergence and it > c.optimization_steps)))
        after_reset = do_densify and self._reset_in_window(it)
        blend_prune = (do_densify and c.prune_blend_weight > 0.0
                       and it >= c.blend_prune_start
                       and not after_reset)

        return IterationEvents(
            iteration=it,
            densify=do_densify,
            opacity_reset=do_opacity_reset,
            structure=do_structure,
            preview=do_preview,
            render_all=do_render_all,
            log=do_log,
            eval=do_eval,
            psnr_curve=do_psnr,
            morton=do_morton,
            mip_after_densify=mip_after_densify,
            mip_periodic=mip_periodic,
            blend_prune=blend_prune,
            after_reset=after_reset,
        )

    def densify_ticks(self) -> list[int]:
        """Every densify tick of the run, in order (a reset replaces its tick)."""
        c = self._cfg
        if c.densify_mode == DensificationMode.NONE or c.densify_every <= 0:
            return []
        first = c.densify_from + c.densify_every
        return [it for it in range(first, c.densify_to + 1, c.densify_every) if not self.resets_at(it)]

    def last_structure_tick(self) -> int:
        """The last step with a structure pass (0 when none): structure scores after it are never read."""
        if self._last_structure is None:
            c = self._cfg
            self._last_structure = 0
            if c.densify_mode == DensificationMode.STRUCTURE_AWARE and c.densify_every > 0:
                for it in range(c.densify_to, c.densify_from, -1):
                    if (it - c.densify_from) % c.densify_every == 0 and self.events_at(it).structure:
                        self._last_structure = it
                        break
        return self._last_structure

    def resets_at(self, it: int, windowed: bool = True) -> bool:
        """Whether the opacity resets at ``it``. ``windowed=False`` leaves out the densify window, as the
        preview delay always did. --opacity-control reg never resets; both resets once, at the first
        multiple of reset_every in the window."""
        c = self._cfg
        if c.reset_every <= 0 or c.opacity_control == "reg" or it <= 0 or it % c.reset_every:
            return False
        if c.opacity_control == "both" and it != self.first_reset():
            return False
        return not windowed or c.densify_from <= it <= c.densify_to

    def first_reset(self) -> int:
        """The first reset step of the window (0 when none fits in it)."""
        c = self._cfg
        if c.reset_every <= 0:
            return 0
        first = c.reset_every * max(1, -(-c.densify_from // c.reset_every))
        return first if first <= c.densify_to else 0

    def _reset_in_window(self, it: int) -> bool:
        """Whether an opacity reset fired during the densify window ending at
        ``it`` (a reset replaces its tick, so that window spans two intervals)."""
        c = self._cfg
        if c.reset_every <= 0:
            return False
        last_reset = (it - 1) // c.reset_every * c.reset_every
        return (last_reset > 0 and last_reset >= it - c.densify_every
                and self.resets_at(last_reset))

class LearningRateSchedule:
    """Each step's Adam learning rates. The mean LR decays log-linearly to 1% over ``mean_steps``
    (in scene-extent units); scale and rotation go log-linearly from ``scale_rotation_decay[0]``
    to ``[1]`` times their base over the run, and the scale LR also to ``scale_final_ratio`` times itself."""

    def __init__(self, base: AdamLRs, extent: float, mean_steps: int, iterations: int,
                 scale_rotation_decay: tuple[float, float], mean_start_scale: float = 1.0,
                 scale_final_ratio: float = 1.0) -> None:
        self._base = base
        self._mean_init = max(base.mean * extent * mean_start_scale, base.mean * 1e-2 * extent)
        self._mean_final = base.mean * 1e-2 * extent
        self._mean_first: dict[bool, float] = {}
        self._mean_steps = mean_steps
        self._iterations = iterations
        self._scale_rotation_decay = scale_rotation_decay
        self._scale_final_ratio = scale_final_ratio

    def at(self, step: int) -> AdamLRs:
        first, last = self._scale_rotation_decay
        factor = _log_lerp(first, last, step, self._iterations)
        # Exactly 1 at a ratio of 1, so the default stays bit for bit.
        scale_decay = _log_lerp(1.0, self._scale_final_ratio, step, self._iterations)
        return replace(self._base,
                       mean=_log_lerp(self._mean_init, self._mean_final, step, self._mean_steps),
                       scale=self._base.scale * factor * scale_decay,
                       rot=self._base.rot * factor)

    def mean_ratio(self, rates: AdamLRs, short: bool = False) -> float:
        """The position learning rate of ``rates`` over that of the run's first step (with the short recipe when
        ``short``): 1 at the start, falling with the schedule. Dimensionless, so the exploration noise (#72) cools
        with it at any model size."""
        if short not in self._mean_first:
            first = self.at(0)
            if short:
                first, _ = self.short_objective(1, first, LossConfig())
            self._mean_first[short] = float(first.mean)
        first = self._mean_first[short]
        return float(rates.mean / first) if first > 0.0 else 0.0

    def short_objective(self, step: int, rates: AdamLRs, loss: LossConfig) -> tuple[AdamLRs, LossConfig]:
        """Apply the short training recipe to the scheduled rates and base loss (one-based step)."""
        step = min(step, self._iterations)
        progress = (step - 1) / self._iterations
        phase = max(0.0, (step / self._iterations - 0.73) / (1 - 0.73))
        weight = 0.5 - 0.5 * math.cos(math.pi * phase)
        geometry, appearance = 0.08 ** weight, 0.6 ** weight
        color_decay = 0.3 ** progress
        rates = replace(rates, mean=2 * rates.mean * geometry, scale=rates.scale * geometry,
                        rot=rates.rot * 3 * (1 / 6) ** progress * geometry,
                        opacity=rates.opacity * 0.7 * color_decay * appearance,
                        color=rates.color * color_decay * appearance, sh_rest=rates.sh_rest * color_decay * appearance)
        return rates, replace(loss, l2_weight=loss.l2_weight * (1 + 1.5 * weight))


class ConvergenceMonitor:
    """Check a fixed training-camera panel after population and SH capacity have settled."""

    def __init__(self, train_indices: list[int], ready_step: int):
        size = len(train_indices)
        self.cameras = [train_indices[i] for i in np.linspace(0, size - 1, min(8, size), dtype=int)]
        self.interval = max(100, 4 * size)
        self.first = max(ready_step, 1)
        self.reference = -math.inf
        self.stale_checks = 0

    def due(self, step: int) -> bool:
        return step >= self.first and (step - self.first) % self.interval == 0

    def observe(self, psnr: float) -> bool:
        if not math.isfinite(psnr):
            raise ValueError("Training-view convergence score is nonfinite.")
        if psnr >= self.reference + 0.05:
            self.reference = psnr
            self.stale_checks = 0
        else:
            self.stale_checks += 1
        return self.stale_checks >= 3


def _log_lerp(start: float, end: float, step: int, steps: int) -> float:
    """``start`` at step 0 to ``end`` at ``steps``, log-linearly; clamped outside."""
    t = min(max(step / max(steps, 1), 0.0), 1.0)
    return float(np.exp(np.log(start) * (1.0 - t) + np.log(end) * t))


class ExtinctionHardnessSchedule:
    
    def __init__(self, target: float, warmup: int) -> None:
        self._target = float(target)
        self._warmup = int(warmup)
        self._first_densify_it: int | None = None

    @property
    def target(self) -> float:
        return self._target

    def notify_first_densification(self, iteration: int) -> None:
        if self._first_densify_it is None:
            self._first_densify_it = iteration

    def at(self, step: int) -> float:
        first = self._first_densify_it
        if self._target <= 1.0 or self._warmup < 0:
            return self._target
        if first is None or step <= first:
            return 1.0
        if self._warmup == 0:
            return self._target
        t = min((step - first) / self._warmup, 1.0)
        # Log-linear 1 -> target (== target**t, since log(1) = 0).
        return float(np.exp(np.log(self._target) * t))

class StbnDensitySchedule:

    def __init__(self, target_fraction: float, warmup: int) -> None:
        self._target = float(target_fraction)
        self._warmup = int(warmup)

    @property
    def target(self) -> float:
        return self._target

    def at(self, step: int) -> float:
        if self._target >= 1.0 or self._warmup <= 0:
            return self._target
        t = min(max((step - 1) / self._warmup, 0.0), 1.0)
        return float(np.exp(np.log(self._target) * t))


class AppearanceSchedule:

    def __init__(self, appearanceConfig: AppearanceConfig) -> None:
        self.appearanceConfig = appearanceConfig

    def at(self, step: int) -> int:
        if self.appearanceConfig.sh_degree <= 0:
            return 0
        return min(self.appearanceConfig.sh_degree, step // self.appearanceConfig.band_interval)
