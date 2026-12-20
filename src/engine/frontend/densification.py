# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Densification controller: executes one densify tick per call, keeping its ordering invariants
(tracking clears before Morton, eta carry on filler ticks, mip recompute after count change)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from engine.backend.densify.peak import adapt_dead_weight, dead_splat_stats
from engine.backend.densify.recycle import (
    SPLIT_RULE_IDS,
    RecycleTick,
    budget_factor,
    churn_rate,
    split_opacity,
    to_factor,
)
from engine.backend.densify.view_size import format_view_size_statistics, pipeline_view_size_statistics
from engine.config.config import LARGE_SPLAT_PER_EXTENT, DeadSplatConfig, RecycleConfig
from engine.config.config_types import DensificationMode

if TYPE_CHECKING:
    import argparse
    from collections.abc import Sequence

    from engine.backend.render.pipeline import TrainingPipeline
    from engine.frontend.schedule import ExtinctionHardnessSchedule, IterationEvents
    from engine.frontend.queue_limiter import QueueLimiter


@dataclass
class DensifyOutcome:
    """Result of one densify tick, reported by :meth:`TrainingReporter.report_densify`."""

    iteration: int
    count: int
    kind: str
    stats: dict


class DensificationController:
    """Owns simple/structure densification plus bookkeeping."""

    def __init__(
        self,
        *,
        pipeline: "TrainingPipeline",
        args: "argparse.Namespace",
        densify_mode: DensificationMode,
        densify_cfg,
        structure_cfg,
        extent: float,
        center,
        image_width: int,
        image_height: int,
        morton_world_min,
        morton_world_max,
        extinction_hardness_schedule: "ExtinctionHardnessSchedule",
        queue_limiter: "QueueLimiter",
        dead_splats: DeadSplatConfig | None = None,
        epoch_steps: int = 1,
        recycle: RecycleConfig | None = None,
        densify_ticks: Sequence[int] = (),
        initial_count: int = 0,
        optimization_steps: int = 0,
        view_pixels: float | None = None,
    ) -> None:
        """``view_pixels``: the pixels of a training view on average (default width x height)."""
        self._pipeline = pipeline
        self._args = args
        self._densify_mode = densify_mode
        self._densify_cfg = densify_cfg
        self._structure_cfg = structure_cfg
        self._extent = extent
        self._center = center
        self._view_pixels = float(image_width * image_height) if view_pixels is None else float(view_pixels)
        self._morton_world_min = morton_world_min
        self._morton_world_max = morton_world_max
        self._extinction_hardness_schedule = extinction_hardness_schedule
        self._queue_limiter = queue_limiter
        self._dead = dead_splats or DeadSplatConfig()
        self._epoch_steps = max(int(epoch_steps), 1)
        # The dead-splat floor on the peak (#68), adapted tick by tick.
        self.dead_floor = self._dead.weight
        # The split rule and dead-splat recycling (#69).
        self._recycle = recycle or RecycleConfig()
        self._densify_ticks = tuple(int(t) for t in densify_ticks)
        self._initial_count = int(initial_count)
        self._optimization_steps = int(optimization_steps) or int(getattr(args, "iters", 0) or 0)
        self._recycle_factors: tuple[int, int] | None = None   # (churn, budget) in 1/4096, set on the first tick

    def run(self, it: int, ev: "IterationEvents", cur_n_gaussians: int) -> DensifyOutcome:
        """Execute one densify tick and return its outcome; reporting is the caller's job."""
        pipeline = self._pipeline
        args = self._args
        mode = self._densify_mode
        densify_cfg = self._densify_cfg
        structure_cfg = self._structure_cfg
        extent = self._extent
        morton_world_min = self._morton_world_min
        morton_world_max = self._morton_world_max
        extinction_hardness_schedule = self._extinction_hardness_schedule
        queue_limiter = self._queue_limiter
        do_structure_step = ev.structure

        # The first densify starts the extinction-hardness ramp (held at 1.0 until then).
        extinction_hardness_schedule.notify_first_densification(it)

        stats = {}
        if pipeline.view_size_config.stats:
            # Debug (--view-size-stats): the window that ends here, before the clip changes it.
            pipeline.runtime.wait_for_idle()
            view_stats = pipeline_view_size_statistics(pipeline)
            print(format_view_size_statistics(it, view_stats), flush=True)
        dead_test = self._arm_dead_test(it, ev)

        sad_carry_eta = (mode == DensificationMode.STRUCTURE_AWARE
                         and not do_structure_step)
        # Per megapixel, so the floor is the same image fraction at every resolution.
        min_blend_weight = (args.prune_blend_weight * self._view_pixels / 1e6
                            if ev.blend_prune else 0.0)

        # The big-scale prune waits for the first reset, so the initial blobs split first. Without resets
        # (--opacity-control reg) it waits as long after the window opens.
        scale_prune_after = (args.densify_from + args.reset_every
                             if getattr(args, "opacity_control", "reset") == "reg" else args.reset_every)
        if self._recycle.long_axis:
            pipeline.simple_densifier.set_split(SPLIT_RULE_IDS["long-axis"],
                                                split_opacity(it, self._optimization_steps))
        if do_structure_step:
            stats = pipeline.structure_densifier.densify(structure_cfg, min_blend_weight)
        elif mode == DensificationMode.STRUCTURE_AWARE:
            allow_scale_prune = it > scale_prune_after
            stats = pipeline.simple_densifier.run(
                densify_cfg,
                grad_thresh=args.grad_thresh,
                scale_thresh=extent * args.grow_scale3d,
                prune_big_scale=extent * args.prune_scale3d,
                scene_extent=extent,
                scene_center=self._center,
                allow_scale_prune=allow_scale_prune,
                carry_eta=True,
                min_blend_weight=min_blend_weight,
            )
        elif mode == DensificationMode.SIMPLE:
            allow_scale_prune = it > scale_prune_after
            recycle_tick = self._recycle_tick(it, cur_n_gaussians)
            stats = pipeline.simple_densifier.run(
                densify_cfg,
                grad_thresh=args.grad_thresh,
                scale_thresh=extent * args.grow_scale3d,
                prune_big_scale=extent * args.prune_scale3d,
                scene_extent=extent,
                scene_center=self._center,
                allow_scale_prune=allow_scale_prune,
                min_blend_weight=min_blend_weight,
                recycle=recycle_tick,
            )
            if recycle_tick is not None:
                stats = {**stats, **self._finish_recycle(it)}
        if pipeline.last_submit_id:
            queue_limiter.record(pipeline.last_submit_id)
        if dead_test is not None:
            stats = {**stats, **self._finish_dead_test(it, ev, dead_test)}
        commands = pipeline.commands
        with commands.recording("densify_tracking"), commands.marker_group("densify_tracking"):
            pipeline.densify_stats.clear()
            if mode == DensificationMode.STRUCTURE_AWARE and not sad_carry_eta:
                pipeline.structure_densifier.clear_scores()

        pipeline.morton.reorder(morton_world_min, morton_world_max,
                             carry_eta=sad_carry_eta)
        if pipeline.last_submit_id:
            queue_limiter.record(pipeline.last_submit_id)

        if ev.mip_after_densify:
            pipeline.mip_filter.compute()
            if pipeline.last_submit_id:
                queue_limiter.record(pipeline.last_submit_id)

        if stats.get("final_count") is not None:
            cur_n_gaussians = stats["final_count"]
        kind = "structure" if do_structure_step else (
            "absgs" if mode == DensificationMode.STRUCTURE_AWARE else "densify")

        return DensifyOutcome(
            iteration=it, count=cur_n_gaussians, kind=kind, stats=stats)

    def recycle_factors(self, live: int) -> tuple[int, int]:
        """(churn c, budget g) in 1/4096 for every recycling tick of the run; g is 0 when growth follows the
        threshold. g reaches the capacity at the last growth tick from the initial count (#69)."""
        if self._recycle_factors is None:
            cfg = self._recycle
            g = 0.0
            if cfg.budget:
                ticks = max(len(self._densify_ticks), 1)
                initial = self._initial_count or live
                g = cfg.budget_factor or budget_factor(int(self._pipeline.max_splats), initial, ticks)
            churn = cfg.churn or churn_rate(g if g > 0.0 else 1.0)
            self._recycle_factors = (to_factor(churn), to_factor(g))
            print(f"[recycle] growth {cfg.growth}: churn {churn:.3f} of the splats per tick"
                  + (f", budget factor {g:.4f} per tick" if g > 0.0 else ""), flush=True)
        return self._recycle_factors

    def _recycle_tick(self, it: int, live: int) -> RecycleTick | None:
        """This tick's recycling parameters, or None when the run prunes and compacts as before."""
        cfg = self._recycle
        if not cfg.recycles:
            return None
        churn, budget = self.recycle_factors(live)
        args = self._args
        last = max(self._densify_ticks) if self._densify_ticks else 0
        compact = it >= last if last else it + int(args.densify_every) > int(args.densify_to)
        return RecycleTick(
            churn=churn, budget=budget, split_rule=SPLIT_RULE_IDS[cfg.split_rule],
            split_opacity=split_opacity(it, self._optimization_steps), seed=int(getattr(args, "seed", 0)),
            step=int(it), compact=compact)

    def _finish_recycle(self, it: int) -> dict:
        """Read the tick's counts back (one small read after the tick) and log them."""
        pipeline = self._pipeline
        pipeline.runtime.wait_for_submit(pipeline.last_submit_id)
        plan = pipeline.simple_densifier.read_recycle_plan()
        count = int(pipeline.primitives.count())
        print(plan.line(it, count), flush=True)
        return {"final_count": count, "recycle_relocated": plan.relocated, "recycle_added": plan.added,
                "recycle_dead": plan.dead, "recycle_eligible": plan.eligible, "recycle_events": plan.events}

    def _arm_dead_test(self, it: int, ev: "IterationEvents") -> dict | None:
        """Arm the dead-splat test for this tick (#68); returns what it was armed with, or None when off."""
        dead, pipeline = self._dead, self._pipeline
        tracker = pipeline.peak
        if not dead.enabled or tracker is None or not tracker.carries:
            return None
        step = pipeline.iteration
        stale_steps = round(dead.after_epochs * self._epoch_steps)
        # The tick after a reset skips the peak rule: the reset itself lowered every peak.
        floor = self.dead_floor if dead.weight > 0.0 and not ev.after_reset else 0.0
        armed = {"step": step, "floor": floor, "stale_steps": stale_steps, "stats": None,
                 "prunes": dead.prunes}
        if dead.stats:
            armed["stats"] = self._measure(step, stale_steps)
        if dead.prunes:   # --dead-splat-stats alone removes nothing
            tracker.arm_tick(min_weight=floor, stale_steps=stale_steps)
            for densifier in (pipeline.simple_densifier, pipeline.structure_densifier):
                if densifier is not None:
                    densifier.set_tick_step(step)
        return armed

    def _measure(self, step: int, stale_steps: int) -> dict:
        """Phase 1: what the test would remove on this tick, before anything is (one readback)."""
        pipeline = self._pipeline
        tracker = pipeline.peak
        tracker.rebase_now(step)
        records = pipeline.primitives.read()
        peaks, last = tracker.read(records.shape[0])
        if not tracker.tracks_peak:
            peaks = np.ones(records.shape[0], np.float32)
        floor = self.dead_floor if self._dead.weight > 0.0 else 0.05
        report = dead_splat_stats(
            peaks, last, records["opacity"], records["log_scale"], step=step, floor=floor,
            stale_steps=stale_steps or 2 * self._epoch_steps, t_opacity=float(self._args.t_opacity),
            large_scale=LARGE_SPLAT_PER_EXTENT * float(self._extent))
        print(report.line(step, floor), flush=True)
        return {f"dead_stats_{key}": value for key, value in report.record().items()}

    def _finish_dead_test(self, it: int, ev: "IterationEvents", armed: dict) -> dict:
        """Read the tick's dead counts back and adapt the floor for the next tick."""
        if not armed["prunes"]:
            return dict(armed["stats"] or {})
        pipeline = self._pipeline
        pipeline.runtime.wait_for_submit(pipeline.last_submit_id)
        by_weight, by_stale, not_finite = (int(v) for v in pipeline.peak.read_dead_counts())
        live = int(pipeline.buffers.densification.pre_count.storage.to_numpy().view(np.uint32)[0])
        floor = armed["floor"]
        if self._dead.weight > 0.0 and floor > 0.0:
            self.dead_floor = adapt_dead_weight(
                self.dead_floor, by_weight, live, start=self._dead.weight,
                max_fraction=self._dead.max_dead_fraction, lowest=self._dead.min_weight)
        if by_weight or by_stale or not_finite:
            print(f"iter {it}: dead splats pruned: {by_weight:,} by peak < {floor:.4f}, "
                  f"{by_stale:,} not rendered, {not_finite:,} not finite, of {live:,}", flush=True)
        return {"dead_by_weight": by_weight, "dead_not_rendered": by_stale, "dead_not_finite": not_finite,
                "dead_floor": floor, "dead_floor_next": self.dead_floor, **(armed["stats"] or {})}
