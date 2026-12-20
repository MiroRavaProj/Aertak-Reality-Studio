# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Reference 3DGS densification: gradient-driven clone/split, then prune and compact."""

from __future__ import annotations

import slangpy as spy

from engine.backend.densify.densifier import Densifier
from engine.backend.densify.recycle import RecycleTick
from engine.config.config import RECYCLE_MIN_OPACITY

_RECYCLE = "densify/recycle.slang"
_RECYCLE_KEYS = "densify/recycle_keys.slang"


class SimpleDensifier(Densifier):
    """One wait-free tick: decide, reserve tail slots, split/clone into them, prune, compact in place."""

    KERNELS = {
        "decide_actions": ("densify/decide_actions_simple.slang", "decideActionsSimple"),
        "count_growth": ("densify/split_and_clone.slang", "countSimpleGrowth"),
        "split_and_clone": ("densify/split_and_clone.slang", "splitAndClone"),
        "split_and_clone_sh": ("densify/split_and_clone.slang", "splitAndCloneSH"),
        "recycle_clear": (_RECYCLE_KEYS, "recycleClear"),
        "recycle_keys": (_RECYCLE_KEYS, "recycleKeys"),
        "recycle_dead_list": (_RECYCLE, "recycleDeadList"),
        "recycle_plan": (_RECYCLE, "recyclePlan"),
        "recycle_split": (_RECYCLE, "recycleSplit"),
        "recycle_split_sh": (_RECYCLE, "recycleSplitSH"),
        "recycle_clear_eta": (_RECYCLE, "recycleClearEta"),
    }

    def _decide(self, cfg, grad_thresh: float, scale_thresh: float, prune_big_scale: float | None,
                scene_extent: float, scene_center, allow_scale_prune: bool, min_blend_weight: float) -> None:
        primitive, r = self._primitive, self._resources
        self._clip_view_size()
        self._dispatch(self._k.decide_actions, "decide_actions_simple",
            thread_count=[self._capacity, 1, 1],
            gaussians=primitive.values.storage,
            num_gaussians_counter=primitive.active_count.storage,
            grad_mean_2d_mag_accum=r.grad_mean_2d_mag.storage,
            visibility_count_accum=r.visibility_count.storage,
            blend_weight_accum=r.blend_weight.storage,
            action=r.actions.storage,
            grad_thresh=self._grad_threshold_internal(grad_thresh),
            scale_thresh=scale_thresh,
            t_opacity=cfg.t_opacity,
            t_big_scale=prune_big_scale if prune_big_scale is not None else cfg.t_big_scale,
            scene_extent=float(scene_extent),
            scene_center=spy.float3(*(float(v) for v in scene_center)),
            allow_scale_prune=1 if allow_scale_prune else 0,
            min_blend_weight=float(min_blend_weight),
            **self._dead_test(),
            max_splats=self._capacity)
        self._snapshot_count(primitive.active_count, r.pre_count)

    def record(
        self,
        cfg,
        grad_thresh: float = 0.0002,
        scale_thresh: float | None = None,
        prune_big_scale: float | None = None,
        scene_extent: float = 0.0,
        scene_center=(0.0, 0.0, 0.0),
        allow_scale_prune: bool = True,
        carry_eta: bool = False,
        min_blend_weight: float = 0.0,
        recycle: RecycleTick | None = None,
    ) -> None:
        if carry_eta and self._eta is None:
            raise RuntimeError("carry_eta requires EtaResources")
        if scale_thresh is None:
            scale_thresh = cfg.t_big_scale * 0.1
        primitive, adam, r = self._primitive, self._adam, self._resources
        k = self._k

        with self._marker_group("densify_simple"):
            self._decide(cfg, grad_thresh, scale_thresh, prune_big_scale, scene_extent, scene_center,
                         allow_scale_prune, min_blend_weight)
            if recycle is not None:
                self._recycle(recycle, scale_thresh, carry_eta)
                return
            self._prepare_dispatch(r.pre_count)
            tail_offsets = self._reserve_tail_slots(k.count_growth, "count_growth_simple",
                                                    action=r.actions.storage)
            split_kwargs = dict(
                gaussians=primitive.values.storage,
                adam_state=adam.state.storage,
                tail_offsets=tail_offsets.storage,
                action=r.actions.storage,
                pre_count_buf=r.pre_count.storage,
                **self._split_kwargs(),
                max_splats=self._capacity)
            if self._sh is not None:
                split_kwargs.update(
                    features_rest=self._sh.features_rest.storage,
                    adam_rest=self._sh.adam_rest.storage,
                    rest_floats=self._sh.rest_floats)
            self._dispatch_indirect(
                k.split_and_clone_sh if self._sh is not None else k.split_and_clone,
                "split_and_clone", r.dispatch_args, **split_kwargs)
            self._inherit_tracking(tail_offsets, self._split_peak_scale())
            self._build_prune_mask()
            self._compact(carry_eta=carry_eta)

    def _recycle(self, tick: RecycleTick, scale_thresh: float, carry_eta: bool) -> None:
        """Move dead splats onto splits of drawn live ones (#69); compacts only when ``tick.compact``.

        With ``carry_eta`` (the filler ticks of structure-aware densification) the structure scores stay in their
        slots, and the moved ones start again from none."""
        if self._sort is None:
            raise RuntimeError("recycling needs the pipeline's RadixSort")
        primitive, adam, r, k, capacity = self._primitive, self._adam, self._resources, self._k, self._capacity
        pairs = self._sort.resources
        scan = self._scan.resources
        with self._marker_group("recycle"):
            self._dispatch(k.recycle_clear, "recycle_clear", thread_count=[32, 1, 1],
                           plan=r.recycle_plan.storage)
            self._dispatch(k.recycle_keys, "recycle_keys",
                thread_count=[capacity, 1, 1],
                gaussians=primitive.values.storage,
                pre_count_buf=r.pre_count.storage,
                action=r.actions.storage,
                grad_mean_2d_mag_accum=r.grad_mean_2d_mag.storage,
                visibility_count_accum=r.visibility_count.storage,
                keys=pairs.keys_lo.storage,
                values=pairs.values.storage,
                dead_flags=r.valid_mask.storage,
                plan=r.recycle_plan.storage,
                min_opacity=RECYCLE_MIN_OPACITY,
                seed=int(tick.seed) & 0xFFFFFFFF,
                step=int(tick.step) & 0xFFFFFFFF,
                max_splats=capacity)
            # 32-bit keys: four passes, so the sorted pairs end in keys_lo / values and the *_alt buffers are free.
            self._snapshot_count(r.pre_count, scan.total)
            _, _, order = self._sort.sort(scan.total, key_bits=32)
            dead_list = pairs.values_alt
            self._scan.scan(capacity, r.valid_mask, scan.work, total_buf=scan.total)
            self._dispatch(k.recycle_dead_list, "recycle_dead_list",
                thread_count=[capacity, 1, 1],
                pre_count_buf=r.pre_count.storage,
                action=r.actions.storage,
                dead_offsets=scan.work.storage,
                dead_list=dead_list.storage,
                max_splats=capacity)
            self._dispatch(k.recycle_plan, "recycle_plan",
                thread_count=[1, 1, 1],
                pre_count_buf=r.pre_count.storage,
                dead_total=scan.total.storage,
                plan=r.recycle_plan.storage,
                post_count_buf=r.post_count.storage,
                num_gaussians_counter=primitive.active_count.storage,
                churn=int(tick.churn),
                budget=int(tick.budget),
                max_splats=capacity)
            # PLAN_SOURCES is word 0: the split runs one thread per source.
            self._prepare_dispatch(r.recycle_plan)
            if carry_eta:
                self._dispatch_indirect(k.recycle_clear_eta, "recycle_clear_eta", r.dispatch_args,
                    gaussians=primitive.values.storage,
                    sorted_values=order.storage,
                    dead_list=dead_list.storage,
                    plan=r.recycle_plan.storage,
                    pre_count_buf=r.pre_count.storage,
                    **self._eta.kwargs(),
                    split_rule=int(tick.split_rule),
                    scale_thresh=float(scale_thresh),
                    max_splats=capacity)
            peak = self.peak
            kwargs = dict(
                gaussians=primitive.values.storage,
                adam_state=adam.state.storage,
                sorted_values=order.storage,
                dead_list=dead_list.storage,
                action=r.actions.storage,
                plan=r.recycle_plan.storage,
                pre_count_buf=r.pre_count.storage,
                peak_weight=r.peak_weight.storage,
                last_rendered=r.last_rendered.storage,
                carry_peak=int(peak is not None and peak.tracks_peak),
                carry_rendered=int(peak is not None and peak.tracks_rendered),
                split_rule=int(tick.split_rule),
                split_opacity=float(tick.split_opacity),
                scale_thresh=float(scale_thresh),
                max_splats=capacity)
            if self._sh is not None:
                kwargs.update(features_rest=self._sh.features_rest.storage,
                              adam_rest=self._sh.adam_rest.storage, rest_floats=self._sh.rest_floats)
            self._dispatch_indirect(k.recycle_split_sh if self._sh is not None else k.recycle_split,
                                    "recycle_split", r.dispatch_args, **kwargs)
            if tick.compact:
                self._build_prune_mask()
                self._compact(carry_eta=carry_eta)

    def read_recycle_plan(self):
        """The last recycling tick's counts (a :class:`RecyclePlan`); the caller has waited for the tick."""
        from engine.backend.densify.recycle import RecyclePlan
        return RecyclePlan.from_words(self._resources.recycle_plan.storage.to_numpy().view("uint32"))

    def run(
        self,
        cfg,
        grad_thresh: float = 0.0002,
        scale_thresh: float | None = None,
        prune_big_scale: float | None = None,
        scene_extent: float = 0.0,
        scene_center=(0.0, 0.0, 0.0),
        allow_scale_prune: bool = True,
        carry_eta: bool = False,
        min_blend_weight: float = 0.0,
        recycle: RecycleTick | None = None,
    ) -> dict:
        with self._commands.recording("densify_simple"):
            self.record(
                cfg,
                grad_thresh=grad_thresh,
                scale_thresh=scale_thresh,
                prune_big_scale=prune_big_scale,
                scene_extent=scene_extent,
                scene_center=scene_center,
                allow_scale_prune=allow_scale_prune,
                carry_eta=carry_eta,
                min_blend_weight=min_blend_weight,
                recycle=recycle,
            )
        return {"pre_count": None, "post_split_count": None, "final_count": None}
