# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Base compute pass for densifiers: shared pruning-mask, compaction and threshold scaling."""

from __future__ import annotations

import math

import slangpy as spy

from engine.backend.compute.algorithms import PrefixScan, RadixSort
from engine.backend.compute.gpu import CommandRecorder
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.passes import ComputePass
from engine.backend.densify.peak import PeakTracker, dead_test_off
from engine.backend.memory.arena import ArenaCommitter
from engine.backend.memory.buffers import (
    AdamResources,
    DensificationResources,
    EtaResources,
    PrimitiveStorage,
    SphericalHarmonicsResources,
)
from engine.config.config import LONG_AXIS_OPACITY

_DISPATCH = "densify/densify_dispatch.slang"
_COMPACT = "densify/scatter_compact.slang"
EVERYWHERE = 1e30


class Densifier(ComputePass):
    """Shared count snapshots, indirect dispatch prep, prune-mask build, and in-place compaction."""

    KERNELS = {
        "snapshot_count": (_DISPATCH, "snapshotCount"),
        "commit_growth": (_DISPATCH, "commitGrowth"),
        "prepare_dispatch": (_DISPATCH, "prepareDensifyArgs"),
        "build_prune_mask": ("densify/build_prune_mask.slang", "buildPruneMask"),
        "scatter_compact_gaussian": (_COMPACT, "scatterCompactGaussian"),
        "scatter_compact_adam": (_COMPACT, "scatterCompactAdam"),
        "scatter_compact_features": (_COMPACT, "scatterCompactFeatures"),
        "scatter_compact_adam_rest": (_COMPACT, "scatterCompactAdamRestPlanes"),
        "scatter_compact_eta_only": (_COMPACT, "scatterCompactEtaOnly"),
        "clip_view_size": ("densify/view_size.slang", "clipViewSize"),
    }
    # The dead-splat test's tracker (#68); None leaves every rule off and carries nothing.
    peak: PeakTracker | None = None
    # The SPLIT action's rule (#69): 0 = 3DGS, 1 = the long-axis halves with opacity k each.
    split_rule: int = 0
    split_opacity: float = LONG_AXIS_OPACITY[0]

    def set_split(self, rule: int, opacity: float) -> None:
        """The split rule and k of the coming ticks (recycle.SPLIT_RULE_IDS; k from recycle.split_opacity)."""
        self.split_rule, self.split_opacity = int(rule), float(opacity)

    def _split_kwargs(self) -> dict:
        return {"split_rule": self.split_rule, "split_opacity": self.split_opacity}

    def _split_peak_scale(self) -> float:
        """What a SPLIT does to the parent's peak: the long-axis halves have k times its opacity."""
        return self.split_opacity if self.split_rule == 1 else 1.0

    def __init__(
        self,
        commands: CommandRecorder,
        kernels: KernelLibrary,
        *,
        primitive: PrimitiveStorage,
        adam: AdamResources,
        resources: DensificationResources,
        eta: EtaResources | None,
        sh: SphericalHarmonicsResources | None,
        scan: PrefixScan,
        arena: ArenaCommitter,
        width: int,
        height: int,
        capacity: int,
        sort: RadixSort | None = None,
    ) -> None:
        super().__init__(commands, kernels)
        self._sort = sort   # recycling ticks draw their sources with it (#69)
        self._primitive = primitive
        self._adam = adam
        self._resources = resources
        self._eta = eta
        self._sh = sh
        self._scan = scan
        self._arena = arena
        self._view_pixels = float(width * height)
        self._capacity = capacity
        self._view_clip: tuple[float, float, bool] | None = None
        self._tick_step = 0
        self.focus_on()

    def set_view_pixels(self, pixels: float) -> None:
        """The pixels of a training view, on average: the gradient threshold scales with them (views
        of several sizes, #53)."""
        self._view_pixels = float(pixels)

    def view_size_clip(self, config) -> None:
        """Clip splats over the view-size limit on every tick (a :class:`ViewSizeConfig`; off: no clip)."""
        factor = config.clip_factor
        self._view_clip = (float(config.limit), factor, bool(config.clip_opacity)) if factor > 1.0 else None

    def _clip_view_size(self) -> None:
        """The view-size limit's hard clip, before the split decision (#71)."""
        if self._view_clip is None:
            return
        limit, factor, raise_opacity = self._view_clip
        self._dispatch(self._k.clip_view_size, "clip_view_size",
            thread_count=[self._capacity, 1, 1],
            gaussians=self._primitive.values.storage,
            num_gaussians_counter=self._primitive.active_count.storage,
            view_distance_window=self._resources.view_distance_window.storage,
            limit=limit,
            max_factor=factor,
            raise_opacity=int(raise_opacity),
            max_splats=self._capacity)

    def focus_on(self, center=(0.0, 0.0, 0.0), half=(EVERYWHERE,) * 3, yaw_deg: float = 0.0) -> None:
        """Only let splats in this box, turned about z, split or clone. The others still train."""
        turn = math.radians(yaw_deg)
        self._focus = dict(focus_center=spy.float3(*(float(v) for v in center)),
                           focus_half=spy.float3(*(float(v) for v in half)),
                           focus_turn=spy.float2(math.cos(turn), math.sin(turn)))

    def compact_mask(self, mask) -> None:
        """Compact a host-selected survivor mask after the last growth tick."""
        self._resources.valid_mask.storage.copy_from_numpy(mask)
        with self._commands.recording("prune_compact"):
            self._compact(carry_eta=False)

    def _grad_threshold_internal(self, grad_thresh: float) -> float:
        # The screen gradient sums an un-normalized per-pixel loss, so scale by W * H * channels.
        return grad_thresh * (self._view_pixels * 3.0)

    def _snapshot_count(self, src: spy.Tensor, dst: spy.Tensor) -> None:
        self._dispatch(
            self._k.snapshot_count, "densify_snapshot",
            thread_count=[1, 1, 1], src=src.storage, dst=dst.storage,
        )

    def _prepare_dispatch(self, count_buf: spy.Tensor) -> None:
        self._dispatch(
            self._k.prepare_dispatch, "densify_prepare_args",
            thread_count=[1, 1, 1],
            count_buf=count_buf.storage,
            dispatch_args=self._resources.dispatch_args.storage,
            max_splats=self._capacity,
        )

    def _reserve_tail_slots(self, count_kernel, name: str, **count_kwargs) -> spy.Tensor:
        """Give every growing parent its tail slots: pre_count + the exclusive scan of its growth.

        The same parents get the same slots on every run, so a fixed seed repeats exactly. Sets the
        live count and ``post_count`` to pre_count + the growth asked for, and returns the offsets.
        """
        r, capacity = self._resources, self._capacity
        offsets = self._scan.resources.work
        self._dispatch(count_kernel, name,
            thread_count=[capacity, 1, 1],
            pre_count_buf=r.pre_count.storage,
            growth=offsets.storage,
            max_splats=capacity,
            **count_kwargs)
        self._scan.scan(capacity, offsets, offsets, total_buf=r.post_count)
        self._dispatch(self._k.commit_growth, "densify_commit_growth",
            thread_count=[1, 1, 1],
            pre_count_buf=r.pre_count.storage,
            total=r.post_count.storage,
            num_gaussians_counter=self._primitive.active_count.storage)
        return offsets

    def _dead_test(self) -> dict:
        """The decide kernels' dead-splat bindings for this tick, rules off unless the tracker was armed."""
        if self.peak is None:
            r = self._resources
            return {"peak_weight": r.peak_weight.storage, "last_rendered": r.last_rendered.storage,
                    "dead_count": r.dead_count.storage, "dead_test": dead_test_off()}
        return self.peak.record_tick(self._tick_step)

    def set_tick_step(self, step: int) -> None:
        """The step of the coming tick, in the unit the backward writes last_rendered in."""
        self._tick_step = int(step)

    def _inherit_tracking(self, tail_offsets: spy.Tensor, split_peak_scale: float = 1.0) -> None:
        if self.peak is not None:
            self.peak.inherit(tail_offsets, split_peak_scale)

    def _build_prune_mask(self) -> None:
        r = self._resources
        self._dispatch(
            self._k.build_prune_mask, "build_prune_mask",
            thread_count=[self._capacity, 1, 1],
            action=r.actions.storage,
            valid_mask=r.valid_mask.storage,
            pre_count_buf=r.pre_count.storage,
            post_count_buf=r.post_count.storage,
            max_splats=self._capacity,
        )

    def _compact(self, *, carry_eta: bool = False) -> None:
        if carry_eta and self._eta is None:
            raise RuntimeError("carry_eta requires EtaResources")
        primitive, adam, r = self._primitive, self._adam, self._resources
        k, capacity = self._k, self._capacity
        live_count, scan_offsets = self._scan.resources.total, self._scan.resources.work
        self._scan.scan(capacity, r.valid_mask, total_buf=live_count)

        self._dispatch(k.scatter_compact_gaussian, "scatter_compact_gaussian",
            thread_count=[capacity, 1, 1],
            gaussians_in=primitive.values.storage,
            valid_mask=r.valid_mask.storage,
            scan=scan_offsets.storage,
            gaussians_out=self._arena.storage,
            max_splats=capacity)
        self._arena.commit(primitive.values, live_count)
        self._dispatch(k.scatter_compact_adam, "scatter_compact_adam",
            thread_count=[capacity, 1, 1],
            adam_state_in=adam.state.storage,
            valid_mask=r.valid_mask.storage,
            scan=scan_offsets.storage,
            adam_state_out=self._arena.storage,
            max_splats=capacity)
        self._arena.commit(adam.state, live_count)

        if carry_eta:
            assert self._eta is not None
            self._dispatch(k.scatter_compact_eta_only, "scatter_compact_eta_only",
                thread_count=[capacity, 1, 1],
                valid_mask=r.valid_mask.storage,
                scan=scan_offsets.storage,
                action=r.actions.storage,
                pre_count_buf=r.pre_count.storage,
                **self._eta.scatter_kwargs(),
                max_splats=capacity)

        if self._sh is not None:
            self._dispatch(k.scatter_compact_features, "scatter_compact_features",
                thread_count=[capacity, 1, 1],
                features_rest_in=self._sh.features_rest.storage,
                valid_mask=r.valid_mask.storage,
                scan=scan_offsets.storage,
                features_rest_out=self._arena.storage,
                rest_floats=self._sh.rest_floats,
                max_splats=capacity)
            self._arena.commit(self._sh.features_rest, live_count)
            self._arena.reorder_planes(
                self._sh.adam_rest, k.scatter_compact_adam_rest,
                "scatter_compact_adam_rest", self._sh.moment_planes, live_count,
                valid_mask=r.valid_mask.storage, scan=scan_offsets.storage)

        if self.peak is not None and self.peak.carries:
            self.peak.permute(self._arena, k.scatter_compact_adam_rest, "scatter_compact", live_count,
                              valid_mask=r.valid_mask.storage, scan=scan_offsets.storage)

        self._snapshot_count(live_count, primitive.active_count)
        if carry_eta:
            assert self._eta is not None
            # Eta keeps a dedicated scratch and swaps once the submit succeeded.
            self._commands.after_submit(self._eta.swap)
