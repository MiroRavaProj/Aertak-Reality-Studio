# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Dead-splat recycling into splits (#69): the host's share and CPU mirrors of shaders/densify/recycle.slang.

A recycling tick keeps the dead splats' slots instead of compacting them away. It draws sources among the live
splats by weighted sampling without replacement (Efraimidis and Spirakis: the smallest keys -log(u) / s), splits
each source once, and puts the second half in a dead slot while any is left, else at the tail. Recycle growth
compacts the dead left over on every tick, budget growth only on the last tick of the window. Every count is decided on the GPU (``recyclePlan``), so a tick waits for nothing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from engine.config.config import (
    BUDGET_FACTOR_RANGE,
    CHURN_FLOOR,
    CHURN_MARGIN,
    LONG_AXIS_OPACITY,
)

# Factors cross to the GPU in units of 1/4096, so ceil(f * n) is exact integer arithmetic on every API.
FACTOR_BITS = 12
FACTOR_ONE = 1 << FACTOR_BITS

# The plan buffer, one uint each; mirrored by the PLAN_* constants of recycle.slang.
PLAN_SOURCES = 0      # splats split this tick: relocated + added (the split kernel's thread count)
PLAN_RELOCATED = 1    # second halves that fill a dead slot
PLAN_ADDED = 2        # second halves appended at the tail
PLAN_DEAD = 3         # dead slots found
PLAN_ELIGIBLE = 4     # live splats that may be drawn
PLAN_OVER = 5         # eligible splats over the gradient threshold (the growth of "recycle", relocations included)
PLAN_EVENTS = 6       # the churn limit E
PLAN_WORDS = 8

SPLIT_RULE_IDS = {"3dgs": 0, "long-axis": 1}


def to_factor(value: float) -> int:
    """A factor in units of 1/4096, as the plan kernel takes it."""
    return int(round(float(value) * FACTOR_ONE))


def scaled_ceil(n: int, factor: int) -> int:
    """ceil(n * factor / 4096) in 32-bit integers, as recyclePlan computes it."""
    return (n >> FACTOR_BITS) * factor + (((n & (FACTOR_ONE - 1)) * factor + FACTOR_ONE - 1) >> FACTOR_BITS)


def split_opacity(step: int, steps: int) -> float:
    """k of the long-axis halves at ``step``: linear from LONG_AXIS_OPACITY[0] to [1] over the run."""
    first, last = LONG_AXIS_OPACITY
    t = min(max(step / max(steps, 1), 0.0), 1.0)
    return float(first + (last - first) * t)


def budget_factor(capacity: int, initial: int, ticks: int) -> float:
    """g = (capacity / initial)^(1 / ticks), clamped: the count reaches the capacity at the last growth tick."""
    low, high = BUDGET_FACTOR_RANGE
    if initial <= 0 or ticks <= 0 or capacity <= initial:
        return low
    return float(min(max((capacity / initial) ** (1.0 / ticks), low), high))


def churn_rate(growth_factor: float = 1.0) -> float:
    """c = max(0.10, g - 1 + 0.05): relocation never starves growth."""
    return float(max(CHURN_FLOOR, growth_factor - 1.0 + CHURN_MARGIN))


@dataclass(frozen=True)
class RecycleTick:
    """What a recycling tick needs from the host: the factors, the split, and whether it compacts."""
    churn: int                  # in 1/4096
    budget: int                 # g in 1/4096; 0 = grow by the threshold
    split_rule: int             # SPLIT_RULE_IDS
    split_opacity: float        # k
    seed: int
    step: int
    compact: bool               # prune the dead left over: every recycle tick, the last budget one


@dataclass(frozen=True)
class RecyclePlan:
    sources: int
    relocated: int
    added: int
    dead: int
    eligible: int
    over: int
    events: int

    @classmethod
    def from_words(cls, words) -> RecyclePlan:
        w = [int(v) for v in np.asarray(words).reshape(-1)[:PLAN_WORDS]]
        return cls(sources=w[PLAN_SOURCES], relocated=w[PLAN_RELOCATED], added=w[PLAN_ADDED],
                   dead=w[PLAN_DEAD], eligible=w[PLAN_ELIGIBLE], over=w[PLAN_OVER], events=w[PLAN_EVENTS])

    def line(self, step: int, live: int) -> str:
        return (f"[recycle] iter {step}: {live:,} splats, {self.dead:,} dead; {self.relocated:,} relocated, "
                f"{self.added:,} added (limit {self.events:,}, {self.eligible:,} eligible)")


def plan_tick(*, live: int, dead: int, eligible: int, over: int, capacity: int, churn: int,
              budget: int) -> RecyclePlan:
    """The mirror of recyclePlan: relocations first, then growth, within the churn limit and the capacity."""
    events = scaled_ceil(live, churn)
    relocated = min(dead, events, eligible)
    if budget == 0:
        relocated = min(relocated, over)   # as many splits as the threshold's, no more
    if budget > 0:
        target = min(capacity, scaled_ceil(live, budget))
        want = min(max(target - live, 0), events - relocated)
    else:
        want = over - relocated   # the relocations are the first of the threshold's growth
    added = min(want, max(capacity - live, 0), eligible - relocated)
    return RecyclePlan(sources=relocated + added, relocated=relocated, added=added, dead=dead,
                       eligible=eligible, over=over, events=events)


# ------------------------------------------------------------------------------------- CPU mirrors


def _wang_hash(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.uint64) & 0xFFFFFFFF
    x = (x ^ 61) ^ (x >> 16)
    x = (x * 9) & 0xFFFFFFFF
    x = x ^ (x >> 4)
    x = (x * 0x27D4EB2D) & 0xFFFFFFFF
    x = x ^ (x >> 15)
    return x & 0xFFFFFFFF


def draw_uniform(seed: int, step: int, index: np.ndarray) -> np.ndarray:
    """u in (0, 1] from a hash of (seed, step, index), in float32: recycleUniform."""
    tick = _wang_hash(np.uint64(step & 0xFFFFFFFF) ^ _wang_hash(np.uint64((seed + 0x5BD1E995) & 0xFFFFFFFF)))
    h = _wang_hash((np.asarray(index, np.uint64) * 0x9E3779B9 + tick) & 0xFFFFFFFF)
    return ((h >> 8).astype(np.float32) + np.float32(1.0)) * np.float32(1.0 / 16777216.0)


def selection_keys(weights: np.ndarray, seed: int, step: int) -> np.ndarray:
    """-log(u) / s per splat, +inf where s is not a positive finite weight. The smallest keys are the largest
    u^(1/s): a weighted sample without replacement."""
    weights = np.asarray(weights, np.float32)
    u = draw_uniform(seed, step, np.arange(weights.shape[0]))
    with np.errstate(divide="ignore", invalid="ignore"):
        keys = (-np.log(u)).astype(np.float32) / weights
    return np.where(np.isfinite(weights) & (weights > 0.0), keys, np.float32(np.inf)).astype(np.float32)


def draw(weights: np.ndarray, count: int, seed: int, step: int) -> np.ndarray:
    """The ``count`` sources a tick draws: the smallest keys, ties to the lower index (a stable sort)."""
    keys = selection_keys(weights, seed, step)
    return np.argsort(keys, kind="stable")[:count]


def long_axis_split(mean, log_scale, quat, opacity_logit: float, k: float):
    """The two long-axis halves (float64), as split_rule.slang makes them: (means, log_scale, opacity logit).

    ``quat`` is (w, x, y, z). The first mean is the source's slot (+), the second the new one (-)."""
    mean = np.asarray(mean, np.float64)
    ls = np.asarray(log_scale, np.float64)
    if ls[0] > ls[1] and ls[0] > ls[2]:
        j = 0
    elif ls[1] > ls[2]:
        j = 1
    else:
        j = 2
    w, x, y, z = np.asarray(quat, np.float64) / np.linalg.norm(quat)
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    offset = rotation[:, j] * 0.5 * math.exp(ls[j])
    new_scale = ls + math.log(0.85)
    new_scale[j] = ls[j] + math.log(0.5)
    alpha = 1.0 / (1.0 + math.exp(-opacity_logit))
    logit = math.log(k * alpha / (1.0 - k * alpha))
    return (mean + offset, mean - offset), new_scale, logit
