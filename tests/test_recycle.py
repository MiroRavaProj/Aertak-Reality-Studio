# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The long-axis split and dead-splat recycling (#69).

CPU: the host's factors and plan, the weighted draw's inclusion frequencies (chi-square), the long-axis reference,
the schedule's ticks, the flags. CPU device: the split, plan, dead-list and relocation kernels built for slangpy's
CPU target, against the numpy mirrors (no graphics card). GPU: a whole tick through SimpleDensifier, the keys, the
determinism of the pairing, the int32 fixed-point path, and "off" leaving densification bit-identical.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from engine.backend.densify import recycle as rc
from engine.config.config import (
    BUDGET_FACTOR_RANGE,
    DensifyConfig,
    RecycleConfig,
    ScheduleConfig,
)
from engine.config.config_types import DensificationMode

SHADERS = Path(__file__).resolve().parents[1] / "shaders"


# ---------------------------------------------------------------------------------------------- CPU


def test_scaled_ceil_is_the_exact_ceiling() -> None:
    rng = np.random.default_rng(1)
    for n in [0, 1, 4095, 4096, 4097, 38_000, 2_540_000, 12_345_678, *rng.integers(0, 50_000_000, 200)]:
        for factor in [0.1, 0.31, 1.0, 1.02, 1.26, 1.35]:
            q = rc.to_factor(factor)
            assert rc.scaled_ceil(int(n), q) == math.ceil(int(n) * q / 4096), (n, factor)


def test_budget_factor_reaches_the_capacity_at_the_last_tick() -> None:
    # Charlie: a 38k-point seed to 2.54M in 18 growth ticks.
    g = rc.budget_factor(2_540_000, 38_000, 18)
    assert g == pytest.approx((2_540_000 / 38_000) ** (1 / 18)) and 1.25 < g < 1.27
    # A long large-scene window: 58 ticks.
    assert 1.07 < rc.budget_factor(8_200_000, 100_000, 58) < 1.09
    assert rc.budget_factor(10**9, 10, 3) == BUDGET_FACTOR_RANGE[1]
    assert rc.budget_factor(1000, 999, 50) == BUDGET_FACTOR_RANGE[0]
    assert rc.budget_factor(1000, 2000, 5) == BUDGET_FACTOR_RANGE[0]


def test_churn_never_starves_growth() -> None:
    assert rc.churn_rate() == pytest.approx(0.10)
    assert rc.churn_rate(1.26) == pytest.approx(0.31)
    assert rc.churn_rate(1.03) == pytest.approx(0.10)


def test_count_follows_the_budget() -> None:
    """N_{k+1} = min(cap, ceil(g N_k)) while the churn allows it, and the cap is reached at the last tick."""
    initial, capacity, ticks = 38_000, 2_540_000, 18
    g = rc.budget_factor(capacity, initial, ticks)
    churn, budget = rc.to_factor(rc.churn_rate(g)), rc.to_factor(g)
    live = initial
    for tick in range(ticks):
        dead = live // 50
        plan = rc.plan_tick(live=live, dead=dead, eligible=live - dead, over=0, capacity=capacity,
                            churn=churn, budget=budget)
        assert plan.relocated == dead, "relocations come first"
        assert plan.added == min(capacity, rc.scaled_ceil(live, budget)) - live
        assert plan.relocated + plan.added <= plan.events
        live += plan.added
    assert capacity * 0.99 <= live <= capacity


def test_plan_relocates_first_then_grows_within_limits() -> None:
    churn = rc.to_factor(0.1)                     # 410 / 4096: E = ceil(100.1) = 101 of 1,000
    # The threshold's growth is not limited by the churn; relocation is, and the relocations count as growth,
    # so the count follows the threshold's: never more relocations than splats over the threshold.
    plan = rc.plan_tick(live=1000, dead=500, eligible=500, over=300, capacity=10_000, churn=churn, budget=0)
    assert (plan.events, plan.relocated, plan.added, plan.sources) == (101, 101, 199, 300)
    plan = rc.plan_tick(live=1000, dead=500, eligible=500, over=60, capacity=10_000, churn=churn, budget=0)
    assert (plan.relocated, plan.added) == (60, 0)
    # Never more sources than eligible splats, never past the capacity.
    plan = rc.plan_tick(live=1000, dead=0, eligible=50, over=300, capacity=10_000, churn=churn, budget=0)
    assert plan.added == 50
    plan = rc.plan_tick(live=1000, dead=0, eligible=900, over=300, capacity=1100, churn=churn, budget=0)
    assert plan.added == 100
    # Budget: growth gets what the relocations leave of the churn.
    plan = rc.plan_tick(live=1000, dead=80, eligible=900, over=0, capacity=10_000,
                        churn=rc.to_factor(0.15), budget=rc.to_factor(1.1))
    assert (plan.events, plan.relocated, plan.added) == (150, 80, 70)


def _inclusion_exact(weights: np.ndarray, draws: int) -> np.ndarray:
    """P(i among the first ``draws`` of successive draws proportional to weight without replacement)."""
    total = weights.sum()
    first = weights / total
    if draws == 1:
        return first
    # P(i second) = sum_j!=i p_j * w_i / (W - w_j)
    second = weights * ((first / (total - weights)).sum() - first / (total - weights))
    assert draws == 2
    return first + second


@pytest.mark.parametrize("draws", [1, 2])
def test_weighted_draw_matches_sampling_without_replacement(draws: int) -> None:
    """10^4 draws over 1,000 weights: the inclusion frequencies of the key draw against the exact
    without-replacement probabilities, chi-square over 20 bins of equal expectation."""
    from scipy.stats import chi2

    rng = np.random.default_rng(69 + draws)
    weights = rng.lognormal(0.0, 1.0, 1000).astype(np.float32)
    runs = 10_000
    counts = np.zeros(1000)
    for step in range(runs):
        counts[rc.draw(weights, draws, seed=5, step=step)] += 1
    expected = _inclusion_exact(weights.astype(np.float64), draws) * runs
    order = np.argsort(expected)
    bins = np.array_split(order, 20)
    observed = np.array([counts[b].sum() for b in bins])
    wanted = np.array([expected[b].sum() for b in bins])
    statistic = ((observed - wanted) ** 2 / wanted).sum()
    assert statistic < chi2.ppf(0.999, len(bins) - 1), statistic
    assert observed.sum() == runs * draws


def test_draw_skips_weights_that_are_not_positive_and_ties_go_to_the_lower_index() -> None:
    weights = np.array([0.0, -1.0, np.nan, np.inf, 2.0, 1.0], np.float32)
    keys = rc.selection_keys(weights, seed=0, step=1)
    assert np.isinf(keys[:4]).all() and np.isfinite(keys[4:]).all()
    assert set(rc.draw(weights, 2, seed=0, step=1)) == {4, 5}
    assert list(rc.draw(np.zeros(4, np.float32), 4, seed=0, step=1)) == [0, 1, 2, 3]


def test_draw_repeats_for_the_same_seed_and_step() -> None:
    weights = np.random.default_rng(0).random(500).astype(np.float32)
    first = rc.draw(weights, 50, seed=3, step=700)
    assert (first == rc.draw(weights, 50, seed=3, step=700)).all()
    assert (first != rc.draw(weights, 50, seed=3, step=800)).any()
    assert (first != rc.draw(weights, 50, seed=4, step=700)).any()


def test_long_axis_reference() -> None:
    angle = 0.7
    quat = np.array([math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)])     # about z
    log_scale = np.log(np.array([2.0, 0.5, 0.3]))
    (plus, minus), scale, logit = rc.long_axis_split([1.0, 2.0, 3.0], log_scale, quat, 0.0, 0.5)
    offset = np.array([math.cos(angle), math.sin(angle), 0.0]) * 1.0           # sigma / 2 along rotated x
    np.testing.assert_allclose(plus, [1.0 + offset[0], 2.0 + offset[1], 3.0], atol=1e-12)
    np.testing.assert_allclose(minus, [1.0 - offset[0], 2.0 - offset[1], 3.0], atol=1e-12)
    np.testing.assert_allclose(np.exp(scale), [1.0, 0.425, 0.255])
    assert 1.0 / (1.0 + math.exp(-logit)) == pytest.approx(0.25)
    # Ties fall to z, then y.
    for ls, axis in (([0.0, 0.0, 0.0], 2), ([0.0, 1.0, 1.0], 2), ([1.0, 1.0, 0.0], 1), ([1.0, 0.0, 0.0], 0)):
        (p, _), s, _ = rc.long_axis_split(np.zeros(3), np.array(ls), [1, 0, 0, 0], 0.0, 0.5)
        assert np.argmax(np.abs(p)) == axis and s[axis] == pytest.approx(ls[axis] + math.log(0.5))
    # Nearly opaque: logit(k * alpha) stays finite and right.
    _, _, logit = rc.long_axis_split(np.zeros(3), np.zeros(3), [1, 0, 0, 0], 30.0, 0.55)
    assert logit == pytest.approx(math.log(0.55 / 0.45), rel=1e-9)


def test_split_opacity_ramps_over_the_run() -> None:
    assert rc.split_opacity(0, 3000) == 0.5
    assert rc.split_opacity(1500, 3000) == pytest.approx(0.525)
    assert rc.split_opacity(6000, 3000) == pytest.approx(0.55)


def _schedule(**overrides):
    from engine.frontend.schedule import TrainingSchedule

    fields = dict(
        iterations=3000, densify_from=100, densify_to=1900, densify_every=100, reset_every=1200,
        densify_mode=DensificationMode.SIMPLE, sad_structure_every=500, sad_accum_every=10,
        preview_every=0, log_every=0, render_all_every=0, eval_every=0, psnr_curve_enabled=False,
        psnr_curve_every=0, morton_every=0, stream_every=10, mip_enabled=False)
    fields.update(overrides)
    return TrainingSchedule(ScheduleConfig(**fields))


@pytest.mark.parametrize("control", ["reset", "reg", "both"])
def test_densify_ticks_are_the_events(control: str) -> None:
    schedule = _schedule(opacity_control=control, densify_from=130)
    ticks = schedule.densify_ticks()
    assert ticks == [it for it in range(1, 3001) if schedule.events_at(it).densify]
    assert _schedule(densify_mode=DensificationMode.NONE).densify_ticks() == []


def test_flags_default_to_recycling_with_long_axis_splits_and_resolve() -> None:
    from engine.config.resolve import RunConfig
    from engine.frontend.cli import build_parser

    default = RunConfig.from_args(build_parser().parse_args(["--scene", "x"]), 10.0).recycle
    assert default == RecycleConfig(split_rule="long-axis", growth="recycle") and default.recycles and default.long_axis
    # --densify-mode none has no densify ticks: the default growth reads as the threshold's.
    none = RunConfig.from_args(build_parser().parse_args(["--scene", "x", "--densify-mode", "none"]), 10.0).recycle
    assert not none.recycles
    args = build_parser().parse_args(["--scene", "x", "--split-rule", "long-axis", "--densify-growth", "budget",
                                      "--recycle-churn", "0.2", "--budget-factor", "1.1"])
    cfg = RunConfig.from_args(args, 10.0).recycle
    assert (cfg.split_rule, cfg.growth, cfg.churn, cfg.budget_factor) == ("long-axis", "budget", 0.2, 1.1)
    assert cfg.recycles and cfg.budget and cfg.long_axis
    assert RunConfig.from_args(SimpleNamespace(**{k: v for k, v in vars(args).items()
                                                  if k not in ("split_rule", "densify_growth")}),
                               10.0).recycle.split_rule == "3dgs"


@pytest.mark.parametrize("argv, match", [
    (["--recycle-churn", "1.5"], "--recycle-churn"),
    (["--budget-factor", "0.9"], "--budget-factor"),
])
def test_bad_recycle_flags_are_rejected(argv, match) -> None:
    from engine.config.validation import ConfigError, validate_training_config
    from engine.frontend.cli import build_parser

    args = build_parser().parse_args(["--scene", "x", *argv])
    with pytest.raises(ConfigError, match=match):
        validate_training_config(args, n_cams=8, n_train=7, n_test=1)


@pytest.mark.parametrize("mode", ["simple", "structure_aware"])
def test_recycling_runs_with_either_densify_mode(mode) -> None:
    from engine.config.validation import validate_training_config
    from engine.frontend.cli import build_parser

    args = build_parser().parse_args(["--scene", "x", "--densify-growth", "budget", "--densify-mode", mode])
    validate_training_config(args, n_cams=8, n_train=7, n_test=1)


def _controller(cfg: RecycleConfig, ticks, **args):
    from engine.frontend.densification import DensificationController

    namespace = SimpleNamespace(seed=7, densify_every=100, densify_to=1900, iters=3000, **args)
    pipeline = SimpleNamespace(max_splats=2_540_000)
    return DensificationController(
        pipeline=pipeline, args=namespace, densify_mode=DensificationMode.SIMPLE, densify_cfg=None,
        structure_cfg=None, extent=1.0, center=(0, 0, 0), image_width=8, image_height=8, morton_world_min=None,
        morton_world_max=None, extinction_hardness_schedule=None, queue_limiter=None, recycle=cfg,
        densify_ticks=ticks, initial_count=38_000, optimization_steps=3000)


def test_controller_ticks_compact_as_their_growth_needs_and_follow_the_budget() -> None:
    ticks = list(range(200, 2000, 100))
    assert len(ticks) == 18
    assert _controller(RecycleConfig(), ticks)._recycle_tick(200, 38_000) is None, "off: today's tick"
    controller = _controller(RecycleConfig(split_rule="long-axis", growth="budget"), ticks)
    first, last = controller._recycle_tick(200, 38_000), controller._recycle_tick(1900, 2_000_000)
    assert not first.compact and last.compact
    g = rc.budget_factor(2_540_000, 38_000, 18)
    assert (first.churn, first.budget) == (rc.to_factor(rc.churn_rate(g)), rc.to_factor(g))
    assert first.split_rule == 1 and first.seed == 7 and first.step == 200
    assert first.split_opacity == pytest.approx(rc.split_opacity(200, 3000))
    recycle = _controller(RecycleConfig(growth="recycle", churn=0.2), ticks)._recycle_tick(300, 1000)
    assert (recycle.churn, recycle.budget, recycle.split_rule) == (rc.to_factor(0.2), 0, 0)
    assert recycle.compact, "recycle growth prunes the dead left over on every tick, as the threshold does"
    fixed = _controller(RecycleConfig(growth="budget", budget_factor=1.1), ticks)._recycle_tick(300, 1000)
    assert fixed.budget == rc.to_factor(1.1) and fixed.churn == rc.to_factor(0.15)


def test_recycling_spends_no_memory_per_splat(monkeypatch) -> None:
    """The keys and the dead list live in the idle sort buffers: only the 32-byte plan is new."""
    from test_dead_splats import _count_allocation

    sizes = _count_allocation(monkeypatch)
    assert sizes["densification.recycle_plan"] == 4 * rc.PLAN_WORDS
    from engine.backend.memory import buffers
    assert buffers.RECYCLE_PLAN_WORDS == rc.PLAN_WORDS


def test_plan_layout_is_the_shaders() -> None:
    """recycle_common.slang's PLAN_* and FACTOR_BITS are the Python ones."""
    import re

    text = (SHADERS / "densify" / "recycle_common.slang").read_text(encoding="utf-8")
    found = {name: int(value) for name, value in re.findall(r"static const uint (PLAN_\w+) = (\d+)u;", text)}
    assert found == {name: getattr(rc, name) for name in found} and len(found) == 8
    assert f"FACTOR_BITS = {rc.FACTOR_BITS}u" in text


# ----------------------------------------------------------------------------------- CPU device


@pytest.fixture(scope="module")
def cpu_device():
    """slangpy's CPU target: the kernels without atomics run here, with no graphics card."""
    import slangpy as spy
    try:
        return spy.Device(type=spy.DeviceType.cpu,
                          compiler_options={"include_paths": [spy.SHADER_PATH, str(SHADERS)]})
    except Exception as exc:  # noqa: BLE001 - a platform without the CPU target
        pytest.skip(f"no slangpy CPU device: {exc}")


def _kernel(device, path: str, entry: str):
    return device.create_compute_kernel(device.load_program(str(SHADERS / path), [entry]))


def _buffer(device, array: np.ndarray, stride: int | None = None):
    import slangpy as spy
    array = np.ascontiguousarray(array)
    stride = stride or array.dtype.itemsize
    return device.create_buffer(element_count=array.nbytes // stride, struct_size=stride, data=array,
                                usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access)


GAUSSIAN_FLOATS, ADAM_FLOATS = 14, 28   # Gaussian3D and the float32 AdamState


def _gaussians(capacity: int, means, log_scales, quats, opacities) -> np.ndarray:
    g = np.zeros((capacity, GAUSSIAN_FLOATS), np.float32)
    n = len(means)
    g[:n, 0:3], g[:n, 3:6], g[:n, 6:10], g[:n, 10] = means, log_scales, quats, opacities
    g[:n, 11:14] = np.arange(n)[:, None] * 0.1 + 0.05
    return g


def _read(buffer, dtype=np.float32) -> np.ndarray:
    return buffer.to_numpy().view(dtype)


def test_long_axis_split_kernel_matches_the_reference(cpu_device) -> None:
    """splitAndClone with split_rule 1: the halves, the moments the source keeps, clones untouched."""
    rng = np.random.default_rng(69)
    n, capacity, k = 6, 16, 0.52
    log_scales = rng.normal(size=(n, 3)).astype(np.float32) - 2
    log_scales[4] = [-1.0, -0.5, -0.5]
    log_scales[5] = [-1.0, -1.0, -1.0]
    g = _gaussians(capacity, rng.normal(size=(n, 3)), log_scales, rng.normal(size=(n, 4)), rng.normal(size=n) * 3)
    action = np.zeros(capacity, np.uint32)
    action[:n] = [1, 2, 1, 0, 1, 1]
    growth = (action[:n] == 1) | (action[:n] == 2)
    tail = np.zeros(capacity, np.uint32)
    tail[:n] = np.concatenate([[0], np.cumsum(growth)[:-1]])
    gaussians = _buffer(cpu_device, g, 4 * GAUSSIAN_FLOATS)
    adam = _buffer(cpu_device, np.ones((capacity, ADAM_FLOATS), np.float32), 4 * ADAM_FLOATS)
    _kernel(cpu_device, "densify/split_and_clone.slang", "splitAndClone").dispatch(
        thread_count=[capacity, 1, 1], gaussians=gaussians, adam_state=adam,
        tail_offsets=_buffer(cpu_device, tail), action=_buffer(cpu_device, action),
        pre_count_buf=_buffer(cpu_device, np.array([n], np.uint32)), split_rule=1, split_opacity=k,
        max_splats=capacity)
    out = _read(gaussians).reshape(capacity, GAUSSIAN_FLOATS)
    moments = _read(adam).reshape(capacity, ADAM_FLOATS)
    for i in np.flatnonzero(action[:n] == 1):
        (plus, minus), scale, logit = rc.long_axis_split(g[i, 0:3], g[i, 3:6], g[i, 6:10], float(g[i, 10]), k)
        slot = n + int(tail[i])
        for got, mean in ((out[i], plus), (out[slot], minus)):
            np.testing.assert_allclose(got[0:3], mean, atol=2e-6)
            np.testing.assert_allclose(got[3:6], scale, atol=2e-6)
            np.testing.assert_allclose(got[10], logit, atol=2e-6)
            np.testing.assert_array_equal(got[6:10], g[i, 6:10])
            np.testing.assert_array_equal(got[11:14], g[i, 11:14])
        assert (moments[i] == 1.0).all() and (moments[slot] == 0.0).all()
    np.testing.assert_array_equal(out[n + int(tail[1])], g[1])          # the clone is an exact copy
    np.testing.assert_array_equal(out[3], g[3])


def test_3dgs_rule_ignores_the_opacity_factor(cpu_device) -> None:
    """split_rule 0 is today's split whatever k is: jittered children, parent opacity, zeroed moments."""
    n, capacity = 2, 8
    g = _gaussians(capacity, np.zeros((n, 3)), np.full((n, 3), -1.0), np.tile([1.0, 0, 0, 0], (n, 1)), [0.3, 2.0])
    results = []
    for k in (0.5, 0.55):
        gaussians = _buffer(cpu_device, g, 4 * GAUSSIAN_FLOATS)
        adam = _buffer(cpu_device, np.ones((capacity, ADAM_FLOATS), np.float32), 4 * ADAM_FLOATS)
        _kernel(cpu_device, "densify/split_and_clone.slang", "splitAndClone").dispatch(
            thread_count=[capacity, 1, 1], gaussians=gaussians, adam_state=adam,
            tail_offsets=_buffer(cpu_device, np.array([0, 1] + [0] * 6, np.uint32)),
            action=_buffer(cpu_device, np.array([1, 1] + [0] * 6, np.uint32)),
            pre_count_buf=_buffer(cpu_device, np.array([n], np.uint32)), split_rule=0, split_opacity=k,
            max_splats=capacity)
        out = _read(gaussians).reshape(capacity, GAUSSIAN_FLOATS)
        np.testing.assert_allclose(out[[0, 1, 2, 3], 3:6], -1.0 - math.log(1.6), rtol=1e-6)
        np.testing.assert_array_equal(out[[0, 2], 10], np.float32(0.3))
        assert (_read(adam).reshape(capacity, ADAM_FLOATS)[:4] == 0).all()
        results.append(out.tobytes())
    assert results[0] == results[1]


def test_recycle_plan_kernel_matches_the_mirror(cpu_device) -> None:
    rng = np.random.default_rng(7)
    plan_kernel = _kernel(cpu_device, "densify/recycle.slang", "recyclePlan")
    for _ in range(40):
        capacity = int(rng.integers(10, 5000))
        live = int(rng.integers(1, capacity + 1))
        dead = int(rng.integers(0, live + 1))
        eligible = int(rng.integers(0, live - dead + 1))
        over = int(rng.integers(0, eligible + 1))
        churn = rc.to_factor(rng.uniform(0.05, 0.4))
        budget = rc.to_factor(rng.uniform(1.02, 1.35)) if rng.random() < 0.5 else 0
        words = np.zeros(rc.PLAN_WORDS, np.uint32)
        words[rc.PLAN_ELIGIBLE], words[rc.PLAN_OVER] = eligible, over
        plan, post, counter = (_buffer(cpu_device, a) for a in (words, np.zeros(1, np.uint32), np.zeros(1, np.uint32)))
        plan_kernel.dispatch(thread_count=[1, 1, 1], pre_count_buf=_buffer(cpu_device, np.array([live], np.uint32)),
                             dead_total=_buffer(cpu_device, np.array([dead], np.uint32)), plan=plan,
                             post_count_buf=post, num_gaussians_counter=counter, churn=churn, budget=budget,
                             max_splats=capacity)
        want = rc.plan_tick(live=live, dead=dead, eligible=eligible, over=over, capacity=capacity, churn=churn,
                            budget=budget)
        assert rc.RecyclePlan.from_words(_read(plan, np.uint32)) == want
        assert _read(post, np.uint32)[0] == _read(counter, np.uint32)[0] == live + want.added


def _initial_peaks(capacity: int) -> np.ndarray:
    return (np.arange(capacity) * 0.01 + 0.3).astype(np.float32)


def _recycle_scene(cpu_device, capacity: int, rule: int, sh: bool = False):
    """Ten splats, three dead (2, 5, 8), sources drawn in a fixed order; the plan relocates 3 and adds 2."""
    n = 10
    log_scales = np.full((n, 3), -3.0, np.float32)
    log_scales[:, 0] = np.where(np.arange(n) % 2 == 0, -1.0, -3.0)     # even: large (split), odd: small (clone)
    g = _gaussians(capacity, np.arange(n)[:, None] * np.ones(3), log_scales, np.tile([1.0, 0, 0, 0], (n, 1)),
                   np.full(n, 1.0))
    action = np.zeros(capacity, np.uint32)
    action[[2, 5, 8]] = 3
    dead = (action[:n] == 3).astype(np.uint32)
    offsets = np.zeros(capacity, np.uint32)
    offsets[:n] = np.concatenate([[0], np.cumsum(dead)[:-1]])
    sorted_values = np.zeros(capacity, np.uint32)
    sorted_values[:5] = [6, 3, 4, 1, 0]
    words = np.zeros(rc.PLAN_WORDS, np.uint32)
    words[[rc.PLAN_SOURCES, rc.PLAN_RELOCATED, rc.PLAN_ADDED]] = [5, 3, 2]
    buffers = SimpleNamespace(
        gaussians=_buffer(cpu_device, g, 4 * GAUSSIAN_FLOATS),
        adam=_buffer(cpu_device, np.ones((capacity, ADAM_FLOATS), np.float32), 4 * ADAM_FLOATS),
        action=_buffer(cpu_device, action), pre=_buffer(cpu_device, np.array([n], np.uint32)),
        dead_list=_buffer(cpu_device, np.zeros(capacity, np.uint32)),
        peak=_buffer(cpu_device, _initial_peaks(capacity).view(np.uint32)),
        last=_buffer(cpu_device, np.arange(capacity, dtype=np.uint32) + 100))
    _kernel(cpu_device, "densify/recycle.slang", "recycleDeadList").dispatch(
        thread_count=[capacity, 1, 1], pre_count_buf=buffers.pre, action=buffers.action,
        dead_offsets=_buffer(cpu_device, offsets), dead_list=buffers.dead_list, max_splats=capacity)
    kwargs = dict(gaussians=buffers.gaussians, adam_state=buffers.adam, sorted_values=_buffer(cpu_device, sorted_values),
                  dead_list=buffers.dead_list, action=buffers.action, plan=_buffer(cpu_device, words),
                  pre_count_buf=buffers.pre, peak_weight=buffers.peak, last_rendered=buffers.last, carry_peak=1,
                  carry_rendered=1, split_rule=rule, split_opacity=0.5, scale_thresh=0.1, max_splats=capacity)
    if sh:
        rest_floats = 9
        feature_words = (rest_floats + 1) // 2
        features = np.zeros((capacity, feature_words), np.uint32)
        features[:n] = np.arange(n)[:, None] * 1000 + np.arange(feature_words)
        buffers.features = _buffer(cpu_device, features)
        buffers.adam_rest = _buffer(cpu_device, np.ones(capacity * rest_floats * 2, np.uint32))
        kwargs.update(features_rest=buffers.features, adam_rest=buffers.adam_rest, rest_floats=rest_floats)
    _kernel(cpu_device, "densify/recycle.slang", "recycleSplitSH" if sh else "recycleSplit").dispatch(
        thread_count=[capacity, 1, 1], **kwargs)
    return g, buffers


SOURCES, DESTINATIONS = [6, 3, 4, 1, 0], [2, 5, 8, 10, 11]


def test_recycle_moves_dead_slots_onto_long_axis_halves(cpu_device) -> None:
    capacity = 16
    g, b = _recycle_scene(cpu_device, capacity, rule=1)
    out = _read(b.gaussians).reshape(capacity, GAUSSIAN_FLOATS)
    moments = _read(b.adam).reshape(capacity, ADAM_FLOATS)
    peaks, last = _read(b.peak), _read(b.last, np.uint32)
    np.testing.assert_array_equal(_read(b.dead_list, np.uint32)[:3], [2, 5, 8])
    for src, dest in zip(SOURCES, DESTINATIONS):
        (plus, minus), scale, logit = rc.long_axis_split(g[src, 0:3], g[src, 3:6], g[src, 6:10], 1.0, 0.5)
        np.testing.assert_allclose(out[src, 0:3], plus, atol=2e-6)
        np.testing.assert_allclose(out[dest, 0:3], minus, atol=2e-6)
        np.testing.assert_allclose(out[dest, 10], logit, atol=2e-6)
        np.testing.assert_array_equal(out[dest, 11:14], g[src, 11:14])
        assert (moments[src] == 1.0).all() and (moments[dest] == 0.0).all()
        assert peaks[src] == peaks[dest] == _initial_peaks(capacity)[src] * np.float32(0.5)
        assert last[dest] == 100 + src
    assert (_read(b.action, np.uint32)[[2, 5, 8]] == 0).all(), "filled dead slots are live again"
    for untouched in (7, 9):
        np.testing.assert_array_equal(out[untouched], g[untouched])
    assert (out[12:] == 0).all()


def test_recycle_with_the_3dgs_rule_splits_large_and_clones_small(cpu_device) -> None:
    capacity = 16
    g, b = _recycle_scene(cpu_device, capacity, rule=0, sh=True)
    out = _read(b.gaussians).reshape(capacity, GAUSSIAN_FLOATS)
    moments = _read(b.adam).reshape(capacity, ADAM_FLOATS)
    features = _read(b.features, np.uint32).reshape(capacity, -1)
    adam_rest = _read(b.adam_rest, np.uint32).reshape(-1, capacity)
    peaks = _read(b.peak)
    for src, dest in zip(SOURCES, DESTINATIONS):
        np.testing.assert_array_equal(features[dest], features[src])
        assert (adam_rest[:, dest] == 0).all()
        assert peaks[dest] == peaks[src] == _initial_peaks(capacity)[src]
        if src % 2 == 0:      # large: split, both halves from zero moments
            for slot in (src, dest):
                np.testing.assert_allclose(out[slot, 3:6], g[src, 3:6] - math.log(1.6), rtol=1e-6)
            assert (moments[src] == 0).all() and (adam_rest[:, src] == 0).all()
        else:                 # small: cloned, the source as it was
            np.testing.assert_array_equal(out[dest], g[src])
            np.testing.assert_array_equal(out[src], g[src])
            assert (moments[src] == 1).all() and (adam_rest[:, src] == 1).all()
        assert (moments[dest] == 0).all()


def test_inherit_scales_the_peak_of_long_axis_halves(cpu_device) -> None:
    capacity = 8
    tail = np.array([0, 1, 1, 2, 2, 2, 2, 2], np.uint32)                # parents 0 and 2 grow
    action = np.array([1, 0, 2, 0, 0, 0, 0, 0], np.uint32)             # 0 split, 2 cloned
    for scale, want in ((0.5, [0.2, 0.5, 0.6, 0.2, 0.6]), (1.0, [0.4, 0.5, 0.6, 0.4, 0.6])):
        peaks = _buffer(cpu_device, np.array([0.4, 0.5, 0.6, 0, 0, 0, 0, 0], np.float32).view(np.uint32))
        last = _buffer(cpu_device, np.array([1, 2, 3, 0, 0, 0, 0, 0], np.uint32))
        _kernel(cpu_device, "densify/peak_weight.slang", "inheritPeak").dispatch(
            thread_count=[capacity, 1, 1], tail_offsets=_buffer(cpu_device, tail),
            pre_count_buf=_buffer(cpu_device, np.array([3], np.uint32)),
            post_count_buf=_buffer(cpu_device, np.array([5], np.uint32)), peak_weight=peaks, last_rendered=last,
            action=_buffer(cpu_device, action), carry_peak=1, carry_rendered=1, split_peak_scale=scale,
            max_splats=capacity)
        np.testing.assert_array_equal(_read(peaks)[:5], np.float32(want))
        np.testing.assert_array_equal(_read(last, np.uint32)[:5], [1, 2, 3, 1, 3])


# ---------------------------------------------------------------------------------------------- GPU


SIZE = 32


def _pipeline(gpu_device, **kwargs):
    from _pipeline_testkit import TestPipeline
    return TestPipeline(device=gpu_device, width=SIZE, height=SIZE, max_splats=32, **kwargs)


def _splats(x, opacity, scale=0.3) -> dict:
    count = len(x)
    log_scales = np.log(np.full((count, 3), scale, np.float32))
    log_scales[:, 0] += 0.5                                     # a long x axis
    return {
        "means": np.stack([np.asarray(x, np.float32), np.zeros(count), np.full(count, 5.0)], axis=1)
        .astype(np.float32),
        "log_scales": log_scales,
        "rot_quats": np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (count, 1)),
        "opacities": np.asarray(opacity, np.float32),
        "color_logits": np.zeros((count, 3), np.float32),
    }


def _set_statistics(pipeline, grads, views) -> None:
    from engine.backend.compute.fixed_point import fixed_point_format

    fmt = fixed_point_format(pipeline.slang_session)
    count = len(grads)
    r = pipeline.buffers.densification
    full_views = np.zeros(pipeline.max_splats, np.uint32)
    full_views[:count] = views
    full_grads = np.zeros(pipeline.max_splats, fmt.dtype)
    full_grads[:count] = (np.asarray(grads, np.float64) * np.asarray(views) * float(fmt.scale)).astype(fmt.dtype)
    r.visibility_count.storage.copy_from_numpy(full_views)
    r.grad_mean_2d_mag.storage.copy_from_numpy(full_grads)


# The densifier scales the gradient threshold by W * H * 3: this one puts the gradients 3 and 4 of
# _recycle_input over it.
_OVER_2_5 = 2.5 / (SIZE * SIZE * 3.0)


def _tick(pipeline, *, growth_budget: int = 0, compact: bool = False, rule: int = 1, step: int = 500,
          grad_thresh: float = 1e9):
    tick = rc.RecycleTick(churn=rc.to_factor(0.5), budget=growth_budget, split_rule=rule, split_opacity=0.5,
                          seed=0, step=step, compact=compact)
    pipeline.simple_densifier.run(DensifyConfig(), grad_thresh=grad_thresh, scale_thresh=0.01,
                                  allow_scale_prune=False, recycle=tick)
    pipeline.runtime.wait_for_idle()
    return pipeline.simple_densifier.read_recycle_plan()


def _recycle_input(pipeline):
    """Eight splats: 1 and 4 too faint (pruned, so dead), 6 never seen; the others drawn by gradient."""
    x = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]
    opacity = [2.0, -9.0, 2.0, 2.0, -9.0, 2.0, 2.0, 2.0]
    pipeline.set_primitive_from_numpy(**_splats(x, opacity))
    pipeline.densify_stats.clear()
    _set_statistics(pipeline, [1.0, 1.0, 2.0, 3.0, 1.0, 4.0, 1.0, 0.5], [1, 1, 1, 1, 1, 1, 0, 1])
    return x


def test_recycle_tick_fills_dead_slots_with_drawn_halves(gpu_device) -> None:
    pipeline = _pipeline(gpu_device)
    _recycle_input(pipeline)
    before = pipeline.primitives.read().copy()
    plan = _tick(pipeline, grad_thresh=_OVER_2_5)
    # churn 0.5 of 8 = 4 events; 2 dead; threshold growth: 3 and 5 over 2.5, both splits relocate.
    assert (plan.dead, plan.relocated, plan.added, plan.eligible, plan.over) == (2, 2, 0, 5, 2)
    assert pipeline.primitives.count() == 8, "a tick without growth keeps the count"
    after = pipeline.primitives.read()
    weights = np.array([1.0, 0, 2.0, 3.0, 0, 4.0, 0, 0.5], np.float32)
    sources = rc.draw(weights, 2, seed=0, step=500)
    for src, dest in zip(sources, [1, 4]):
        (plus, minus), _, logit = rc.long_axis_split(before["mean"][src], before["log_scale"][src],
                                                     before["rot_quat"][src], float(before["opacity"][src]), 0.5)
        np.testing.assert_allclose(after["mean"][src], plus, atol=1e-5)
        np.testing.assert_allclose(after["mean"][dest], minus, atol=1e-5)
        np.testing.assert_allclose(after["opacity"][dest], logit, atol=1e-5)


def test_last_recycle_tick_compacts_the_dead_left_over(gpu_device) -> None:
    pipeline = _pipeline(gpu_device)
    _recycle_input(pipeline)
    tick = rc.RecycleTick(churn=rc.to_factor(0.13), budget=0, split_rule=1, split_opacity=0.5, seed=0, step=500,
                          compact=True)
    pipeline.simple_densifier.run(DensifyConfig(), grad_thresh=_OVER_2_5, scale_thresh=0.01, allow_scale_prune=False,
                                  recycle=tick)
    pipeline.runtime.wait_for_idle()
    plan = pipeline.simple_densifier.read_recycle_plan()
    assert (plan.events, plan.relocated) == (2, 2), "two over the threshold, two events"
    assert pipeline.primitives.count() == 8
    tick = rc.RecycleTick(churn=rc.to_factor(0.07), budget=0, split_rule=1, split_opacity=0.5, seed=0, step=600,
                          compact=True)
    _recycle_input(pipeline)
    pipeline.simple_densifier.run(DensifyConfig(), grad_thresh=_OVER_2_5, scale_thresh=0.01, allow_scale_prune=False,
                                  recycle=tick)
    pipeline.runtime.wait_for_idle()
    # One event: one split fills a dead slot, the other goes to the tail, the other dead slot is compacted
    # away: 8, the threshold's 6 live + 2 splits.
    assert pipeline.primitives.count() == 8


def _eta(pipeline) -> np.ndarray:
    eta = pipeline.buffers.eta
    planes = [eta.n_total, *eta.components.values()]
    return np.stack([p.storage.to_numpy().view(np.uint32)[:pipeline.max_splats] for p in planes])


@pytest.mark.parametrize("rule", [0, 1])
def test_recycling_between_structure_passes_clears_only_the_moved_scores(gpu_device, rule) -> None:
    """Structure-aware densification keeps its eta scores in their slots: the halves start from none."""
    pipeline = _pipeline(gpu_device)
    _recycle_input(pipeline)
    eta = pipeline.buffers.eta
    for k, plane in enumerate([eta.n_total, *eta.components.values()]):
        plane.storage.copy_from_numpy(np.arange(pipeline.max_splats, dtype=np.uint32) + 100 * (k + 1))
    before_eta, before = _eta(pipeline), pipeline.primitives.read().copy()
    tick = rc.RecycleTick(churn=rc.to_factor(0.5), budget=rc.to_factor(1.3), split_rule=rule, split_opacity=0.5,
                          seed=0, step=500, compact=False)
    # scale_thresh 0.5: with the 3DGS rule, the long splats (x axis 0.49) clone, so their sources keep the scores.
    pipeline.simple_densifier.run(DensifyConfig(), grad_thresh=1e9, scale_thresh=0.5, allow_scale_prune=False,
                                  carry_eta=True, recycle=tick)
    pipeline.runtime.wait_for_idle()
    plan = pipeline.simple_densifier.read_recycle_plan()
    assert (plan.relocated, plan.added) == (2, 2)
    weights = np.array([1.0, 0, 2.0, 3.0, 0, 4.0, 0, 0.5], np.float32)
    sources = rc.draw(weights, 4, seed=0, step=500)
    dests = [1, 4, 8, 9]
    cleared = set(dests) | (set(int(s) for s in sources) if rule == 1 else set())
    after_eta = _eta(pipeline)
    for i in range(10):
        if i in cleared:
            assert not after_eta[:, i].any(), f"slot {i} was moved: its scores start again"
        else:
            np.testing.assert_array_equal(after_eta[:, i], before_eta[:, i])
    if rule == 0:
        after = pipeline.primitives.read()
        for src, dest in zip(sources, dests):
            np.testing.assert_array_equal(after["mean"][dest], before["mean"][src])   # a clone


def test_recycle_budget_grows_at_the_tail(gpu_device) -> None:
    pipeline = _pipeline(gpu_device)
    _recycle_input(pipeline)
    plan = _tick(pipeline, growth_budget=rc.to_factor(1.3))
    # E = 4: 2 relocations, then min(ceil(1.3 * 8) - 8, 4 - 2) = 2 at the tail.
    assert (plan.relocated, plan.added) == (2, 2)
    assert pipeline.primitives.count() == 10


def test_recycle_pairing_repeats_exactly(gpu_device) -> None:
    results = []
    for _ in range(2):
        pipeline = _pipeline(gpu_device)
        _recycle_input(pipeline)
        _tick(pipeline, growth_budget=rc.to_factor(1.3))
        results.append(pipeline.primitives.read().tobytes())
    assert results[0] == results[1]


def test_recycle_keys_match_the_mirror(gpu_device) -> None:
    """The GPU keys are -log(u) / s of the CPU mirror, and the sort's first sources are its draw."""
    pipeline = _pipeline(gpu_device)
    _recycle_input(pipeline)
    _tick(pipeline)
    keys = pipeline.sort.resources.keys_lo.storage.to_numpy().view(np.float32)[:8]
    weights = np.array([1.0, 0, 2.0, 3.0, 0, 4.0, 0, 0.5], np.float32)
    want = rc.selection_keys(weights, seed=0, step=500)
    finite = np.isfinite(want)
    np.testing.assert_allclose(np.sort(keys[np.isfinite(keys)]), np.sort(want[finite]), rtol=1e-5)


def test_recycle_is_the_same_on_the_int32_fixed_point_path(gpu_device) -> None:
    from _gpu_testkit import get_slang_session

    results = []
    for defines in (None, {"FIXED_POINT_INT32": "1"}):
        pipeline = _pipeline(gpu_device, slang_session=get_slang_session(gpu_device, defines))
        _recycle_input(pipeline)
        _tick(pipeline, growth_budget=rc.to_factor(1.3))
        results.append(pipeline.primitives.read().tobytes())
    assert results[0] == results[1]


def test_long_axis_split_on_the_gpu_matches_the_reference(gpu_device) -> None:
    """The SPLIT action under --split-rule long-axis through a whole simple tick."""
    pipeline = _pipeline(gpu_device)
    pipeline.set_primitive_from_numpy(**_splats([-1.0, 1.0], [2.0, 2.0], scale=0.5))
    before = pipeline.primitives.read().copy()
    pipeline.densify_stats.clear()
    _set_statistics(pipeline, [1.0, 0.0], [1, 1])
    pipeline.simple_densifier.set_split(1, 0.53)
    pipeline.simple_densifier.run(DensifyConfig(), grad_thresh=1e-9, scale_thresh=0.01, allow_scale_prune=False)
    pipeline.runtime.wait_for_idle()
    after = pipeline.primitives.read()
    assert after.shape[0] == 3
    (plus, minus), scale, logit = rc.long_axis_split(before["mean"][0], before["log_scale"][0],
                                                     before["rot_quat"][0], float(before["opacity"][0]), 0.53)
    np.testing.assert_allclose(after["mean"][0], plus, atol=1e-5)
    np.testing.assert_allclose(after["mean"][2], minus, atol=1e-5)
    np.testing.assert_allclose(after["log_scale"][2], scale, atol=1e-5)
    np.testing.assert_allclose(after["opacity"][[0, 2]], logit, atol=1e-5)


@pytest.mark.gpu
def test_split_and_relocation_agree_across_apis() -> None:
    """The same fixed input through a long-axis split tick and a budget recycling tick on every requested API
    (Vulkan and Direct3D 12 with --require-backends vulkan,d3d12): the same splats in the same slots."""
    from _gpu_testkit import BACKENDS, backend_enabled, get_gpu_device

    results = {}
    for backend in (b for b in BACKENDS if backend_enabled(b)):
        pipeline = _pipeline(get_gpu_device(backend))
        pipeline.set_primitive_from_numpy(**_splats([-1.0, 1.0], [2.0, 2.0], scale=0.5))
        pipeline.densify_stats.clear()
        _set_statistics(pipeline, [1.0, 0.0], [1, 1])
        pipeline.simple_densifier.set_split(1, 0.53)
        pipeline.simple_densifier.run(DensifyConfig(), grad_thresh=1e-9, scale_thresh=0.01, allow_scale_prune=False)
        pipeline.runtime.wait_for_idle()
        _recycle_input(pipeline)
        _tick(pipeline, growth_budget=rc.to_factor(1.3))
        results[backend] = pipeline.primitives.read()
    if len(results) < 2:
        pytest.skip("one API requested: nothing to compare")
    first, *others = results.values()
    for other in others:
        for field in ("mean", "log_scale", "rot_quat", "opacity"):
            np.testing.assert_allclose(other[field], first[field], rtol=1e-5, atol=1e-6)


def test_split_rule_off_leaves_densification_bit_identical(gpu_device) -> None:
    """The 3DGS rule ignores k, and a recycling-capable pipeline densifies as before when not recycling."""
    results = []
    for k in (None, 0.55):
        pipeline = _pipeline(gpu_device)
        pipeline.set_primitive_from_numpy(**_splats([-1.0, 1.0, 2.0], [2.0, 2.0, -9.0], scale=0.5))
        pipeline.densify_stats.clear()
        _set_statistics(pipeline, [1.0, 0.0, 1.0], [1, 1, 1])
        if k is not None:
            pipeline.simple_densifier.set_split(0, k)
        pipeline.simple_densifier.run(DensifyConfig(), grad_thresh=1e-9, scale_thresh=0.01, allow_scale_prune=False)
        pipeline.runtime.wait_for_idle()
        results.append(pipeline.primitives.read().tobytes())
    assert results[0] == results[1]
