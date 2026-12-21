# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The dead-splat test (#68): a per-splat peak contribution max(alpha * T) with a half-life, the last step a
splat was rendered, and the densify-tick rules built on them.

CPU: the host clock against a direct decayed maximum, the adaptive floor, the statistics, the memory the
buffers cost, and the flags. GPU: the backward's peak against the forward, the same peak on the int32
fixed-point path, children, resets, compaction and the Morton re-sort carrying it, the rules, and "off"
leaving training bit-identical.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from engine.backend.densify.peak import (
    REBASE_HALF_LIVES,
    PeakWeightClock,
    adapt_dead_weight,
    dead_splat_stats,
)
from engine.backend.memory import buffers
from engine.config.config import (
    DeadSplatConfig,
    DensificationProperties,
    DensifyConfig,
    IterationContextualVariables,
    ScheduleConfig,
    StructureConfig,
    tracking_buffers,
)
from engine.config.config_types import DensificationMode

SIZE = 32


# ---------------------------------------------------------------------------------------------- CPU


def _stored_scheme(contributions: np.ndarray, half_life: float, ticks: set[int]) -> tuple[np.ndarray, int]:
    """The GPU's arithmetic in float32: W = max(W, c * 2^((t-b)/h)), rebased past 24 half-lives and on ticks."""
    clock = PeakWeightClock(half_life)
    stored = np.zeros(contributions.shape[1], np.float32)
    for step, row in enumerate(contributions, start=1):
        if not clock.started:
            clock.start(step)
        elif clock.due_for_rebase(step):
            stored = (stored * np.float32(clock.rebase(step))).astype(np.float32)
        scaled = (row.astype(np.float32) * np.float32(clock.step_scale(step))).astype(np.float32)
        stored = np.maximum(stored, scaled)
        if step in ticks:
            stored = (stored * np.float32(clock.rebase(step))).astype(np.float32)
    return stored, clock.base


def test_stored_peak_decodes_to_the_decayed_maximum() -> None:
    """Several rebases (past 24 half-lives and on ticks) keep the decoded peak equal to the direct definition."""
    rng = np.random.default_rng(68)
    half_life, steps = 3.0, 200
    contributions = rng.random((steps, 64)) ** 3
    contributions[rng.random((steps, 64)) < 0.7] = 0.0      # most steps do not see a splat
    stored, base = _stored_scheme(contributions, half_life, ticks={50, 100, 150})
    assert base != 1, "the run must have rebased"

    ages = steps - np.arange(1, steps + 1)
    direct = (contributions * 2.0 ** (-ages / half_life)[:, None]).max(axis=0)
    decoded = stored.astype(np.float64) * 2.0 ** (-(steps - base) / half_life)
    np.testing.assert_allclose(decoded, direct, rtol=4e-7, atol=1e-30)


def test_stored_peak_stays_inside_float_range() -> None:
    """alpha * T <= 1, so no stored value passes 2^24 before the clock rebases."""
    clock = PeakWeightClock(1.0)
    clock.start(1)
    largest = 0.0
    for step in range(2, 400):
        if clock.due_for_rebase(step):
            clock.rebase(step)
        largest = max(largest, clock.step_scale(step))
    assert largest <= 2.0 ** (REBASE_HALF_LIVES + 1)


def test_floor_backs_off_where_many_splats_are_faint_and_creeps_back() -> None:
    # 8% dead: the floor shrinks by sqrt(0.02 / 0.08) = 0.5.
    assert adapt_dead_weight(0.05, 8, 100, start=0.05) == pytest.approx(0.025)
    # 50% dead: never more than halved in one tick.
    assert adapt_dead_weight(0.05, 50, 100, start=0.05) == pytest.approx(0.025)
    # 3% dead: sqrt(2/3).
    assert adapt_dead_weight(0.04, 3, 100, start=0.05) == pytest.approx(0.04 * (2 / 3) ** 0.5)
    # Never under the lowest floor.
    assert adapt_dead_weight(0.006, 90, 100, start=0.05) == pytest.approx(0.005)
    # Few deaths: up by 10%, never past the start.
    assert adapt_dead_weight(0.02, 1, 100, start=0.05) == pytest.approx(0.022)
    assert adapt_dead_weight(0.049, 0, 100, start=0.05) == pytest.approx(0.05)
    assert adapt_dead_weight(0.05, 0, 0, start=0.05) == pytest.approx(0.05)


def test_statistics_count_each_splat_once_in_rule_order() -> None:
    logit = lambda p: np.log(p / (1 - p))  # noqa: E731
    weights = np.array([0.5, 0.01, 0.01, 0.5, 0.5, 0.01], np.float32)
    last = np.array([100, 100, 100, 10, 100, 100], np.uint32)
    opacity = logit(np.array([0.9, 0.9, 0.001, 0.9, 0.9, 0.9]))
    scales = np.log(np.full((6, 3), 0.001))
    scales[4, 0] = np.nan
    scales[5] = np.log(2.0)                                   # large and faint
    stats = dead_splat_stats(weights, last, opacity, scales, step=100, floor=0.05, stale_steps=50,
                             t_opacity=0.005, large_scale=1.0)
    assert (stats.live, stats.by_opacity, stats.by_weight, stats.by_stale, stats.not_finite) == (6, 1, 2, 1, 1)
    assert (stats.large, stats.large_faint) == (1, 1)
    assert "dead by opacity 16.7%" in stats.line(100, 0.05)


def _count_allocation(monkeypatch, **flags) -> dict[str, int]:
    """Run the production allocation recipe with metadata-only buffers."""
    def layout(stride):
        return SimpleNamespace(buffer_layout=SimpleNamespace(reflection=SimpleNamespace(stride=stride)))

    types = SimpleNamespace(gaussian=layout(56), adam=layout(112), sh_moments=layout(8),
                            projected=layout(28), blend=layout(40), gaussian_layout=None)
    monkeypatch.setattr(buffers, "_reflect_types", lambda _module: types)
    counter = buffers._AllocationCounter(16, 16)
    sizes = {}

    def typed_buffer(label, dtype, *shape, _orig=counter.typed_buffer):
        before = counter.total
        result = _orig(label, dtype, *shape)
        sizes[label] = counter.total - before
        return result

    counter.typed_buffer = typed_buffer
    buffers.allocate(None, None, 6_000_000, 16, 16, max_sort_pairs=1, _allocator=counter, **flags)
    sizes["total"] = counter.total
    return sizes


def test_tracking_costs_eight_bytes_per_splat_only_when_used(monkeypatch) -> None:
    off = _count_allocation(monkeypatch)
    on = _count_allocation(monkeypatch, **tracking_buffers(DeadSplatConfig(weight=0.05, after_epochs=2)))
    assert off["densification.peak_weight"] == off["densification.last_rendered"] == 4
    assert on["densification.peak_weight"] == on["densification.last_rendered"] == 4 * 6_000_000
    assert on["total"] - off["total"] == 8 * 6_000_000 - 8      # 48 MB at 6M splats
    rendered_only = _count_allocation(monkeypatch, **tracking_buffers(DeadSplatConfig(after_epochs=2)))
    assert rendered_only["total"] - off["total"] == 4 * 6_000_000 - 4


def test_tracking_buffers_follow_the_flags() -> None:
    assert tracking_buffers(None) == {"view_size": False, "peak_weight": False, "last_rendered": False}
    assert tracking_buffers(DeadSplatConfig(weight=0.05)) == {"view_size": False, "peak_weight": True, "last_rendered": True}
    assert tracking_buffers(DeadSplatConfig(stats=True)) == {"view_size": False, "peak_weight": True, "last_rendered": True}
    assert tracking_buffers(DeadSplatConfig(after_epochs=2)) == {"view_size": False, "peak_weight": False, "last_rendered": True}
    assert not DeadSplatConfig(stats=True).prunes and DeadSplatConfig(after_epochs=2).prunes


def test_flags_default_to_0_02_and_resolve() -> None:
    """On by default since #110, with the not-rendered test at 2 epochs; --opacity-control reset alone turns the
    peak test off, as before."""
    from engine.config.resolve import RunConfig
    from engine.frontend.cli import build_parser

    default = RunConfig.from_args(build_parser().parse_args(["--scene", "x"]), 10.0).dead_splats
    assert default == DeadSplatConfig(weight=0.02, after_epochs=2.0) and default.enabled
    resets = RunConfig.from_args(build_parser().parse_args(["--scene", "x", "--opacity-control", "reset"]), 10.0)
    assert resets.dead_splats == DeadSplatConfig(after_epochs=2.0) and not resets.dead_splats.tracks_peak
    args = build_parser().parse_args(["--scene", "x", "--dead-weight", "0.05", "--dead-after-epochs", "2",
                                      "--max-dead-fraction", "0.03", "--dead-splat-stats"])
    dead = RunConfig.from_args(args, 10.0).dead_splats
    assert (dead.weight, dead.after_epochs, dead.max_dead_fraction, dead.stats) == (0.05, 2.0, 0.03, True)


@pytest.mark.parametrize("flag", ["--dead-weight", "--dead-after-epochs"])
def test_negative_dead_flags_are_rejected(flag: str) -> None:
    from engine.config.validation import ConfigError, validate_training_config
    from engine.frontend.cli import build_parser

    args = build_parser().parse_args(["--scene", "x", flag, "-1"])
    with pytest.raises(ConfigError, match=flag):
        validate_training_config(args, n_cams=8, n_train=7, n_test=1)


def test_the_tick_after_a_reset_is_marked() -> None:
    from engine.frontend.schedule import TrainingSchedule

    schedule = TrainingSchedule(ScheduleConfig(
        iterations=3000, densify_from=100, densify_to=1900, densify_every=100, reset_every=1200,
        densify_mode=DensificationMode.SIMPLE, sad_structure_every=500, sad_accum_every=10,
        preview_every=0, log_every=0, render_all_every=0, eval_every=0, psnr_curve_enabled=False,
        psnr_curve_every=0, morton_every=0, stream_every=10, mip_enabled=False))
    marked = [it for it in range(1, 3001) if schedule.events_at(it).after_reset]
    assert marked == [1300]


# ---------------------------------------------------------------------------------------------- GPU


def _pipeline(gpu_device, dead=DeadSplatConfig(weight=0.05, after_epochs=2.0), **kwargs):
    from _pipeline_testkit import TestPipeline
    return TestPipeline(device=gpu_device, width=SIZE, height=SIZE, max_splats=16,
                        dead_splats=dead, **kwargs)


def _camera():
    from engine.data.dataset import simple_camera
    return simple_camera(width=SIZE, height=SIZE, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0),
                         up=(0.0, 1.0, 0.0), fovy_degrees=60.0)


def _splats(x, z, opacity, scale=0.3) -> dict:
    count = len(x)
    return {
        "means": np.stack([x, np.zeros(count), z], axis=1).astype(np.float32),
        "log_scales": np.log(np.full((count, 3), scale, np.float32)),
        "rot_quats": np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (count, 1)),
        "opacities": np.asarray(opacity, np.float32),
        "color_logits": np.zeros((count, 3), np.float32),
    }


def _contextual(track_peak=True, track_rendered=True) -> IterationContextualVariables:
    return IterationContextualVariables(
        hardness_value=1.0, sh_degree=0,
        densification_variables=DensificationProperties(track_peak=track_peak, track_rendered=track_rendered))


def _backward(pipeline, camera, step: int, **flags) -> None:
    contextual = _contextual(**flags)
    with pipeline.commands.recording("peak_backward"):
        pipeline.rasterize(camera, contextual)
        pipeline.record_backward(contextual, step)
    pipeline.runtime.wait_for_idle()


def _peaks(pipeline, count: int) -> tuple[np.ndarray, np.ndarray]:
    densification = pipeline.buffers.densification
    raw = densification.peak_weight.storage.to_numpy().view(np.uint32)[:count].copy()
    last = densification.last_rendered.storage.to_numpy().view(np.uint32)[:count].copy()
    return raw, last


def _set_peaks(pipeline, peaks, last) -> None:
    densification = pipeline.buffers.densification
    full = np.zeros(pipeline.max_splats, np.float32)
    full[:len(peaks)] = peaks
    densification.peak_weight.storage.copy_from_numpy(full.view(np.uint32))
    steps = np.zeros(pipeline.max_splats, np.uint32)
    steps[:len(last)] = last
    densification.last_rendered.storage.copy_from_numpy(steps)


def test_backward_keeps_the_decayed_peak_of_alpha_t(gpu_device) -> None:
    """Front splat: its peak is its largest alpha; back splat: max of alpha * (1 - front). Opacities change
    each step and the half-life of one step forces rebases; splats 2 and 3 are never rendered."""
    pipeline = _pipeline(gpu_device)
    pipeline.peak.set_half_life(1.0)
    camera = _camera()
    sets = [[0.6, 0.8], [0.3, 0.95], [0.9, 0.2]]
    per_set = []
    for front_op, back_op in sets:
        pipeline.set_primitive_from_numpy(**_splats([0.0], [2.0], [front_op]))
        pipeline.render(camera)
        front = pipeline.read_output_image()[..., 3].astype(np.float64)
        pipeline.set_primitive_from_numpy(**_splats([0.1], [3.0], [back_op]))
        pipeline.render(camera)
        back = pipeline.read_output_image()[..., 3].astype(np.float64)
        per_set.append([front.max(), (back * (1.0 - front)).max()])

    x, z = [0.0, 0.1, 50.0, 0.0], [2.0, 3.0, 2.0, -5.0]
    pipeline.set_primitive_from_numpy(**_splats(x, z, [*sets[0], 0.9, 0.9]))
    steps = 60
    contributions = np.zeros((steps, 4))
    for step in range(1, steps + 1):
        chosen = sets[step % 3]
        pipeline.set_gaussians(**_splats(x, z, [*chosen, 0.9, 0.9]))
        _backward(pipeline, camera, step)
        contributions[step - 1, :2] = per_set[step % 3]
    assert pipeline.peak.clock.base > 1, "the run must have rebased"

    raw, last = _peaks(pipeline, 4)
    decoded = raw.view(np.float32).astype(np.float64) * 2.0 ** (-(steps - pipeline.peak.clock.base))
    ages = steps - np.arange(1, steps + 1)
    expected = (contributions * 2.0 ** -ages[:, None]).max(axis=0)
    seeds = np.array([*sets[1], 0.9, 0.9]) * 2.0 ** -(steps - 1)     # initPeak at step 1, with step 1's set
    np.testing.assert_allclose(decoded[:2], np.maximum(expected, seeds)[:2], rtol=1e-3)
    np.testing.assert_allclose(decoded[2:], seeds[2:], rtol=1e-5)    # never rendered: only the seed decays
    assert list(last) == [steps, steps, 0, 0]


def test_peak_is_the_same_on_the_int32_fixed_point_path(gpu_device) -> None:
    """A max does not depend on the order of the atomics nor on the gradient format: the same bits."""
    from _gpu_testkit import get_slang_session

    camera = _camera()
    results = []
    for defines in (None, {"FIXED_POINT_INT32": "1"}):
        pipeline = _pipeline(gpu_device, slang_session=get_slang_session(gpu_device, defines))
        pipeline.set_primitive_from_numpy(**_splats([0.0, 0.1, -0.2], [2.0, 3.0, 2.5], [0.6, 0.8, 0.5]))
        for step in range(1, 6):
            _backward(pipeline, camera, step)
        results.append(_peaks(pipeline, 3))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    np.testing.assert_array_equal(results[0][1], results[1][1])


def test_tracking_off_leaves_training_bit_identical(gpu_device) -> None:
    """Allocated or not, tracked or not: the splats after training are the same bits."""
    from engine.backend.render.pipeline import TrainingPipeline
    from engine.config.config import AdamLRs

    camera = _camera()
    scene = _splats([0.0, 0.1, -0.2, 0.3], [2.0, 3.0, 2.5, 4.0], [0.6, 0.8, 0.5, 0.3])
    finals = []
    for dead, tracked in ((DeadSplatConfig(), False), (DeadSplatConfig(weight=0.05, after_epochs=2), False),
                          (DeadSplatConfig(weight=0.05, after_epochs=2), True)):
        pipeline = _pipeline(gpu_device, dead=dead)
        pipeline.set_primitive_from_numpy(**scene)
        for _ in range(4):
            TrainingPipeline.train_step(pipeline, camera, lrs=AdamLRs(),
                                        contextual=_contextual(tracked, tracked))
        pipeline.runtime.wait_for_idle()
        finals.append(pipeline.primitives.read().tobytes())
    assert finals[0] == finals[1] == finals[2]


def _arm(pipeline, step: int, min_weight: float, stale_steps: int) -> None:
    pipeline.peak.clock.start(step)
    pipeline.peak._rendered_started = True
    pipeline.peak.arm_tick(min_weight=min_weight, stale_steps=stale_steps)
    for densifier in (pipeline.simple_densifier, pipeline.structure_densifier):
        densifier.set_tick_step(step)


@pytest.mark.parametrize("structure", [False, True], ids=["simple", "structure"])
def test_dead_rules_prune_and_survivors_keep_their_values(gpu_device, structure: bool) -> None:
    pipeline = _pipeline(gpu_device)
    x = [-3.0, -1.0, 1.0, 3.0, 5.0]
    pipeline.set_primitive_from_numpy(**_splats(x, [5.0] * 5, [0.9] * 5))
    records = pipeline.primitives.read()
    records["mean"][3, 0] = np.nan                      # not finite
    pipeline.primitives.write(records)
    # Alive, dead by peak, dead by not rendered for 50 steps, not finite, alive (just above the floor).
    _set_peaks(pipeline, [0.2, 0.01, 0.3, 0.3, 0.051], [100, 100, 40, 100, 90])
    pipeline.densify_stats.clear()
    _arm(pipeline, 100, min_weight=0.05, stale_steps=50)

    if structure:
        pipeline.structure_densifier.densify(StructureConfig(opacity_cap=0.0), 0.0)
    else:
        pipeline.simple_densifier.run(DensifyConfig(), allow_scale_prune=False)
    pipeline.runtime.wait_for_idle()

    survivors = pipeline.primitives.read()
    np.testing.assert_allclose(survivors["mean"][:, 0], [-3.0, 5.0])
    raw, last = _peaks(pipeline, 2)
    np.testing.assert_array_equal(raw.view(np.float32), np.float32([0.2, 0.051]))
    np.testing.assert_array_equal(last, [100, 90])
    np.testing.assert_array_equal(pipeline.peak.read_dead_counts(), [1, 1, 1])


@pytest.mark.parametrize("structure", [False, True], ids=["simple", "structure"])
def test_unarmed_tick_prunes_nothing_new(gpu_device, structure: bool) -> None:
    """The rules run only on an armed tick; a disarmed one keeps a splat with no peak at all."""
    pipeline = _pipeline(gpu_device)
    pipeline.set_primitive_from_numpy(**_splats([-1.0, 1.0], [5.0, 5.0], [0.9, 0.9]))
    _set_peaks(pipeline, [0.0, 0.0], [0, 0])
    pipeline.densify_stats.clear()
    if structure:
        pipeline.structure_densifier.densify(StructureConfig(opacity_cap=0.0), 0.0)
    else:
        pipeline.simple_densifier.run(DensifyConfig(), allow_scale_prune=False)
    pipeline.runtime.wait_for_idle()
    assert pipeline.primitives.count() == 2


def test_children_inherit_the_parent_peak(gpu_device) -> None:
    """A clone and both halves of a split carry their parent's peak and last rendered step."""
    from engine.backend.compute.fixed_point import fixed_point_format

    pipeline = _pipeline(gpu_device)
    scene = _splats([-1.0, 1.0, 3.0], [5.0] * 3, [0.9] * 3)
    scene["log_scales"][0] = np.log(0.001)               # small: cloned
    scene["log_scales"][1] = np.log(1.0)                 # large: split
    pipeline.set_primitive_from_numpy(**scene)
    _set_peaks(pipeline, [0.3, 0.7, 0.9], [11, 22, 33])
    fmt = fixed_point_format(pipeline.slang_session)
    views = np.zeros(pipeline.max_splats, np.uint32)
    views[:3] = 1
    grad = np.zeros(pipeline.max_splats, fmt.dtype)
    grad[:2] = np.asarray(fmt.scale).astype(fmt.dtype)    # a gradient of 1: splat 2 stays as it is
    pipeline.densify_stats.clear()
    r = pipeline.buffers.densification
    r.visibility_count.storage.copy_from_numpy(views)
    r.grad_mean_2d_mag.storage.copy_from_numpy(grad)

    pipeline.simple_densifier.run(DensifyConfig(), grad_thresh=1e-6, scale_thresh=0.01,
                                  allow_scale_prune=False)
    pipeline.runtime.wait_for_idle()
    assert pipeline.primitives.count() == 5
    raw, last = _peaks(pipeline, 5)
    # Parents keep their slots; the clone of 0 and the second half of 1 follow in parent order.
    np.testing.assert_array_equal(raw.view(np.float32), np.float32([0.3, 0.7, 0.9, 0.3, 0.7]))
    np.testing.assert_array_equal(last, [11, 22, 33, 11, 22])


def test_inherit_fills_every_child_of_a_multi_child_split(gpu_device) -> None:
    """The structure split appends several children per parent: each takes the parent's values."""
    import slangpy as spy

    pipeline = _pipeline(gpu_device)
    pipeline.set_primitive_from_numpy(**_splats([0.0, 1.0, 2.0], [5.0] * 3, [0.9] * 3))
    _set_peaks(pipeline, [0.1, 0.2, 0.3], [7, 8, 9])
    r = pipeline.buffers.densification
    growth = np.zeros(pipeline.max_splats, np.uint32)
    growth[:3] = [3, 0, 2]                                # parent 0: three children, parent 2: two
    offsets = np.concatenate([[0], np.cumsum(growth)[:-1]]).astype(np.uint32)
    tail = spy.Tensor.empty(device=gpu_device, dtype="uint", shape=(pipeline.max_splats,),
                            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access)
    tail.storage.copy_from_numpy(offsets)
    r.pre_count.storage.copy_from_numpy(np.array([3], np.uint32))
    r.post_count.storage.copy_from_numpy(np.array([8], np.uint32))
    with pipeline.commands.recording("inherit"):
        pipeline.peak.inherit(tail)
    pipeline.runtime.wait_for_idle()
    raw, last = _peaks(pipeline, 8)
    np.testing.assert_array_equal(raw.view(np.float32), np.float32([0.1, 0.2, 0.3, 0.1, 0.1, 0.1, 0.3, 0.3]))
    np.testing.assert_array_equal(last, [7, 8, 9, 7, 7, 7, 9, 9])


@pytest.mark.parametrize("relative", [True, False], ids=["relative", "clamp"])
def test_opacity_reset_scales_the_peak(gpu_device, relative: bool) -> None:
    pipeline = _pipeline(gpu_device)
    pipeline.set_primitive_from_numpy(**_splats([0.0, 1.0], [5.0, 5.0], [0.9, 0.5]))
    _set_peaks(pipeline, [0.5, 0.2], [1, 1])
    pipeline.peak.clock.start(1)
    pipeline.opacity_reset.reset(DensifyConfig(reset_relative=relative, reset_decay=0.1,
                                               t_opacity_reset_value=0.01))
    pipeline.runtime.wait_for_idle()
    raw, _ = _peaks(pipeline, 2)
    ratio = np.array([0.1, 0.1]) if relative else np.array([0.01 / 0.9, 0.01 / 0.5])
    np.testing.assert_allclose(raw.view(np.float32), np.array([0.5, 0.2]) * ratio, rtol=1e-5)


def test_morton_reorder_carries_the_tracking(gpu_device) -> None:
    pipeline = _pipeline(gpu_device)
    x = [3.0, -3.0, 1.0, -1.0]
    pipeline.set_primitive_from_numpy(**_splats(x, [5.0] * 4, [0.9] * 4))
    _set_peaks(pipeline, [0.3, 0.6, 0.1, 0.4], [3, 6, 1, 4])
    pipeline.morton.reorder(np.array([-4.0, -1.0, 4.0]), np.array([4.0, 1.0, 6.0]))
    pipeline.runtime.wait_for_idle()
    moved = pipeline.primitives.read()["mean"][:, 0]
    raw, last = _peaks(pipeline, 4)
    by_x = {3.0: (0.3, 3), -3.0: (0.6, 6), 1.0: (0.1, 1), -1.0: (0.4, 4)}
    for slot, mean_x in enumerate(moved):
        assert (float(raw.view(np.float32)[slot]), int(last[slot])) == pytest.approx(by_x[float(mean_x)])
    assert list(moved) != x, "the re-sort must have moved the splats"
