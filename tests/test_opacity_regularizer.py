# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The decaying opacity regularizer on rendered splats, and --opacity-control (#70).

CPU: the weight's schedule (its mean over the run is lambda0, it ends at 0), the reset schedule of each
control mode (reset is today's, step for step), the flags and their checks. GPU: Adam adds
lambda * (x >= 0 ? 0.25 : sigmoid(x)(1 - sigmoid(x))) / N (N live splats, as lambda * mean(opacity)) to the
opacity logit's gradient of exactly the splats rendered this step, in float (not rounded away by the int32 fixed point), and weight 0 leaves the
step bit-identical.
"""

from __future__ import annotations

import numpy as np
import pytest

from engine.config.config import (
    DeadSplatConfig,
    RegularizationConfig,
    ScheduleConfig,
    ViewSizeConfig,
    tracking_buffers,
)
from engine.config.config_types import DensificationMode

BETA1 = 0.9
OPACITY_M = 20      # AdamMoments: mean m/v, log_scale m/v (3 each), rot m/v (4 each), then opacity m


# ---------------------------------------------------------------------------------------------- CPU


def test_weight_decays_to_zero_with_mean_lambda0() -> None:
    config = RegularizationConfig(opacity_weight=0.01)
    steps = 3000
    weights = np.array([config.opacity_weight_at(t, steps) for t in range(1, steps + 1)])
    assert weights[0] == pytest.approx(0.02, rel=1e-3)          # starts at 2 lambda0 (p = 1)
    assert weights[-1] == 0.0                                   # the last steps polish without pressure
    assert weights.mean() == pytest.approx(0.01, rel=1e-3)
    assert np.all(np.diff(weights) <= 0.0)
    # Over the densify window of a standard run (to 1900 of 3000): about 1.37 lambda0.
    assert weights[:1900].mean() == pytest.approx(0.01 * 1.367, rel=1e-2)


def test_weight_power_and_start() -> None:
    constant = RegularizationConfig(opacity_weight=0.005, opacity_decay=0.0)
    assert {constant.opacity_weight_at(t, 1000) for t in (1, 500, 999)} == {0.005}
    squared = RegularizationConfig(opacity_weight=0.01, opacity_decay=2.0)
    assert squared.opacity_weight_at(500, 1000) == pytest.approx(0.01 * 3 * 0.25)
    assert RegularizationConfig().opacity_weight_at(1, 1000) == 0.0
    # --opacity-control both: nothing until its reset.
    assert squared.opacity_weight_at(1200, 3000, start=1200) == 0.0
    assert squared.opacity_weight_at(1201, 3000, start=1200) > 0.0
    # Past the schedule's end (quality+ runs on): 0.
    assert squared.opacity_weight_at(5000, 3500) == 0.0


def _schedule(control: str, reset_every: int = 1200, densify_from: int = 100, densify_to: int = 1900,
              preview_every: int = 0):
    from engine.frontend.schedule import TrainingSchedule
    return TrainingSchedule(ScheduleConfig(
        iterations=3000, densify_from=densify_from, densify_to=densify_to, densify_every=100,
        reset_every=reset_every, densify_mode=DensificationMode.SIMPLE, sad_structure_every=500,
        sad_accum_every=10, preview_every=preview_every, log_every=0, render_all_every=0, eval_every=0,
        psnr_curve_enabled=False, psnr_curve_every=0, morton_every=0, stream_every=10, mip_enabled=False,
        opacity_control=control))


def _resets(schedule) -> list[int]:
    return [it for it in range(1, 3001) if schedule.events_at(it).opacity_reset]


def test_reset_control_keeps_todays_schedule() -> None:
    """Every event of the default control equals the formulas from before #70."""
    for reset_every, densify_from, densify_to in ((1200, 100, 1900), (500, 0, 2600), (300, 450, 1600)):
        schedule = _schedule("reset", reset_every, densify_from, densify_to, preview_every=200)
        old = [it for it in range(1, 3001)
               if it % reset_every == 0 and densify_from <= it <= densify_to]
        assert _resets(schedule) == old
        for it in range(1, 3001):
            ticks = [tick for tick in (it - 50, it - 350) if tick > 0 and tick % 200 == 0 and tick < 3000]
            expected = it == 3000 or any(it - tick == (350 if tick % reset_every == 0 else 50) for tick in ticks)
            assert schedule.events_at(it).preview == expected, it


def test_reg_control_never_resets_and_both_resets_once() -> None:
    assert _resets(_schedule("reset", 500, 100, 2600)) == [500, 1000, 1500, 2000, 2500]
    assert _resets(_schedule("reg", 500, 100, 2600)) == []
    assert _resets(_schedule("both", 500, 100, 2600)) == [500]
    assert _resets(_schedule("both", 500, 700, 2600)) == [1000]     # the first one in the window
    assert _schedule("both", 500, 700, 2600).first_reset() == 1000
    assert _resets(_schedule("both", 5000, 100, 1900)) == []
    # Without resets no tick is marked as following one, and previews are not pushed back.
    reg = _schedule("reg", 500, 100, 2600, preview_every=500)
    assert not any(reg.events_at(it).after_reset for it in range(1, 3001))
    assert reg.events_at(550).preview and not reg.events_at(850).preview


def test_regularizer_needs_the_rendered_step() -> None:
    assert tracking_buffers(None, 0.01) == {"view_size": False, "peak_weight": False, "last_rendered": True}
    assert tracking_buffers(DeadSplatConfig(), 0.0) == {"view_size": False, "peak_weight": False, "last_rendered": False}


def test_flags_resolve() -> None:
    from engine.config.resolve import RunConfig
    from engine.frontend.cli import build_parser

    default = RunConfig.from_args(build_parser().parse_args(["--scene", "x"]), 10.0)
    assert default.regularization.opacity_weight == 0.01 and default.regularization.opacity_decay == 1.0
    assert default.schedule.opacity_control == "reg"                       # the default since #110
    resets = RunConfig.from_args(build_parser().parse_args(["--scene", "x", "--opacity-control", "reset"]), 10.0)
    assert resets.regularization.opacity_weight == 0.0 and resets.schedule.opacity_control == "reset"
    given = build_parser().parse_args(["--scene", "x", "--opacity-control", "reset", "--opacity-reg", "0.002"])
    assert (given.opacity_reg, given.dead_weight) == (0.002, 0.0)
    args = build_parser().parse_args(["--scene", "x", "--opacity-reg", "0.005", "--opacity-reg-decay", "2",
                                      "--opacity-control", "both"])
    config = RunConfig.from_args(args, 10.0)
    assert (config.regularization.opacity_weight, config.regularization.opacity_decay) == (0.005, 2.0)
    assert config.schedule.opacity_control == "both"


@pytest.mark.parametrize(("flags", "message"), [
    (["--opacity-control", "reg", "--opacity-reg", "0"], "needs --opacity-reg"),
    (["--opacity-control", "both", "--opacity-reg", "0"], "needs --opacity-reg"),
    (["--opacity-reg", "-0.1"], "--opacity-reg must be"),
    (["--opacity-reg", "0.01", "--opacity-reg-decay", "-1"], "--opacity-reg-decay"),
])
def test_bad_flags_are_rejected(flags, message) -> None:
    from engine.config.validation import ConfigError, validate_training_config
    from engine.frontend.cli import build_parser

    args = build_parser().parse_args(["--scene", "x", *flags])
    with pytest.raises(ConfigError, match=message):
        validate_training_config(args, n_cams=8, n_train=7, n_test=1)


def test_reg_control_waits_as_long_for_the_big_scale_prune() -> None:
    """Without a first reset the big-scale prune keys on densify_from + reset_every."""
    from types import SimpleNamespace

    from engine.frontend.densification import DensificationController

    seen = []
    densifier = SimpleNamespace(run=lambda *_a, **kw: seen.append(kw["allow_scale_prune"]) or {})
    pipeline = SimpleNamespace(
        simple_densifier=densifier, structure_densifier=None, peak=None, last_submit_id=0,
        view_size_config=ViewSizeConfig(),
        commands=SimpleNamespace(recording=lambda _l: _null(), marker_group=lambda _l: _null()),
        densify_stats=SimpleNamespace(clear=lambda: None),
        morton=SimpleNamespace(reorder=lambda *_a, **_k: None))
    events = SimpleNamespace(structure=False, blend_prune=False, after_reset=False, mip_after_densify=False)
    for control in ("reset", "reg"):
        args = SimpleNamespace(prune_blend_weight=0.0, reset_every=1200, densify_from=100,
                               opacity_control=control, grad_thresh=2e-4, grow_scale3d=0.001,
                               prune_scale3d=0.1)
        controller = DensificationController(
            pipeline=pipeline, args=args, densify_mode=DensificationMode.SIMPLE, densify_cfg=None,
            structure_cfg=None, extent=1.0, center=(0.0, 0.0, 0.0), image_width=8, image_height=8,
            morton_world_min=None, morton_world_max=None,
            extinction_hardness_schedule=SimpleNamespace(notify_first_densification=lambda _it: None),
            queue_limiter=SimpleNamespace(record=lambda _id: None))
        for it in (1201, 1300, 1301):
            controller.run(it, events, 10)
    assert seen == [True, True, True, False, False, True]


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


# ---------------------------------------------------------------------------------------------- GPU


def _pipeline(gpu_device, weight: float = 0.01, **kwargs):
    from _pipeline_testkit import TestPipeline
    from engine.config.config import LossConfig

    p = TestPipeline(device=gpu_device, width=8, height=8, max_splats=16,
                     loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
                     regularization_config=RegularizationConfig(opacity_weight=weight), **kwargs)
    n = 4
    logits = np.array([-3.0, -0.5, 0.5, 3.0], np.float32)
    p.set_primitive_from_numpy(
        means=np.float32([[0, 0, 3]] * n), log_scales=np.log(np.full((n, 3), 0.2, np.float32)),
        rot_quats=np.tile(np.float32([1, 0, 0, 0]), (n, 1)),
        opacities=(1.0 / (1.0 + np.exp(-logits))).astype(np.float32),
        color_logits=np.zeros((n, 3), np.float32))
    p.optimizer.clear_state()
    p.optimizer.zero_grad()
    visible = p.buffers.raster.cluster_visible.storage
    visible.copy_from_numpy(np.ones(visible.size // 4, np.uint32))
    return p, logits


def _opacity_m(p, n: int = 4) -> np.ndarray:
    adam = np.frombuffer(p.buffers.adam.state.storage.to_numpy().tobytes(), dtype=np.float32)
    if adam.size < 28 * p.max_splats:
        pytest.skip("reads fp32 Adam moments")
    return adam.reshape(-1, 28)[:n, OPACITY_M].astype(np.float64)


def _adam_step(p, opacity_reg: float, rendered: list[int], step: int = 5) -> None:
    from engine.config.config import AdamLRs

    last = np.zeros(p.max_splats, np.uint32)
    last[:len(rendered)] = rendered
    p.buffers.densification.last_rendered.storage.copy_from_numpy(last)
    p.optimizer.step_count = step - 1
    with p.commands.recording("adam"):
        p.optimizer.record(AdamLRs(mean=0.0, scale=0.0, rot=0.0, opacity=0.0, color=0.0, sh_rest=0.0),
                           0, opacity_reg)
    p.runtime.wait_for_idle()


def test_adam_pulls_the_opacity_of_rendered_splats_only(gpu_device) -> None:
    p, logits = _pipeline(gpu_device)
    _adam_step(p, 0.01, rendered=[5, 5, 5, 4])         # splat 3 was last rendered a step ago
    s = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    expected = 0.01 * np.where(logits >= 0.0, 0.25, s * (1.0 - s)) / len(logits)   # / N live splats
    expected[3] = 0.0
    np.testing.assert_allclose(_opacity_m(p) / (1.0 - BETA1), expected, rtol=1e-5)


def test_tiny_weights_are_not_rounded_away_on_the_int32_path(gpu_device) -> None:
    """In float after the fixed-point decode: 1e-5 survives where the int32 quantum is 2.4e-4."""
    from _gpu_testkit import get_slang_session

    p, _ = _pipeline(gpu_device, slang_session=get_slang_session(gpu_device, {"FIXED_POINT_INT32": "1"}))
    _adam_step(p, 1e-5, rendered=[5, 5, 5, 5])
    np.testing.assert_allclose(_opacity_m(p)[2:] / (1.0 - BETA1), [2.5e-6 / 4, 2.5e-6 / 4], rtol=1e-4)


def test_weight_zero_leaves_the_step_bit_identical(gpu_device) -> None:
    """Weight 0, or a pipeline that never allocated the rendered step: today's step, bit for bit."""
    from engine.backend.compute.fixed_point import fixed_point_format

    results = []
    for weight, reg in ((0.0, 0.0), (0.01, 0.0), (0.0, 0.01)):
        p, _ = _pipeline(gpu_device, weight=weight)
        fmt = fixed_point_format(p.slang_session)
        rng = np.random.default_rng(70)
        for buffer in p.buffers.gradients.params.values():
            values = np.zeros(p.max_splats, fmt.dtype)
            values[:4] = (rng.normal(size=4) * 1e-2 * fmt.scale).astype(fmt.dtype)
            buffer.storage.copy_from_numpy(values)
        from engine.config.config import AdamLRs
        p.optimizer.step_count = 4
        if weight > 0.0:
            p.buffers.densification.last_rendered.storage.copy_from_numpy(np.full(p.max_splats, 5, np.uint32))
        with p.commands.recording("adam"):
            p.optimizer.record(AdamLRs(), 0, reg)
        p.runtime.wait_for_idle()
        results.append((p.primitives.read().tobytes(), p.buffers.adam.state.storage.to_numpy().tobytes()))
    assert results[0] == results[1] == results[2]


def test_training_step_tracks_rendered_splats_for_the_regularizer(gpu_device) -> None:
    """A train step with lambda > 0 stamps the splats it renders and pulls only them."""
    from engine.backend.render.pipeline import TrainingPipeline
    from engine.config.config import AdamLRs, IterationContextualVariables
    from engine.data.dataset import simple_camera

    p, _ = _pipeline(gpu_device)
    records = p.primitives.read()
    records["mean"][3] = [0.0, 0.0, -5.0]               # behind the camera: never rendered
    p.primitives.write(records)
    camera = simple_camera(width=8, height=8, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0),
                           up=(0.0, 1.0, 0.0), fovy_degrees=60.0)
    lrs = AdamLRs(mean=0.0, scale=0.0, rot=0.0, opacity=1e-2, color=0.0, sh_rest=0.0)
    before = p.primitives.read()["opacity"].copy()
    TrainingPipeline.train_step(p, camera, lrs=lrs, contextual=IterationContextualVariables(
        hardness_value=1.0, sh_degree=0, opacity_reg=0.05))
    p.runtime.wait_for_idle()
    last = p.buffers.densification.last_rendered.storage.to_numpy().view(np.uint32)[:4]
    assert list(last[:3]) == [1, 1, 1] and last[3] != 1
    after = p.primitives.read()["opacity"]
    assert after[3] == before[3]
