# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Exploration noise on the means of faint splats, fused into the Adam step (#72).

CPU: the gate (open for transparent splats, ~0 above a few percent and above 0.99), the noise (zero mean, identity
covariance over 10^5 draws, independent across steps, a pure function of seed, step and index), the step (along
the splat's own axes, proportional to its size, so the same at any model size), the schedule, the flags and their
checks, and the AdamConfig layout. GPU: adamStep adds exactly the mirror's step to the faint splats rendered this
step and leaves every other splat, and every run with the noise off, bit-identical; the peak gate; a train step.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from engine.backend.optimize import mean_noise as mn
from engine.config.config import (
    AdamLRs,
    DeadSplatConfig,
    LossConfig,
    MeanNoiseConfig,
    ViewSizeConfig,
    tracking_buffers,
)

SHADERS = __import__("pathlib").Path(__file__).resolve().parents[1] / "shaders"


# ---------------------------------------------------------------------------------------------- CPU


def test_gate_is_open_for_transparent_splats_and_shut_for_opaque_ones() -> None:
    t = MeanNoiseConfig.opacity
    assert mn.gate(t, t) == pytest.approx(0.5)
    assert mn.gate(0.0, t) > 0.6
    assert mn.gate(0.05, t) < 0.02
    assert np.all(mn.gate(np.linspace(0.99, 1.0, 11), t) < 1e-40)
    assert np.all(mn.gate(np.linspace(0.1, 1.0, 50), t) < mn.MIN_GATE)
    assert np.all(np.diff(mn.gate(np.linspace(0.0, 1.0, 101), t)) <= 0.0)


def test_noise_is_zero_mean_with_identity_covariance_over_1e5_draws() -> None:
    n = 100_000
    eps = mn.noise_normal(seed=0, step=1, index=np.arange(n))
    assert eps.shape == (n, 3) and np.all(np.isfinite(eps))
    # Seven standard errors: 7 / sqrt(1e5) = 0.022 on the mean; the covariance's error is about sqrt(2/n).
    np.testing.assert_allclose(eps.mean(axis=0), 0.0, atol=0.022)
    np.testing.assert_allclose(np.cov(eps, rowvar=False), np.eye(3), atol=0.03)
    # The same splat over many steps is a fresh draw each step.
    walk = np.stack([mn.noise_normal(seed=3, step=s, index=np.array([17]))[0] for s in range(1, 20_001)])
    np.testing.assert_allclose(walk.mean(axis=0), 0.0, atol=0.05)
    np.testing.assert_allclose(np.cov(walk, rowvar=False), np.eye(3), atol=0.06)
    lag = np.mean(walk[1:] * walk[:-1], axis=0)
    np.testing.assert_allclose(lag, 0.0, atol=0.05)
    # Tails: Box-Muller from 24-bit uniforms reaches about 5.8 sigma, never infinity.
    assert np.abs(eps).max() < 6.0


def test_noise_is_a_pure_function_of_seed_step_and_index() -> None:
    index = np.arange(1000)
    a = mn.noise_normal(seed=42, step=7, index=index)
    np.testing.assert_array_equal(a, mn.noise_normal(seed=42, step=7, index=index))
    # Order-independent: any subset, in any order, draws the same numbers.
    order = np.random.default_rng(0).permutation(1000)
    np.testing.assert_array_equal(a[order], mn.noise_normal(seed=42, step=7, index=index[order]))
    for other in (mn.noise_normal(seed=43, step=7, index=index), mn.noise_normal(seed=42, step=8, index=index)):
        assert np.corrcoef(a.ravel(), other.ravel())[0, 1] == pytest.approx(0.0, abs=0.06)
    # A negative or large seed folds to 32 bits as the shader's uint does.
    np.testing.assert_array_equal(mn.noise_key(-1, 1, index), mn.noise_key(0xFFFFFFFF, 1, index))


def test_step_follows_the_splat_axes_and_size() -> None:
    n = 200_000
    eps = mn.noise_normal(seed=5, step=2, index=np.arange(n))
    half = np.sqrt(0.5)
    quat = np.tile([half, 0.0, 0.0, half], (n, 1))          # 90 degrees about z: x -> y
    log_scales = np.tile(np.log([0.02, 0.001, 0.005]), (n, 1))
    moved = mn.noise_step(0.1, np.ones(n), log_scales, quat, eps)
    np.testing.assert_allclose(moved.std(axis=0), 0.1 * np.array([0.001, 0.02, 0.005]), rtol=0.02)
    # The same splat in a model 1000 times larger moves 1000 times further: the step is a share of its size.
    big = mn.noise_step(0.1, np.ones(n), log_scales + np.log(1000.0), quat, eps)
    np.testing.assert_allclose(big, 1000.0 * moved, rtol=1e-9)
    # The issue's tuning: 0.1 moves a 1 cm splat about 1 mm per step.
    one_cm = mn.noise_step(0.1, np.ones(n), np.full((n, 3), np.log(0.01)), np.tile([1.0, 0, 0, 0], (n, 1)), eps)
    assert np.sqrt(np.mean(np.sum(one_cm ** 2, axis=1) / 3.0)) == pytest.approx(0.001, rel=0.02)
    # A shut gate leaves the splat exactly where it was.
    assert not np.any(mn.noise_step(0.1, np.full(n, 1e-5), log_scales, quat, eps))


def test_config_is_off_by_default_and_cools_with_the_position_rate() -> None:
    off = MeanNoiseConfig()
    assert not off.enabled and not off.peak_gate and off.scale_at(1, 1.0) == 0.0
    on = MeanNoiseConfig(scale=0.2, until=1900)
    assert on.scale_at(1, 1.0) == pytest.approx(0.2)
    assert on.scale_at(1900, 0.5) == pytest.approx(0.1)
    assert on.scale_at(1901, 0.5) == 0.0                     # the end of the run is noise-free
    assert MeanNoiseConfig(scale=0.2, gate="peak").peak_gate
    with pytest.raises(ValueError):
        MeanNoiseConfig(gate="sideways")


def test_mean_ratio_is_dimensionless() -> None:
    from engine.frontend.schedule import LearningRateSchedule

    ratios, short = [], []
    for extent in (1.0, 100.0, 1e5):
        schedule = LearningRateSchedule(AdamLRs(), extent, 3000, 3000, (1.0, 1.0))
        ratios.append([schedule.mean_ratio(schedule.at(s)) for s in (0, 1500, 3000)])
        # The short recipe doubles the position rate and lowers it near the end: still 1 at its first step.
        rates = [schedule.short_objective(s + 1, schedule.at(s), LossConfig())[0] for s in (0, 1500, 2999)]
        short.append([schedule.mean_ratio(r, short=True) for r in rates])
    np.testing.assert_allclose(ratios, [[1.0, 0.1, 0.01]] * 3, rtol=1e-9)
    np.testing.assert_allclose(np.array(short)[:, 0], 1.0, rtol=1e-9)
    np.testing.assert_allclose(short, [short[0]] * 3, rtol=1e-9)
    assert short[0][0] > short[0][1] > short[0][2] > 0.0


def test_tracking_buffers_only_when_on() -> None:
    base = tracking_buffers(DeadSplatConfig(), 0.0, ViewSizeConfig())
    assert tracking_buffers(DeadSplatConfig(), 0.0, ViewSizeConfig(), MeanNoiseConfig()) == base
    assert base == {"view_size": False, "peak_weight": False, "last_rendered": False}
    opacity = tracking_buffers(None, 0.0, None, MeanNoiseConfig(scale=0.1))
    assert opacity == {"view_size": False, "peak_weight": False, "last_rendered": True}
    peak = tracking_buffers(None, 0.0, None, MeanNoiseConfig(scale=0.1, gate="peak"))
    assert peak == {"view_size": False, "peak_weight": True, "last_rendered": True}
    # The peak gate with the noise off allocates nothing.
    assert tracking_buffers(None, 0.0, None, MeanNoiseConfig(gate="peak")) == base


def test_adam_fields_are_zero_when_off() -> None:
    zeros = {"mean_noise": 0.0, "mean_noise_opacity": 0.0, "mean_noise_peak_scale": 0.0, "mean_noise_seed": 0}
    assert mn.mean_noise_adam_fields(None, 0.3) == zeros
    assert mn.mean_noise_adam_fields(MeanNoiseConfig(), 0.3) == zeros
    assert mn.mean_noise_adam_fields(MeanNoiseConfig(scale=0.1), 0.0) == zeros
    on = mn.mean_noise_adam_fields(MeanNoiseConfig(scale=0.1, seed=-1), 0.05, peak_scale=0.5)
    assert on == {"mean_noise": 0.05, "mean_noise_opacity": 0.005, "mean_noise_peak_scale": 0.0,
                  "mean_noise_seed": 0xFFFFFFFF}
    peak = mn.mean_noise_adam_fields(MeanNoiseConfig(scale=0.1, gate="peak"), 0.05, peak_scale=0.5)
    assert peak["mean_noise_peak_scale"] == 0.5


def test_adam_config_carries_the_noise_fields() -> None:
    """AdamConfig in adam.slang and the fields AdamOptimizer sends change together; the view-size fields stay last."""
    text = (SHADERS / "optimizers/adam.slang").read_text(encoding="utf-8")
    body = re.search(r"struct AdamConfig\s*\{(.*?)\};", text, re.S).group(1)
    fields = re.findall(r"^\s*(?:float|uint)\s+(\w+);", body, re.M)
    assert set(mn.mean_noise_adam_fields(MeanNoiseConfig(scale=1.0), 1.0)) <= set(fields)
    assert fields[-4:] == ["view_size_track", "view_size_limit", "view_size_penalty", "view_size_coupled"]
    assert "StructuredBuffer<uint> peak_weight" in text


def test_shader_mirrors_the_python_constants() -> None:
    code = (SHADERS / "optimizers/mean_noise.slang").read_text(encoding="utf-8")

    def constant(name: str) -> str:
        return re.search(rf"static const \w+ {name} = ([^;]+);", code).group(1)

    assert float(constant("MEAN_NOISE_SHARPNESS")) == mn.SHARPNESS
    assert float(constant("MEAN_NOISE_MIN_GATE")) == mn.MIN_GATE
    assert int(constant("MEAN_NOISE_SEED_SALT").rstrip("u"), 16) == mn.SEED_SALT
    assert int(constant("MEAN_NOISE_WORD_STRIDE").rstrip("u"), 16) == mn.WORD_STRIDE
    assert "0x7FEB352Du" in code and "0x846CA68Bu" in code
    # No 64-bit types or atomics, and nothing order-dependent.
    stripped = re.sub(r"//[^\n]*", "", code)
    assert not re.search(r"(int|uint)64|64_t|double|Interlocked", stripped)


def _parse(*flags: str):
    from engine.frontend.cli import build_parser
    return build_parser().parse_args(list(flags))


def test_flags_reach_the_run_config() -> None:
    from engine.config.resolve import RunConfig

    off = RunConfig.from_args(_parse(), 1.0).mean_noise
    assert not off.enabled and off.until == _parse().densify_to
    args = _parse("--mean-noise", "0.1", "--mean-noise-until", "1500", "--mean-noise-opacity", "0.01",
                  "--mean-noise-gate", "peak", "--seed", "9")
    config = RunConfig.from_args(args, 37.0).mean_noise
    assert config == MeanNoiseConfig(scale=0.1, until=1500, opacity=0.01, gate="peak", seed=9)
    # --mean-noise-until 0 follows --densify-to.
    assert RunConfig.from_args(_parse("--mean-noise", "0.1", "--densify-to", "1200"), 1.0).mean_noise.until == 1200


def test_old_namespaces_read_as_off() -> None:
    from engine.config.resolve import _mean_noise

    args = _parse()
    for name in ("mean_noise", "mean_noise_until", "mean_noise_opacity", "mean_noise_gate"):
        delattr(args, name)
    assert _mean_noise(args) == MeanNoiseConfig(until=args.densify_to)


@pytest.mark.parametrize("flags", [("--mean-noise", "-0.1"), ("--mean-noise-until", "-1"),
                                   ("--mean-noise-opacity", "0"), ("--mean-noise-opacity", "1")])
def test_bad_values_are_refused(flags) -> None:
    from engine.config.validation import ConfigError, validate_training_config

    with pytest.raises(ConfigError, match=flags[0]):
        validate_training_config(_parse("--scene", "x", *flags), n_cams=8, n_train=7, n_test=1)
    validate_training_config(_parse("--scene", "x"), n_cams=8, n_train=7, n_test=1)


# ---------------------------------------------------------------------------------------------- GPU


def _pipeline(gpu_device, config: MeanNoiseConfig | None = None, **kwargs):
    from _pipeline_testkit import TestPipeline
    from engine.config.config import LossConfig

    p = TestPipeline(device=gpu_device, width=8, height=8, max_splats=16,
                     loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
                     mean_noise=config if config is not None else MeanNoiseConfig(scale=0.1, seed=11), **kwargs)
    half = np.sqrt(0.5)
    p.set_primitive_from_numpy(
        means=np.float32([[0.1, 0.0, 3.0], [0.0, 0.1, 3.0], [-0.1, 0.0, 3.0], [0.0, -0.1, 3.0], [0.0, 0.0, 4.0]]),
        log_scales=np.log(np.float32([[0.2, 0.05, 0.01], [0.1, 0.1, 0.1], [0.3, 0.3, 0.3],
                                      [0.02, 0.2, 0.002], [0.1, 0.1, 0.1]])),
        rot_quats=np.float32([[half, 0.0, 0.0, half], [1, 0, 0, 0], [1, 0, 0, 0],
                              [0.5, 0.5, 0.5, 0.5], [1, 0, 0, 0]]),
        # Faint, faint (not rendered below), opaque, half-open, faint.
        opacities=np.float32([0.001, 0.002, 0.9, 0.005, 0.0005]),
        color_logits=np.zeros((5, 3), np.float32))
    p.optimizer.clear_state()
    p.optimizer.zero_grad()
    visible = p.buffers.raster.cluster_visible.storage
    visible.copy_from_numpy(np.ones(visible.size // 4, np.uint32))
    return p


_STILL = AdamLRs(mean=0.0, scale=0.0, rot=0.0, opacity=0.0, color=0.0, sh_rest=0.0)


def _adam(p, scale: float, rendered, *, step: int = 5, peak_scale: float = 0.0, lrs: AdamLRs = _STILL) -> None:
    last = np.zeros(p.max_splats, np.uint32)
    last[:len(rendered)] = rendered
    p.buffers.densification.last_rendered.storage.copy_from_numpy(last)
    p.optimizer.step_count = step - 1
    with p.commands.recording("adam"):
        p.optimizer.record(lrs, 0, 0.0, scale, peak_scale)
    p.runtime.wait_for_idle()


def _expected(before, scale: float, seed: int, step: int, opacity_seen=None, half_open: float = 0.005):
    n = before.shape[0]
    seen = 1.0 / (1.0 + np.exp(-before["opacity"].astype(np.float64))) if opacity_seen is None else opacity_seen
    eps = mn.noise_normal(seed, step, np.arange(n))
    return mn.noise_step(scale, mn.gate(seen, half_open), before["log_scale"], before["rot_quat"], eps)


def test_adam_adds_the_mirrors_noise_to_rendered_faint_splats(gpu_device) -> None:
    """Bit for bit where the gate is shut or the splat was not rendered; within float rounding elsewhere. Run on
    each backend, this is also the check that Vulkan and Direct3D 12 draw the same noise."""
    p = _pipeline(gpu_device)
    before = p.primitives.read()
    _adam(p, 0.1, rendered=[5, 4, 5, 5, 5])                 # splat 1 was rendered a step ago
    after = p.primitives.read()
    moved = after["mean"].astype(np.float64) - before["mean"].astype(np.float64)
    expected = _expected(before, 0.1, seed=11, step=5)
    expected[1] = 0.0
    size = np.exp(before["log_scale"].astype(np.float64)).max(axis=1, keepdims=True)
    np.testing.assert_allclose(moved, expected, rtol=1e-4, atol=1e-6 * float(size.max()) + 4e-7)
    assert np.all(np.abs(moved[[0, 3, 4]]) > 0.0)
    np.testing.assert_array_equal(after["mean"][[1, 2]], before["mean"][[1, 2]])
    # The noise touches the mean only: the moments still describe the photo loss.
    adam = np.frombuffer(p.buffers.adam.state.storage.to_numpy().tobytes(), np.float32)
    assert not np.any(adam.reshape(p.max_splats, -1)[:5, :6])


def test_noise_off_leaves_the_step_bit_identical(gpu_device) -> None:
    """Config off, scale 0 this step, or no rendered-step buffer: today's Adam step, bit for bit."""
    from engine.backend.compute.fixed_point import fixed_point_format

    results = []
    for config, scale in ((MeanNoiseConfig(), 0.0), (MeanNoiseConfig(), 0.1),
                          (MeanNoiseConfig(scale=0.1), 0.0), (MeanNoiseConfig(scale=0.1, gate="peak"), 0.0)):
        p = _pipeline(gpu_device, config)
        fmt = fixed_point_format(p.slang_session)
        rng = np.random.default_rng(72)
        for buffer in p.buffers.gradients.params.values():
            values = np.zeros(p.max_splats, fmt.dtype)
            values[:5] = (rng.normal(size=5) * 1e-2 * fmt.scale).astype(fmt.dtype)
            buffer.storage.copy_from_numpy(values)
        if p.buffers.densification.last_rendered.storage.size >= 4 * p.max_splats:
            p.buffers.densification.last_rendered.storage.copy_from_numpy(np.full(p.max_splats, 5, np.uint32))
        p.optimizer.step_count = 4
        with p.commands.recording("adam"):
            p.optimizer.record(AdamLRs(), 0, 0.0, scale)
        p.runtime.wait_for_idle()
        results.append((p.primitives.read().tobytes(), p.buffers.adam.state.storage.to_numpy().tobytes()))
    assert all(r == results[0] for r in results[1:])


def test_same_seed_repeats_and_another_seed_differs(gpu_device) -> None:
    runs = []
    for seed in (3, 3, 4):
        p = _pipeline(gpu_device, MeanNoiseConfig(scale=0.1, seed=seed))
        for step in (1, 2, 3):
            _adam(p, 0.1, rendered=[step] * 5, step=step)
        runs.append(p.primitives.read()["mean"].tobytes())
    assert runs[0] == runs[1] and runs[0] != runs[2]


def test_peak_gate_moves_an_opaque_splat_that_stays_hidden(gpu_device) -> None:
    """With the peak gate the opaque splat 2 explores when its peak alpha * T is tiny; with the opacity gate it
    stays put, and so does it when the peak is not kept (peak scale 0)."""
    peaks = np.ones(16, np.float32)
    peaks[2] = 4e-4                                         # stored; the true peak is this times the scale
    for gate, peak_scale, moves in (("peak", 0.5, True), ("opacity", 0.5, False), ("peak", 0.0, False)):
        p = _pipeline(gpu_device, MeanNoiseConfig(scale=0.1, gate=gate, seed=11))
        if gate == "peak":
            p.buffers.densification.peak_weight.storage.copy_from_numpy(peaks.view(np.uint32))
        else:
            assert p.buffers.densification.peak_weight.storage.size == 4     # not allocated without the gate
        before = p.primitives.read()
        _adam(p, 0.1, rendered=[5] * 5, peak_scale=peak_scale)
        after = p.primitives.read()
        assert bool(np.any(after["mean"][2] != before["mean"][2])) == moves, (gate, peak_scale)
        if moves:
            seen = 1.0 / (1.0 + np.exp(-before["opacity"].astype(np.float64)))
            seen = np.minimum(seen, peaks[:5].astype(np.float64) * peak_scale)
            expected = _expected(before, 0.1, seed=11, step=5, opacity_seen=seen)
            np.testing.assert_allclose(after["mean"][2] - before["mean"][2], expected[2], rtol=1e-4, atol=1e-6)


def test_train_step_moves_only_rendered_faint_splats(gpu_device) -> None:
    """A train step with the noise on stamps the splats it renders and moves only them, with lr_mean 0."""
    from engine.backend.render.pipeline import TrainingPipeline
    from engine.config.config import IterationContextualVariables
    from engine.data.dataset import simple_camera

    # The gate half open at 0.05, so that a splat faint enough to explore is still well above the 1/255 cut.
    p = _pipeline(gpu_device, MeanNoiseConfig(scale=0.1, opacity=0.05, seed=11))
    records = p.primitives.read()
    records["opacity"][[0, 4]] = np.log(0.02 / 0.98)
    records["mean"][4] = [0.0, 0.0, -5.0]                   # faint, behind the camera: never rendered
    p.primitives.write(records)
    camera = simple_camera(width=8, height=8, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0),
                           up=(0.0, 1.0, 0.0), fovy_degrees=60.0)
    before = p.primitives.read()
    TrainingPipeline.train_step(p, camera, lrs=_STILL, contextual=IterationContextualVariables(
        hardness_value=1.0, sh_degree=0, mean_noise=0.1))
    p.runtime.wait_for_idle()
    last = p.buffers.densification.last_rendered.storage.to_numpy().view(np.uint32)[:5]
    assert last[4] != 1 and last[0] == 1
    after = p.primitives.read()
    np.testing.assert_array_equal(after["mean"][[2, 4]], before["mean"][[2, 4]])
    assert np.any(after["mean"][0] != before["mean"][0])


def test_int32_fixed_point_build_agrees(gpu_device) -> None:
    """The noise is float math after the decode: the int32 build draws the same steps."""
    from _gpu_testkit import get_slang_session

    means = []
    for session in (None, get_slang_session(gpu_device, {"FIXED_POINT_INT32": "1"})):
        p = _pipeline(gpu_device, **({} if session is None else {"slang_session": session}))
        _adam(p, 0.1, rendered=[5] * 5)
        means.append(p.primitives.read()["mean"].tobytes())
    assert means[0] == means[1]
