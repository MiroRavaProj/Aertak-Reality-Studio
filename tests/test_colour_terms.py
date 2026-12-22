# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The two colour terms of the Adam step: the angular smoothness decay of SH bands 1 to 3 (adamStepRest)
and the squared-hinge range of the base colour (adamStep), plus their settings and the debug statistics.

The CPU tests pin the Python mirrors, the settings and the statistics helpers. The GPU tests dispatch the
Adam kernels on a known state: a coefficient with zero gradient decays by exactly 1 - lr * w * l(l+1)/2
per step, the hinge's gradient matches a finite difference, a colour inside [0, 1] gets no gradient, and
both terms at weight 0 leave the step bit-identical.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from engine.backend.compute.device import SHADERS_DIR
from engine.backend.optimize.colour_stats import (
    band_columns,
    magnitude_percentiles,
    out_of_range_share,
    parse_step_list,
)
from engine.common.sh import SH_REST_FLOATS_MAX, sh_band_of_rest_float, sh_band_roughness, sh_degree_from_rest_floats
from engine.config.config import COLOUR_RANGE_LOW_FACTOR, RegularizationConfig
from engine.frontend.settings import SETTINGS_MAP, TrainingSetup

SH_C0 = 0.28209479177387814
BETA1 = 0.9


def _hinge(sh0: np.ndarray, w_hi: float, w_lo: float) -> np.ndarray:
    """R per channel: w_hi * max(c - 1, 0)^2 + w_lo * min(c, 0)^2, c = 0.5 + SH_C0 * sh0."""
    c = 0.5 + SH_C0 * sh0
    return w_hi * np.maximum(c - 1.0, 0.0) ** 2 + w_lo * np.minimum(c, 0.0) ** 2


def _hinge_gradient(sh0: np.ndarray, w_hi: float, w_lo: float) -> np.ndarray:
    c = 0.5 + SH_C0 * sh0
    return 2.0 * SH_C0 * (w_hi * np.maximum(c - 1.0, 0.0) + w_lo * np.minimum(c, 0.0))


# --- CPU -------------------------------------------------------------------------------------------

def test_band_roughness_is_l_l_plus_1_over_2() -> None:
    bands = [sh_band_of_rest_float(s) for s in range(SH_REST_FLOATS_MAX)]
    assert bands == [1] * 9 + [2] * 15 + [3] * 21
    for s in range(SH_REST_FLOATS_MAX):
        band = bands[s]
        assert sh_band_roughness(s) == band * (band + 1) / 2


def test_band_roughness_matches_shader() -> None:
    text = (SHADERS_DIR / "primitives/gaussian/sh_layout.slang").read_text(encoding="utf-8")
    body = re.search(r"float shBandRoughness\(uint s\)\s*\{(.*?)\}", text, re.S)
    assert body, "shBandRoughness is gone from sh_layout.slang"
    found = re.search(r"k < (\d+)u \? ([\d.]+) : \(k < (\d+)u \? ([\d.]+) : ([\d.]+)\)", body.group(1))
    assert found, body.group(1)
    first, w1, second, w2, w3 = found.groups()
    shader = [float(w1) if s // 3 < int(first) else float(w2) if s // 3 < int(second) else float(w3)
              for s in range(SH_REST_FLOATS_MAX)]
    assert shader == [sh_band_roughness(s) for s in range(SH_REST_FLOATS_MAX)]


def test_hinge_gradient_matches_finite_difference_on_cpu() -> None:
    """The formula the shader implements, against a central difference of R."""
    sh0 = np.array([-3.0, -1.9, -1.0, 0.0, 1.0, 1.7, 2.5, 4.0])
    w_hi, w_lo = 0.3, 1.2
    h = 1e-6
    numeric = (_hinge(sh0 + h, w_hi, w_lo) - _hinge(sh0 - h, w_hi, w_lo)) / (2 * h)
    np.testing.assert_allclose(_hinge_gradient(sh0, w_hi, w_lo), numeric, atol=1e-7)
    inside = np.abs(sh0) <= 0.5 / SH_C0
    assert np.all(_hinge_gradient(sh0[inside], w_hi, w_lo) == 0.0)


def test_colour_terms_are_off_by_default() -> None:
    config = RegularizationConfig()
    assert config.sh_smoothness == 0.0
    assert config.colour_range is False
    assert config.colour_range_weights == (0.0, 0.0)
    on = RegularizationConfig(colour_range=True, colour_range_weight=0.5)
    assert on.colour_range_weights == (0.5, COLOUR_RANGE_LOW_FACTOR * 0.5)
    assert RegularizationConfig(colour_range=True, colour_range_weight=0.0).colour_range_weights == (0.0, 0.0)


def test_colour_settings_are_listed_and_old_setups_read() -> None:
    smooth, colour = SETTINGS_MAP["sh_smoothness"], SETTINGS_MAP["colour_range"]
    assert (smooth.group, smooth.default, smooth.flag) == ("appearance", 0.0, "--sh-smoothness")
    assert (colour.group, colour.default, colour.flag) == ("appearance", True, "--colour-range")
    assert smooth.about and colour.about
    # A saved setup from before these settings: the new ones take their defaults (the colour range on).
    setup = TrainingSetup({"sh_degree": 3})
    assert setup.get("sh_smoothness") == 0.0 and setup.get("colour_range") is True
    assert TrainingSetup({"colour_range": False}).get("colour_range") is False
    # A saved value is kept, and clamped like any other.
    assert TrainingSetup({"sh_smoothness": 2.0}).get("sh_smoothness") == 2.0
    assert TrainingSetup({"sh_smoothness": -1.0}).get("sh_smoothness") == 0.0


def test_statistics_helpers() -> None:
    p = magnitude_percentiles(np.array([[0.0, -1.0, 2.0], [3.0, 0.0, -4.0]]))
    assert p["count"] == 4
    assert p["p50"] == pytest.approx(np.percentile([1, 2, 3, 4], 50))
    assert magnitude_percentiles(np.zeros(5)) == {"count": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0}

    limit = 0.5 / SH_C0
    sh0 = np.array([[0, 0, 0], [-limit - 0.1, 0, 0], [0, limit + 0.1, 0], [0, 0, limit - 0.01]])
    share = out_of_range_share(sh0)
    assert share == {"below_0": 0.25, "above_1": 0.25, "outside": 0.5}

    assert band_columns(9) == {1: list(range(9))}
    assert band_columns(24) == {1: list(range(9)), 2: list(range(9, 24))}

    assert parse_step_list("") == frozenset()
    assert parse_step_list("500, 1500,3000") == frozenset({500, 1500, 3000})
    with pytest.raises(ValueError):
        parse_step_list("0")


# --- GPU -------------------------------------------------------------------------------------------

def _pipeline(gpu_device, sh_degree: int = 0, n: int = 4):
    from _pipeline_testkit import TestPipeline
    from engine.config.config import AppearanceConfig, LossConfig

    p = TestPipeline(device=gpu_device, width=8, height=8, max_splats=16,
                     loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
                     appearance_config=AppearanceConfig(sh_degree=sh_degree))
    rng = np.random.default_rng(7)
    p.set_primitive_from_numpy(
        means=rng.uniform(-0.5, 0.5, (n, 3)).astype(np.float32) + np.float32([0, 0, 3]),
        log_scales=np.log(np.full((n, 3), 0.2, np.float32)),
        rot_quats=np.tile(np.float32([1, 0, 0, 0]), (n, 1)),
        opacities=np.full(n, 0.6, np.float32),
        color_logits=np.zeros((n, 3), np.float32))
    p.optimizer.clear_state()
    p.optimizer.zero_grad()
    visible = p.buffers.raster.cluster_visible.storage
    visible.copy_from_numpy(np.ones(visible.size // 4, np.uint32))
    return p


def _set_sh0(p, sh0: np.ndarray) -> None:
    records = p.primitives.read()
    records["sh0"][: sh0.shape[0]] = sh0
    p.primitives.write(records)


def _read_sh0(p, n: int) -> np.ndarray:
    return p.primitives.read()["sh0"][:n].astype(np.float64)


def _read_color_m(p, n: int) -> np.ndarray:
    """First moment of sh0 (AdamState floats 22:25, fp32 moments)."""
    adam = np.frombuffer(p.buffers.adam.state.storage.to_numpy().tobytes(), dtype=np.float32)
    return adam.reshape(-1, 28)[:n, 22:25].astype(np.float64)


def _dispatch_adam(p, cfg_extra: dict, lr_color: float = 1e-2) -> None:
    from engine.backend.optimize.adam import AdamOptimizer

    cfg = {"lr_mean": 0.0, "lr_scale": 0.0, "lr_rot": 0.0, "lr_opacity": 0.0, "lr_color": lr_color,
           "bias_correction1": 1.0 - BETA1, "bias_correction2": 1.0 - 0.999, "step": 1, **cfg_extra}
    p.commands.dispatch(p.kernels.kernel(*AdamOptimizer.KERNELS["adam"]), "adam",
        thread_count=[p.max_splats, 1, 1],
        gaussians=p.buffers.primitive.values.storage,
        adam_state=p.buffers.adam.state.storage,
        num_gaussians_counter=p.buffers.primitive.active_count.storage,
        **p.buffers.gradients.param_kwargs(),
        cluster_visible=p.buffers.raster.cluster_visible.storage,
        **p.optimizer.view_size_kwargs(),
        last_rendered=p.buffers.densification.last_rendered.storage,
        **p.optimizer.mean_noise_kwargs(),
        cfg=cfg, pixels_per_step=float(p.width * p.height))
    p.runtime.wait_for_idle()


def _dispatch_adam_rest(p, *, lr: float, sh_decay: float, active: int) -> None:
    from engine.backend.optimize.adam import AdamOptimizer

    sh = p.buffers.sh
    p.commands.dispatch(p.kernels.kernel(*AdamOptimizer.KERNELS["adam_rest"]), "adam_rest",
        thread_count=[p.max_splats, 1, 1],
        features_rest=sh.features_rest.storage,
        adam_rest=sh.adam_rest.storage,
        gaussians=p.buffers.primitive.values.storage,
        camera=p.rasterizer.camera_buffer,
        grad_color_r=p.buffers.gradients.params["color_r"].storage,
        grad_color_g=p.buffers.gradients.params["color_g"].storage,
        grad_color_b=p.buffers.gradients.params["color_b"].storage,
        active_sh_degree=sh_degree_from_rest_floats(active),
        num_gaussians_counter=p.buffers.primitive.active_count.storage,
        cluster_visible=p.buffers.raster.cluster_visible.storage,
        lr_rest=lr, bias_correction1=1.0 - BETA1, bias_correction2=1.0 - 0.999,
        pixels_per_step=float(p.width * p.height),
        rest_floats=sh.rest_floats, active_rest_floats=active,
        max_splats=p.max_splats, step=1, sh_decay=sh_decay)
    p.runtime.wait_for_idle()


def _gpu_ready(p) -> None:
    if p.buffers.adam.state.storage.size < 28 * 4 * p.max_splats:
        pytest.skip("these tests read fp32 Adam moments (28 floats per splat)")


def test_colour_range_gradient_matches_finite_difference(gpu_device) -> None:
    """With no photo gradient, Adam's first moment is (1 - beta1) times the hinge's gradient alone."""
    limit = 0.5 / SH_C0
    sh0 = np.array([[-limit - 0.4, 0.0, limit + 0.3],      # below 0 and above 1
                    [-limit - 0.05, limit + 1.0, 0.2],
                    [0.1, -0.2, 0.3],                      # inside: no gradient
                    [limit - 1e-3, -limit + 1e-3, 0.0]], np.float32)
    w_hi, w_lo = 0.25, 1.0
    p = _pipeline(gpu_device)
    _gpu_ready(p)
    _set_sh0(p, sh0)
    before = _read_sh0(p, 4)
    _dispatch_adam(p, {"colour_range_hi": w_hi, "colour_range_lo": w_lo})

    sh0_64 = sh0.astype(np.float64)
    h = 1e-4
    numeric = (_hinge(sh0_64 + h, w_hi, w_lo) - _hinge(sh0_64 - h, w_hi, w_lo)) / (2 * h)
    got = _read_color_m(p, 4) / (1.0 - BETA1)
    np.testing.assert_allclose(got, numeric, rtol=1e-4, atol=1e-6)
    # Inside [0, 1]: exactly no gradient and no step.
    assert np.all(got[2:] == 0.0)
    after = _read_sh0(p, 4)
    assert np.array_equal(after[2:], before[2:])
    # Outside: pulled toward the range.
    assert after[0, 0] > before[0, 0] and after[0, 2] < before[0, 2]


def test_colour_range_off_leaves_the_step_bit_identical(gpu_device) -> None:
    """Weights 0, or the fields left out as older callers do, give today's step bit for bit."""
    limit = 0.5 / SH_C0
    sh0 = np.array([[-limit - 0.4, 0.0, limit + 0.3], [0.1, -0.2, 0.3],
                    [2 * limit, -2 * limit, 0.0], [0.0, 0.0, 0.0]], np.float32)
    from engine.backend.compute.fixed_point import fixed_point_format

    results = []
    for extra in ({}, {"colour_range_hi": 0.0, "colour_range_lo": 0.0}):
        p = _pipeline(gpu_device)
        _gpu_ready(p)
        _set_sh0(p, sh0)
        fmt = fixed_point_format(p.slang_session)
        rng = np.random.default_rng(3)
        for name, buffer in p.buffers.gradients.params.items():
            fixed = np.zeros(p.max_splats, dtype=fmt.dtype)
            fixed[:4] = np.round(rng.uniform(-0.5, 0.5, 4) * fmt.scale).astype(fmt.dtype)
            buffer.storage.copy_from_numpy(fixed)
        _dispatch_adam(p, extra)
        results.append((p.buffers.primitive.values.storage.to_numpy().tobytes(),
                        p.buffers.adam.state.storage.to_numpy().tobytes()))
    assert results[0] == results[1]


@pytest.mark.parametrize("sh_degree", [1, 2, 3])
def test_sh_decay_scales_each_band_by_its_roughness(gpu_device, sh_degree: int) -> None:
    """A rest coefficient with zero gradient (and zero moments) becomes p * (1 - lr * w * l(l+1)/2)."""
    from engine.common.sh import sh_rest_coeffs

    p = _pipeline(gpu_device, sh_degree=sh_degree, n=2)
    rest_floats = p.buffers.sh.rest_floats
    rng = np.random.default_rng(11)
    rest = rng.uniform(-1.0, 1.0, (2, rest_floats)).astype(np.float16).astype(np.float32)
    p.primitives.write_features_rest(rest)
    p.optimizer.zero_grad()  # Zero colour gradient: a zero rest gradient (#88).
    lr, w = 1e-2, 2.0
    active = sh_rest_coeffs(sh_degree) * 3
    _dispatch_adam_rest(p, lr=lr, sh_decay=w, active=active)

    roughness = np.array([sh_band_roughness(s) for s in range(rest_floats)])
    expected = rest * (1.0 - lr * w * roughness)
    got = p.primitives.read_features_rest(2)
    # Stored as fp16: one half-precision step of tolerance.
    np.testing.assert_allclose(got[:, :active], expected[:, :active], rtol=1e-3, atol=1e-4)
    # Without the decay the coefficients would not move at all.
    assert not np.allclose(got[:, :active], rest[:, :active], rtol=1e-3, atol=1e-4)


def test_sh_decay_zero_is_bit_identical_and_culled_splats_keep_colour(gpu_device) -> None:
    p = _pipeline(gpu_device, sh_degree=3, n=2)
    rest_floats = p.buffers.sh.rest_floats
    rest = np.random.default_rng(5).uniform(-1, 1, (2, rest_floats)).astype(np.float16).astype(np.float32)
    p.primitives.write_features_rest(rest)
    p.optimizer.zero_grad()
    before = p.buffers.sh.features_rest.storage.to_numpy().tobytes()

    _dispatch_adam_rest(p, lr=1e-2, sh_decay=0.0, active=rest_floats)
    assert p.buffers.sh.features_rest.storage.to_numpy().tobytes() == before

    # A splat whose cluster is out of view is not stepped, so it does not lose its colour.
    visible = p.buffers.raster.cluster_visible.storage
    visible.copy_from_numpy(np.zeros(visible.size // 4, np.uint32))
    _dispatch_adam_rest(p, lr=1e-2, sh_decay=4.0, active=rest_floats)
    assert p.buffers.sh.features_rest.storage.to_numpy().tobytes() == before


def test_optimizer_passes_the_colour_terms(gpu_device) -> None:
    """RegularizationConfig reaches both kernels through AdamOptimizer.record."""
    from _pipeline_testkit import TestPipeline
    from engine.config.config import AdamLRs, AppearanceConfig, LossConfig

    limit = 0.5 / SH_C0
    p = TestPipeline(device=gpu_device, width=8, height=8, max_splats=16,
                     loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
                     appearance_config=AppearanceConfig(sh_degree=1),
                     regularization_config=RegularizationConfig(
                         sh_smoothness=2.0, colour_range=True, colour_range_weight=0.5))
    p.set_primitive_from_numpy(
        means=np.float32([[0, 0, 3]]), log_scales=np.log(np.full((1, 3), 0.2, np.float32)),
        rot_quats=np.float32([[1, 0, 0, 0]]), opacities=np.float32([0.6]),
        color_logits=np.float32([[-limit - 0.5, 0.0, 0.0]]))
    p.optimizer.clear_state()
    p.optimizer.zero_grad()
    visible = p.buffers.raster.cluster_visible.storage
    visible.copy_from_numpy(np.ones(visible.size // 4, np.uint32))
    rest = np.full((1, p.buffers.sh.rest_floats), 0.5, np.float32)
    p.primitives.write_features_rest(rest)
    before = _read_sh0(p, 1)

    lrs = AdamLRs(mean=0.0, scale=0.0, rot=0.0, opacity=0.0, color=1e-2, sh_rest=1e-2)
    with p.commands.recording("adam"):
        p.optimizer.record(lrs, 1)
    p.runtime.wait_for_idle()

    assert _read_sh0(p, 1)[0, 0] > before[0, 0]
    np.testing.assert_allclose(p.primitives.read_features_rest(1)[0, :9], 0.5 * (1 - 1e-2 * 2.0),
                               rtol=1e-3)


def _train(gpu_device, steps: int, *, stats_at=frozenset(), regularization=None):
    from _gpu_testkit import exact_sums
    from _pipeline_testkit import TestPipeline
    from engine.config.config import AdamLRs, AppearanceConfig, LossConfig
    from engine.data.dataset import simple_camera

    size = 24
    p = TestPipeline(device=gpu_device, width=size, height=size, max_splats=4,
                     loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
                     appearance_config=AppearanceConfig(sh_degree=2),
                     regularization_config=regularization, slang_session=exact_sums(gpu_device))
    camera = simple_camera(size, size, eye=(-1.0, -1.0, 0.0), target=(0.0, 0.0, 3.0), fovy_degrees=60.0)
    p.set_primitive_from_numpy(
        means=np.float32([[0.0, 0.0, 3.0], [0.2, 0.1, 3.5]]),
        log_scales=np.log(np.full((2, 3), 0.5, np.float32)),
        rot_quats=np.float32([[1, 0, 0, 0], [1, 0, 0, 0]]), opacities=np.float32([0.9, 0.7]),
        color_logits=np.float32([[-2.5, 0.0, 0.5], [0.3, 2.2, -0.4]]))
    p.set_active_sh_degree(2)
    target = np.zeros((size, size, 3), np.float32)
    target[..., 0], target[..., 1], target[..., 2] = 0.1, 0.5, 0.2
    p.targets.set_image(target)
    p.colour_grad_stats_at = frozenset(stats_at)
    seen = []
    for _ in range(steps):
        p.train_step(camera, lrs=AdamLRs())
        if p.colour_grad_stats is not None:
            seen.append(p.colour_grad_stats)
            p.colour_grad_stats = None
    p.runtime.wait_for_idle()
    state = (np.frombuffer(p.buffers.primitive.values.storage.to_numpy().tobytes(), np.float32)
             .reshape(-1, 14)[:2].copy(), p.primitives.read_features_rest(2))
    return state, seen


def test_colour_grad_stats_do_not_change_training(gpu_device) -> None:
    """--colour-grad-stats splits the step around Adam: the model must come out the same (up to the
    order of float atomics between two runs)."""
    plain, none = _train(gpu_device, 6)
    probed, seen = _train(gpu_device, 6, stats_at={2, 5})
    assert none == []
    for a, b in zip(probed, plain):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    assert [step for step, _ in seen] == [2, 5]
    stats = seen[0][1]
    assert stats["splats"] == 2
    assert stats["colour_grad"]["count"] > 0 and stats["colour_grad"]["p99"] > 0
    assert set(stats["rest_grad"]) == {1, 2}
    # The first splat's red channel starts below 0.
    assert stats["colour_range"]["below_0"] > 0


def test_training_with_colour_terms_changes_the_model(gpu_device) -> None:
    """Both terms on: the model differs from an off run (so the plumbing reaches the step) and the
    out-of-range base colour moves back toward [0, 1] faster than without the range."""
    off, _ = _train(gpu_device, 20)
    on, _ = _train(gpu_device, 20, regularization=RegularizationConfig(
        sh_smoothness=4.0, colour_range=True, colour_range_weight=1.0))
    assert not np.array_equal(off[1], on[1])
    # The first splat's red base colour starts at 0.5 + SH_C0 * -2.5 < 0.
    assert on[0][0, 11] > off[0][0, 11] + 1e-3
