# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Scale and elongation regularization gradient tests (shaders/losses/regularization.slang).

The opacity regularizer moved into the Adam step (#70), in float and only on the splats rendered that
step: tests/test_opacity_regularizer.py covers it. The standalone pass no longer touches the opacity
gradient, whatever --opacity-reg is.
"""
from __future__ import annotations

import numpy as np

from _pipeline_testkit import TestPipeline
from engine.backend.compute.fixed_point import fixed_point_format
from engine.config.config import LossConfig, RegularizationConfig


def _scene():
    # Opacities span low..high so sigmoid(o)*(1-sigmoid(o)) varies per splat.
    means = np.array([[0.0, 0.0, 3.0], [0.2, 0.1, 2.5], [-0.15, -0.1, 2.0]],
                     dtype=np.float32)
    log_scales = np.log(np.array([[0.3, 0.3, 0.3], [0.2, 0.2, 0.2],
                                  [0.25, 0.25, 0.25]], dtype=np.float32))
    rot_quats = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.float32)
    opacities = np.array([0.05, 0.5, 0.9], dtype=np.float32)   # probabilities
    color_logits = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]], dtype=np.float32)
    return dict(means=means, log_scales=log_scales, rot_quats=rot_quats,
                opacities=opacities, color_logits=color_logits)


def test_standalone_pass_leaves_the_opacity_gradient_to_adam(gpu_device):
    """--opacity-reg > 0 adds nothing in the fixed-point pass: Adam applies it (#70)."""
    device = gpu_device
    p = TestPipeline(
        device=device, width=16, height=16, max_splats=16,
        regularization_config=RegularizationConfig(opacity_weight=0.03, scale_weight=0.0),
        loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
    )
    scene = _scene()
    p.set_primitive_from_numpy(**scene)
    p.optimizer.zero_grad()
    p.regularize()
    device.wait_for_idle()
    n = scene["opacities"].shape[0]
    assert np.all(p.read_gradients()["opacity"][:n] == 0.0)


def test_opacity_reg_off_is_zero(gpu_device):
    # With opacity_reg=0, _run_regularization early-outs -> no grad added.
    device = gpu_device
    p = TestPipeline(
        device=device, width=16, height=16, max_splats=16,
        regularization_config=RegularizationConfig(),
        loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
    )
    scene = _scene()
    p.set_primitive_from_numpy(**scene)
    p.optimizer.zero_grad()
    p.regularize()
    device.wait_for_idle()
    n = scene["opacities"].shape[0]
    assert np.all(p.read_gradients()["opacity"][:n] == 0.0)


def test_anisotropy_reg_pulls_needles_round(gpu_device):
    """Only splats stretched past max_anisotropy get a gradient: +w/n on the longest log-scale
    (shrink it), -w/n on the shortest (grow it); round splats are untouched."""
    device = gpu_device
    W = 0.5
    p = TestPipeline(
        device=device, width=16, height=16, max_splats=16,
        regularization_config=RegularizationConfig(anisotropy_weight=W, max_anisotropy=10.0),
        loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
    )
    scene = _scene()
    scene["log_scales"] = np.log(np.array([[0.3, 0.3, 0.3],
                                           [0.5, 0.01, 0.2],
                                           [0.02, 0.05, 0.3]],
                                          dtype=np.float32))
    p.set_primitive_from_numpy(**scene)
    p.optimizer.zero_grad()
    p.regularize()
    device.wait_for_idle()
    g = p.read_gradients()
    n = 3
    d = W / n
    got = np.stack([g["log_scale_x"][:n], g["log_scale_y"][:n], g["log_scale_z"][:n]], axis=1)
    expected = np.array([[0, 0, 0], [d, -d, 0], [-d, 0, d]], dtype=np.float64)
    quantum = 1.0 / fixed_point_format(p.slang_session).scale
    np.testing.assert_allclose(got, expected, atol=max(1e-4, 1.1 * quantum))


def test_flatness_reg_shrinks_only_the_smallest_axis(gpu_device):
    """w * mean(smallest scale) (#52): d/d log_scale is w * s_min / n on the shortest axis and nothing on the
    others, so splats flatten into discs; it adds to the elongation hinge on the same axis."""
    W = 3.0
    p = TestPipeline(
        device=gpu_device, width=16, height=16, max_splats=16,
        regularization_config=RegularizationConfig(flatness_weight=W, anisotropy_weight=0.5, max_anisotropy=10.0),
        loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
    )
    scene = _scene()
    scales = np.array([[0.3, 0.2, 0.4], [0.5, 0.01, 0.2], [0.05, 0.3, 0.1]], dtype=np.float32)
    scene["log_scales"] = np.log(scales)
    p.set_primitive_from_numpy(**scene)
    p.optimizer.zero_grad()
    p.regularize()
    gpu_device.wait_for_idle()
    g = p.read_gradients()
    n = 3
    got = np.stack([g["log_scale_x"][:n], g["log_scale_y"][:n], g["log_scale_z"][:n]], axis=1)
    expected = np.zeros((n, 3))
    for i, lo in enumerate(scales.argmin(axis=1)):
        expected[i, lo] = W * scales[i, lo] / n
    expected[1] += [0.5 / n, -0.5 / n, 0.0]   # the needle (50:1) also gets the elongation hinge
    quantum = 1.0 / fixed_point_format(p.slang_session).scale
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=max(1e-4, 2.1 * quantum))
