# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The SH rest gradient is not stored (#88): the colour is linear in the rest coefficients, so their
gradient is the SH basis of the view direction times the colour gradient, and adamStepRest forms it
itself. These tests check the basis against the colour, and the step's gradient against the basis
times the colour gradient the backward left."""

from __future__ import annotations

import numpy as np
import pytest

from engine.common.sh import sh_rest_basis, sh_rest_coeffs

SH_C0 = 0.28209479177387814


def _colour(sh0: np.ndarray, rest: np.ndarray, d: np.ndarray, degree: int) -> np.ndarray:
    """evalSHColor written out, as in shaders/primitives/gaussian/sh.slang."""
    x, y, z = d
    c = SH_C0 * sh0
    if degree >= 1:
        c = c - 0.4886025119029199 * y * rest[0] + 0.4886025119029199 * z * rest[1] - 0.4886025119029199 * x * rest[2]
    if degree >= 2:
        xx, yy, zz = x * x, y * y, z * z
        c = c + (1.0925484305920792 * x * y * rest[3] - 1.0925484305920792 * y * z * rest[4]
                 + 0.31539156525252005 * (2 * zz - xx - yy) * rest[5] - 1.0925484305920792 * x * z * rest[6]
                 + 0.5462742152960396 * (xx - yy) * rest[7])
    if degree >= 3:
        c = c + (-0.5900435899266435 * y * (3 * xx - yy) * rest[8] + 2.890611442640554 * x * y * z * rest[9]
                 - 0.4570457994644658 * y * (4 * zz - xx - yy) * rest[10]
                 + 0.3731763325901154 * z * (2 * zz - 3 * xx - 3 * yy) * rest[11]
                 - 0.4570457994644658 * x * (4 * zz - xx - yy) * rest[12]
                 + 1.445305721320277 * z * (xx - yy) * rest[13] - 0.5900435899266435 * x * (xx - 3 * yy) * rest[14])
    return 0.5 + c


@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_the_colour_is_the_basis_times_the_rest(degree: int) -> None:
    rng = np.random.default_rng(degree)
    for _ in range(20):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        sh0, rest = rng.normal(size=3), rng.normal(size=(15, 3))
        basis = sh_rest_basis(d[None], degree)[0]
        assert not basis[sh_rest_coeffs(degree):].any()
        np.testing.assert_allclose(0.5 + SH_C0 * sh0 + basis @ rest, _colour(sh0, rest, d, degree), atol=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("degree", [1, 3])
def test_the_rest_step_uses_the_basis_times_the_masked_colour_gradient(gpu_device, degree: int) -> None:
    """One backward, then Adam with every learning rate 0 from zero moments: the first moment of each rest
    coefficient is (1 - beta1) * basis(dir) * g_colour / SH_C0 / pixels. It reads the colour gradient before
    adamStep resets it, so with the rest step after adamStep it would be 0."""
    from _pipeline_testkit import TestPipeline
    from engine.backend.compute.fixed_point import fixed_point_format
    from engine.config.config import AdamLRs, AppearanceConfig, LossConfig
    from engine.data.dataset import simple_camera

    W = H = 24
    n = 6
    p = TestPipeline(device=gpu_device, width=W, height=H, max_splats=16,
                     loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
                     appearance_config=AppearanceConfig(sh_degree=degree))
    if p.buffers.sh.moment_planes != 2 * p.buffers.sh.rest_floats:
        pytest.skip("reads fp32 rest moments")
    rng = np.random.default_rng(3)
    means = (rng.uniform(-0.6, 0.6, (n, 3)) + [0.0, 0.0, 3.0]).astype(np.float32)
    p.set_primitive_from_numpy(
        means=means, log_scales=np.log(np.full((n, 3), 0.3, np.float32)),
        rot_quats=np.tile(np.float32([1, 0, 0, 0]), (n, 1)), opacities=np.full(n, 0.7, np.float32),
        color_logits=rng.uniform(-1.0, 1.0, (n, 3)).astype(np.float32))
    rest = (rng.standard_normal((n, p.buffers.sh.rest_floats)) * 0.3).astype(np.float32)
    p.primitives.write_features_rest(rest)
    p.targets.set_image(rng.uniform(0.0, 1.0, (H, W, 3)).astype(np.float32))
    cam = simple_camera(W, H, eye=(-0.8, -0.6, 0.0), target=(0.0, 0.0, 3.0), fovy_degrees=60.0)
    p.set_active_sh_degree(degree)
    p.forward_and_loss(cam)
    p.optimizer.zero_grad()
    p.run_backward()
    p.device.wait_for_idle()

    fmt = fixed_point_format(p.slang_session)
    colour = np.stack([np.frombuffer(p.buffers.gradients.params[c].storage.to_numpy().tobytes(),
                                     dtype=fmt.dtype)[:n].astype(np.float64) / fmt.scale
                       for c in ("color_r", "color_g", "color_b")], 1)
    assert np.abs(colour).max() > 0
    view = cam.view_matrix.astype(np.float64)
    centre = -view[:3, :3].T @ view[:3, 3]
    towards = means.astype(np.float64) - centre
    basis = sh_rest_basis(towards / np.linalg.norm(towards, axis=1, keepdims=True), degree)
    expected = (basis[:, :, None] * (colour / SH_C0)[:, None, :]).reshape(n, -1)[:, :p.buffers.sh.rest_floats]
    expected *= (1.0 - 0.9) / (W * H)

    p.optimizer.clear_state()
    with p.commands.recording("adam"):
        p.optimizer.record(AdamLRs(mean=0.0, scale=0.0, rot=0.0, opacity=0.0, color=0.0, sh_rest=0.0), degree)
    p.device.wait_for_idle()
    raw = np.frombuffer(p.buffers.sh.adam_rest.storage.to_numpy().tobytes(), dtype=np.float32)
    m = np.stack([raw[2 * s * p.max_splats:2 * s * p.max_splats + n] for s in range(p.buffers.sh.rest_floats)], 1)
    active = sh_rest_coeffs(degree) * 3
    scale = np.abs(expected[:, :active]).max()
    np.testing.assert_allclose(m[:, :active], expected[:, :active], rtol=1e-4, atol=1e-6 * scale)
    assert not m[:, active:].any()
