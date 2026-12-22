# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The fused step (#94): one kernel per splat for the projection and SH backward, the regularizers and Adam.
From the same state it must step the parameters as the split chain does, up to the fixed-point quantum of
the 3D gradients the split chain stores; it must repeat bit for bit; and it must not allocate the ten 3D
gradient buffers."""

from __future__ import annotations

import numpy as np
import pytest

from engine.backend.memory.buffers import GRAD_GEOMETRY_COMPONENTS

pytestmark = pytest.mark.gpu


def _pipeline(gpu_device, fused: bool, sh_degree: int, **kwargs):
    from _gpu_testkit import exact_sums
    from _pipeline_testkit import TestPipeline
    from engine.config.config import AppearanceConfig, LossConfig

    kwargs.setdefault("slang_session", exact_sums(gpu_device))
    p = TestPipeline(device=gpu_device, width=40, height=32, max_splats=256,
                     loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
                     appearance_config=AppearanceConfig(sh_degree=sh_degree), fused_step=fused, **kwargs)
    rng = np.random.default_rng(5)
    n = 200
    p.set_primitive_from_numpy(
        means=(rng.uniform(-1.0, 1.0, (n, 3)) * [1.0, 0.8, 0.5] + [0.0, 0.0, 4.0]).astype(np.float32),
        log_scales=np.log(rng.uniform(0.05, 0.25, (n, 3))).astype(np.float32),
        rot_quats=rng.normal(size=(n, 4)).astype(np.float32),
        opacities=rng.uniform(-1.0, 2.0, n).astype(np.float32),
        color_logits=rng.uniform(-1.5, 1.5, (n, 3)).astype(np.float32))
    if sh_degree:
        p.primitives.write_features_rest((rng.standard_normal((n, p.buffers.sh.rest_floats)) * 0.2)
                                         .astype(np.float32))
    p.targets.set_image(rng.uniform(0.0, 1.0, (32, 40, 3)).astype(np.float32))
    return p


def _steps(p, sh_degree: int, steps: int = 4):
    from engine.config.config import AdamLRs
    from engine.data.dataset import simple_camera

    lrs = AdamLRs(mean=1e-3, scale=5e-3, rot=1e-3, opacity=2.5e-2, color=2.5e-3, sh_rest=1e-3)
    for k in range(steps):
        cam = simple_camera(40, 32, eye=(0.3 * k - 0.4, -0.2, 0.0), target=(0.0, 0.0, 4.0), fovy_degrees=55.0)
        p.train_step(cam, lrs=lrs, active_sh_degree=sh_degree)
    p.device.wait_for_idle()
    out = {"records": p.primitives.read()}
    if sh_degree:
        out["rest"] = p.primitives.read_features_rest(p.primitives.count())
    return out


# Each scalar's first moment in the fp32 AdamState, in GRAD_SCALAR_COMPONENTS order (see test_adam_bf16).
M_IDX = [0, 1, 2, 6, 7, 8, 12, 13, 14, 15, 20, 22, 23, 24]
BETA1 = 0.9


def _first_moments(p, sh_degree: int, opacity_reg: float = 0.0,
                   track_peak: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    """One step with every learning rate 0: Adam's first moment is (1 - beta1) times the gradient it was
    given, per pixel, and nothing moves."""
    from engine.config.config import AdamLRs
    from engine.data.dataset import simple_camera

    cam = simple_camera(40, 32, eye=(-0.3, -0.2, 0.0), target=(0.0, 0.0, 4.0), fovy_degrees=55.0)
    p.train_step(cam, lrs=AdamLRs(mean=0.0, scale=0.0, rot=0.0, opacity=0.0, color=0.0, sh_rest=0.0),
                 active_sh_degree=sh_degree, opacity_reg=opacity_reg, track_peak=track_peak)
    p.device.wait_for_idle()
    n = p.primitives.count()
    state = np.frombuffer(p.buffers.adam.state.storage.to_numpy().tobytes(), np.float32)
    m = state[: 28 * n].reshape(n, 28)[:, M_IDX].astype(np.float64) / (1.0 - BETA1)
    rest = None
    if sh_degree:
        floats = p.buffers.sh.rest_floats
        words = np.frombuffer(p.buffers.sh.adam_rest.storage.to_numpy().tobytes(), np.float32)
        rest = np.stack([words[2 * s * p.max_splats: 2 * s * p.max_splats + n] for s in range(floats)], 1)
        rest = rest.astype(np.float64) / (1.0 - BETA1)
    return m, rest


@pytest.mark.parametrize("int32", [False, True])
@pytest.mark.parametrize("sh_degree,mip,reg", [(0, False, False), (3, False, False), (2, True, True)])
def test_the_fused_step_gives_adam_the_split_chains_gradients(gpu_device, sh_degree: int, mip: bool, reg: bool,
                                                              int32: bool) -> None:
    """The same gradients up to the split chain's fixed point: it stores each 3D gradient truncated to one
    quantum, then adds the SH mean term and two regularizer terms truncated the same way."""
    from _gpu_testkit import get_slang_session
    from engine.backend.compute.fixed_point import fixed_point_format
    from engine.config.config import RasterConfig, RegularizationConfig

    kwargs = {}
    if int32:
        kwargs["slang_session"] = get_slang_session(gpu_device, {"FIXED_POINT_INT32": "1"})
    if mip:
        kwargs["raster_config"] = RasterConfig(mip_enabled=True)
    if reg:
        # Strong enough to clear the int32 quantum at 200 splats, so both paths add it.
        kwargs["regularization_config"] = RegularizationConfig(scale_weight=4.0, anisotropy_weight=0.5,
                                                               max_anisotropy=2.0, flatness_weight=4.0)
    split_p = _pipeline(gpu_device, False, sh_degree, **kwargs)
    fmt = fixed_point_format(split_p.slang_session)
    split, split_rest = _first_moments(split_p, sh_degree)
    fused, fused_rest = _first_moments(_pipeline(gpu_device, True, sh_degree, **kwargs), sh_degree)

    assert np.abs(split).max() > 0.0
    quantum = (1.0 / fmt.scale) / (40 * 32) if np.dtype(fmt.dtype).kind == "i" else 0.0
    bound = 4.0 * quantum + 1e-5 * np.abs(split) + 1e-12
    worst = np.abs(fused - split) / bound
    assert worst.max() <= 1.0, (np.unravel_index(worst.argmax(), worst.shape), worst.max())
    if sh_degree:
        # The rest gradient comes from the same colour gradient and clamp mask on both paths (#88).
        np.testing.assert_allclose(fused_rest, split_rest, rtol=1e-5, atol=1e-12)
        assert np.abs(split_rest).max() > 0.0


def test_the_fused_step_matches_the_split_chain_under_the_default_opacity_method(gpu_device) -> None:
    """The opacity regularizer and the dead-splat test's peak weights, the default since #110: both paths add
    the same pull to the opacity gradient, to the splats rendered this step only, and stamp the same peaks."""
    from engine.backend.compute.fixed_point import fixed_point_format
    from engine.config.config import DeadSplatConfig

    def run(fused: bool):
        p = _pipeline(gpu_device, fused, 2, dead_splats=DeadSplatConfig(weight=0.02))
        m, rest = _first_moments(p, 2, opacity_reg=0.01, track_peak=True)
        n = p.primitives.count()
        peak = p.buffers.densification.peak_weight.storage.to_numpy().view(np.uint32)[:n].copy()
        return p, m, rest, peak

    split_p, split, split_rest, split_peak = run(False)
    _, fused, fused_rest, fused_peak = run(True)
    fmt = fixed_point_format(split_p.slang_session)
    quantum = (1.0 / fmt.scale) / (40 * 32) if np.dtype(fmt.dtype).kind == "i" else 0.0
    bound = 4.0 * quantum + 1e-5 * np.abs(split) + 1e-12
    worst = np.abs(fused - split) / bound
    assert worst.max() <= 1.0, (np.unravel_index(worst.argmax(), worst.shape), worst.max())
    np.testing.assert_allclose(fused_rest, split_rest, rtol=1e-5, atol=1e-12)
    assert split_peak.any()
    np.testing.assert_array_equal(fused_peak, split_peak)


def test_the_fused_step_repeats_bit_for_bit(gpu_device) -> None:
    first = _steps(_pipeline(gpu_device, True, 2), 2)
    second = _steps(_pipeline(gpu_device, True, 2), 2)
    assert first["records"].tobytes() == second["records"].tobytes()
    assert first["rest"].tobytes() == second["rest"].tobytes()


def test_the_fused_step_allocates_no_3d_gradients(gpu_device) -> None:
    fused, split = _pipeline(gpu_device, True, 0), _pipeline(gpu_device, False, 0)
    for name in GRAD_GEOMETRY_COMPONENTS:
        assert fused.buffers.gradients.params[name].storage.size < split.buffers.gradients.params[name].storage.size
    for name in ("opacity", "color_r"):
        assert fused.buffers.gradients.params[name].storage.size == split.buffers.gradients.params[name].storage.size
