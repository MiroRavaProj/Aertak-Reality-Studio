# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The 8-bit SH-rest Adam moments (#98): the codec, Adam through it, and a pipeline with it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import slangpy as spy
from _gpu_testkit import get_slang_session

pytestmark = pytest.mark.gpu

SH8 = {"ADAM_MOMENTS_BF16": "1", "ADAM_MOMENTS_SH8": "1"}
L_LO = -32.5754247
L_STEP = -L_LO / 255.0
R0 = 1e-8 / 64.0


def _module(device) -> spy.Module:
    session = get_slang_session(device, SH8)
    return spy.Module(session.load_module(str(Path(__file__).with_name("shaders") / "sh8_tests.slang")))


def _encode(module, m, v, seeds) -> np.ndarray:
    d = module.device
    return module.sh8EncodeTest(spy.Tensor.from_numpy(d, np.asarray(m, np.float32)),
                                spy.Tensor.from_numpy(d, np.asarray(v, np.float32)),
                                spy.Tensor.from_numpy(d, np.asarray(seeds, np.uint32))).to_numpy()


def _decode(module, bits) -> np.ndarray:
    return module.sh8DecodeTest(spy.Tensor.from_numpy(module.device, np.asarray(bits, np.uint32))).to_numpy()


def test_a_zero_word_is_a_fresh_moment(gpu_device) -> None:
    module = _module(gpu_device)
    assert np.array_equal(_decode(module, np.zeros(4, np.uint32)), np.zeros((4, 2)))
    # Fresh moments encode back to zero, so densification's zero words and a cleared state agree.
    assert np.array_equal(_encode(module, np.zeros(64), np.zeros(64), np.arange(64)), np.zeros(64))


def test_non_finite_moments_store_a_fresh_moment(gpu_device) -> None:
    module = _module(gpu_device)
    bits = _encode(module, [np.nan, 1e-6, np.inf, 1e-6], [1e-12, np.nan, 1e-12, np.inf], np.arange(4))
    assert np.array_equal(bits, np.zeros(4))


def test_the_round_trip_is_within_one_step_and_unbiased(gpu_device) -> None:
    module = _module(gpu_device)
    rng = np.random.default_rng(3)
    n = 1 << 16
    r = np.exp2(rng.uniform(-30.0, -2.0, n)).astype(np.float32)
    u = rng.uniform(-3.0, 3.0, n).astype(np.float32)
    m = u * (r + 1e-8)
    decoded = _decode(module, _encode(module, m, r * r, np.arange(n)))
    r_back = np.sqrt(decoded[:, 1])
    # One step of l is 2^(L_STEP) in r: stochastic rounding picks one of the two neighbours.
    ratio = np.log2((r_back + R0) / (r + R0))
    assert np.abs(ratio).max() <= L_STEP * 1.0001
    assert abs(ratio.mean()) < 0.02 * L_STEP
    u_back = decoded[:, 0] / (r_back + 1e-8)
    assert np.abs(u_back - u * (r + 1e-8) / (r_back + 1e-8)).max() <= 4.0 / 127 * 1.0001
    # The same input and seed give the same bits.
    assert np.array_equal(_encode(module, m, r * r, np.arange(n)), _encode(module, m, r * r, np.arange(n)))


def test_adam_through_the_codec_converges_and_v_follows_the_gradient(gpu_device) -> None:
    module = _module(gpu_device)
    d = gpu_device
    count = 256
    seeds = np.arange(count, dtype=np.uint32)

    def run(stored: int) -> np.ndarray:
        return module.sh8AdamRun(spy.Tensor.from_numpy(d, np.full(count, 1.0, np.float32)),
                                 spy.Tensor.from_numpy(d, np.full(count, 1e-6, np.float32)),
                                 spy.Tensor.from_numpy(d, np.full(count, 0.2, np.float32)),
                                 spy.Tensor.from_numpy(d, seeds), 2000, stored).to_numpy()

    exact, coded = run(0), run(1)
    # Both reach the noise floor around 0 from p = 1.
    assert np.abs(exact[:, 0]).max() < 0.1
    assert np.abs(coded[:, 0]).max() < 0.1
    # The gradient scale rose 100x at the half: v followed it, within a few steps of the codec.
    ratio = coded[:, 1] / exact[:, 1]
    assert np.median(np.abs(np.log2(ratio))) < 4 * L_STEP


def test_a_pipeline_with_sh8_moments_trains_its_rest_coefficients(gpu_device) -> None:
    from _pipeline_testkit import TestPipeline
    from engine.config.config import AdamLRs, AppearanceConfig, LossConfig
    from engine.data.dataset import simple_camera

    session = get_slang_session(gpu_device, SH8)
    n, size = 64, 32
    p = TestPipeline(device=gpu_device, width=size, height=size, max_splats=256, slang_session=session,
                     appearance_config=AppearanceConfig(sh_degree=3),
                     loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0), fused_step=True)
    # 45 coefficients in 23 words a splat.
    assert p.buffers.sh.moment_planes == 23
    assert p.buffers.sh.adam_rest.storage.size == 23 * 4 * 256
    rng = np.random.default_rng(2)
    p.set_primitive_from_numpy(
        means=(rng.uniform(-0.6, 0.6, (n, 3)) + [0.0, 0.0, 3.0]).astype(np.float32),
        log_scales=np.log(rng.uniform(0.08, 0.2, (n, 3))).astype(np.float32),
        rot_quats=rng.normal(size=(n, 4)).astype(np.float32),
        opacities=rng.uniform(0.0, 2.0, n).astype(np.float32),
        color_logits=rng.uniform(-1.0, 1.0, (n, 3)).astype(np.float32))
    p.targets.set_image(rng.uniform(0.0, 1.0, (size, size, 3)).astype(np.float32))
    before = p.primitives.read_features_rest(n).copy()
    for k in range(6):
        cam = simple_camera(size, size, eye=(0.2 * k - 0.5, 0.1, 0.0), target=(0.0, 0.0, 3.0), fovy_degrees=50.0)
        p.train_step(cam, lrs=AdamLRs(sh_rest=1e-2), active_sh_degree=3)
    p.device.wait_for_idle()
    after = p.primitives.read_features_rest(n)
    assert np.isfinite(after).all()
    assert np.abs(after - before).max() > 1e-3
    words = p.buffers.sh.adam_rest.storage.to_numpy().view(np.uint32).reshape(23, 256)
    assert np.count_nonzero(words[:, :n]) > 0
    assert not words[:, n:].any()  # Slots past the live splats stay fresh.
