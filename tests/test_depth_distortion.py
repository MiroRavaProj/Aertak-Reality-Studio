# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The depth distortion loss (#52): per pixel the weighted variance of ln(depth) along the ray, and its backward."""

from __future__ import annotations

import numpy as np
import pytest

from engine.config.config import LossConfig, ShaderSpecialization, tracking_buffers
from engine.frontend.factory import shader_defines


def test_the_distortion_is_off_by_default() -> None:
    assert LossConfig().depth_distortion_weight == 0.0
    assert "depth_distortion" not in tracking_buffers(None)
    sizes = tracking_buffers(None, depth_distortion=True)
    assert sizes["depth_gradients"] is True and sizes["depth_distortion"] is True
    assert shader_defines(ShaderSpecialization(raster_depth=True, depth_distortion=True)) == {
        "RASTER_DEPTH": "1", "DEPTH_DISTORTION": "1"}


def test_the_flag_reaches_the_loss_and_the_shaders() -> None:
    from engine.config.resolve import RunConfig, shader_specialization
    from engine.frontend.cli import build_parser
    args = build_parser().parse_args(["--depth-distortion", "0.1"])
    spec = shader_specialization(args)
    assert spec.raster_depth and spec.depth_distortion
    assert RunConfig.from_args(args, scene_extent=1.0).loss.depth_distortion_weight == pytest.approx(0.1)
    off = shader_specialization(build_parser().parse_args([]))
    assert not off.raster_depth and not off.depth_distortion


# --- the gradient (GPU) ---------------------------------------------------------------------------------------

W = H = 16
WEIGHT = 2.0


def _scene():
    """Three half-transparent splats one behind the other, so every covered pixel spreads its weight in depth."""
    return {
        "means": np.array([[0.05, -0.03, 2.0], [0.1, 0.08, 2.6], [-0.08, 0.02, 3.4]], dtype=np.float32),
        "log_scales": np.log(np.array([[0.5, 0.4, 0.3], [0.45, 0.5, 0.4], [0.6, 0.55, 0.4]], dtype=np.float32)),
        "rot_quats": np.array([[0.9659, 0.0, 0.2588, 0.0], [1.0, 0.0, 0.0, 0.0], [0.966, 0.259, 0.0, 0.0]],
                              dtype=np.float32),
        "opacities": np.array([0.5, 0.6, 0.8], dtype=np.float32),
        "color_logits": np.array([[1.0, -1.0, 0.5], [-1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32),
    }


def _pipeline(gpu_device, weight: float, **kwargs):
    from _pipeline_testkit import TestPipeline
    from engine.backend.compute.device import create_slang_session
    spec = ShaderSpecialization(raster_depth=True, depth_distortion=True)
    session = create_slang_session(gpu_device, shader_defines(spec))
    pipeline = TestPipeline(device=gpu_device, width=W, height=H, max_splats=16, slang_session=session,
                            loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0, solid_weight=0.0,
                                                   depth_distortion_weight=weight), **kwargs)
    pipeline.targets.set_image(np.ones((H, W, 3), dtype=np.float32))
    return pipeline


def _camera(eye):
    from engine.data.dataset import simple_camera
    return simple_camera(width=W, height=H, eye=eye, target=(0.0, 0.0, 2.6), up=(0.0, 1.0, 0.0),
                         fovy_degrees=60.0)


def _loss(pipeline, camera, scene) -> float:
    """WEIGHT * sum over pixels of W*S - C*C, from the forward's images."""
    pipeline.set_primitive_from_numpy(**scene)
    pipeline.forward_and_loss(camera)
    pipeline.runtime.wait_for_idle()
    d = pipeline.buffers.depth
    tex = d.distortion_image
    cs = d.distortion_image.to_numpy().reshape(tex.height, tex.width, 2)[:H, :W].astype(np.float64)
    out = pipeline.buffers.raster.output_image
    alpha = out.to_numpy().reshape(out.height, out.width, 4)[:H, :W, 3].astype(np.float64)
    return WEIGHT * float(np.sum(alpha * cs[..., 1] - cs[..., 0] ** 2))


def _gradients(pipeline, camera, scene) -> dict[str, np.ndarray]:
    pipeline.set_primitive_from_numpy(**scene)
    pipeline.optimizer.zero_grad()
    pipeline.forward_and_loss(camera)
    with pipeline.commands.recording("backward"):
        pipeline.run_backward()
    pipeline.runtime.wait_for_idle()
    return pipeline.read_gradients()


@pytest.mark.parametrize("variant", ["per-bucket", "per-splat", "portable"])
@pytest.mark.parametrize("eye", [(0.0, 0.0, 0.0), (0.5, 0.3, -0.2)], ids=["straight", "oblique"])
def test_the_distortion_gradient_matches_finite_differences(gpu_device, monkeypatch, variant, eye) -> None:
    if variant == "portable":   # the backward of cards without 32-lane waves, run here on purpose
        monkeypatch.setattr("engine.backend.render.backward.wide_waves", lambda device: False)
    per_bucket = variant != "per-splat"
    camera = _camera(eye)
    on = _pipeline(gpu_device, WEIGHT, use_flat_bucket_backward=per_bucket)
    off = _pipeline(gpu_device, 0.0, use_flat_bucket_backward=per_bucket)
    scene = _scene()
    assert _loss(on, camera, scene) > 1e-3, "the scene spreads weight in depth"
    grad = {k: v - off_v for (k, v), off_v in zip(_gradients(on, camera, scene).items(),
                                                     _gradients(off, camera, scene).values())}
    unit = on.backward.position_unit
    eps = 1e-3
    analytic, numeric = [], []
    for splat in range(3):
        for key, axis, name, scale in [("means", 0, "mean_x", unit), ("means", 1, "mean_y", unit),
                                       ("means", 2, "mean_z", unit), ("log_scales", 0, "log_scale_x", 1.0)]:
            plus, minus = ({**scene, key: scene[key].copy()} for _ in range(2))
            plus[key][splat, axis] += eps
            minus[key][splat, axis] -= eps
            numeric.append((_loss(on, camera, plus) - _loss(on, camera, minus)) / (2 * eps))
            analytic.append(grad[name][splat] / scale)
    # Each component within 2% of the largest: the forward drops weights under 1/255, so a finite difference
    # of a component a hundred times smaller than the largest moves by about 10% with eps (0.040 at 2e-3,
    # 0.045 at 5e-4 against 0.043 here), while the large ones agree to 1e-3.
    largest = max(abs(v) for v in numeric)
    np.testing.assert_allclose(analytic, numeric, rtol=0.01, atol=0.02 * largest)


def test_one_opaque_surface_has_no_distortion(gpu_device) -> None:
    """A single splat: all of a pixel's weight is at one depth, so D = 0 and the loss gives no gradient."""
    camera = _camera((0.0, 0.0, 0.0))
    one = {k: v[:1] for k, v in _scene().items()}
    on = _pipeline(gpu_device, WEIGHT)
    off = _pipeline(gpu_device, 0.0)
    assert abs(_loss(on, camera, one)) < 1e-4
    a, b = _gradients(on, camera, one), _gradients(off, camera, one)
    for name in a:
        np.testing.assert_allclose(a[name], b[name], atol=2e-4, err_msg=name)
