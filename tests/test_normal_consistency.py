# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The normal consistency (#52): the rendered normal, each splat's shortest axis blended, held to the normal of the
rendered depth; and the flatness regularizer that gives splats a shortest axis."""

from __future__ import annotations

import numpy as np
import pytest

from engine.config.config import LossConfig, RegularizationConfig, ShaderSpecialization, tracking_buffers
from engine.frontend.factory import shader_defines


def test_the_normal_consistency_is_off_by_default() -> None:
    assert LossConfig().normal_consistency_weight == 0.0
    assert RegularizationConfig().flatness_weight == 0.0
    assert "depth_normals" not in tracking_buffers(None)
    sizes = tracking_buffers(None, depth_normals=True)
    assert sizes["depth_gradients"] is True and sizes["depth_normals"] is True
    assert shader_defines(ShaderSpecialization(raster_depth=True, depth_normals=True)) == {
        "RASTER_DEPTH": "1", "DEPTH_NORMALS": "1"}


def test_the_flags_reach_the_loss_and_the_shaders() -> None:
    from engine.config.resolve import RunConfig, shader_specialization
    from engine.frontend.cli import build_parser
    args = build_parser().parse_args(["--normal-consistency", "0.05", "--flatness-reg", "2"])
    spec = shader_specialization(args)
    assert spec.raster_depth and spec.depth_normals and not spec.depth_distortion
    config = RunConfig.from_args(args, scene_extent=1.0)
    assert config.loss.normal_consistency_weight == pytest.approx(0.05)
    assert config.regularization.flatness_weight == pytest.approx(2.0)
    off = shader_specialization(build_parser().parse_args([]))
    assert not off.raster_depth and not off.depth_normals


# --- the gradient (GPU) ---------------------------------------------------------------------------------------

W = H = 16
WEIGHT = 2.0


def _quat(axis, degrees):
    axis = np.asarray(axis, np.float64) / np.linalg.norm(axis)
    half = np.deg2rad(degrees) / 2
    return [np.cos(half), *(np.sin(half) * axis)]


def _scene():
    """Flat splats: an opaque one behind that fills the frame, tilted so that its own normal is not the one of its
    flat depth, and two half-transparent ones in front at other tilts, so the depth bends where they are."""
    return {
        "means": np.array([[0.0, 0.0, 4.0], [0.15, -0.1, 2.6], [-0.2, 0.15, 3.0]], dtype=np.float32),
        "log_scales": np.log(np.array([[4.0, 4.0, 0.02], [0.5, 0.4, 0.03], [0.45, 0.6, 0.02]], dtype=np.float32)),
        "rot_quats": np.array([_quat((1, 0.3, 0), 30), _quat((0.2, 1, 0), 40), _quat((1, -1, 0.3), 35)],
                              dtype=np.float32),
        "opacities": np.array([0.99, 0.6, 0.5], dtype=np.float32),
        "color_logits": np.array([[1.0, -1.0, 0.5], [-1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32),
    }


def _pipeline(gpu_device, weight: float, **kwargs):
    from _pipeline_testkit import TestPipeline
    from engine.backend.compute.device import create_slang_session
    spec = ShaderSpecialization(raster_depth=True, depth_normals=True)
    session = create_slang_session(gpu_device, shader_defines(spec))
    pipeline = TestPipeline(device=gpu_device, width=W, height=H, max_splats=16, slang_session=session,
                            loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0, solid_weight=0.0,
                                                   normal_consistency_weight=weight), **kwargs)
    pipeline.targets.set_image(np.ones((H, W, 3), dtype=np.float32))
    return pipeline


def _camera():
    from engine.data.dataset import simple_camera
    return simple_camera(width=W, height=H, eye=(0.1, 0.05, 0.0), target=(0.0, 0.0, 3.0), up=(0.0, 1.0, 0.0),
                         fovy_degrees=60.0)


def _image(texture, channels):
    return texture.to_numpy().reshape(texture.height, texture.width, channels)[:H, :W].astype(np.float64)


def _loss(pipeline, camera, scene) -> float:
    """WEIGHT * the sum over pixels of s + sqrt(s), s = (1 - cos) / 2, from the forward's images, as
    losses/depth_normal.slang computes it."""
    pipeline.set_primitive_from_numpy(**scene)
    pipeline.forward_and_loss(camera)
    pipeline.runtime.wait_for_idle()
    alpha = _image(pipeline.buffers.raster.output_image, 4)[..., 3]
    E = _image(pipeline.buffers.depth.image, 2)[..., 0]
    N = _image(pipeline.buffers.depth.normals.image, 4)[..., :3]
    has = alpha >= 0.5
    z = np.where(has, E / np.maximum(alpha, 1e-12), 0.0) + pipeline.rasterizer.depth_origin
    P = camera.proj_matrix.astype(np.float64)

    def point(qx, qy, depth):
        ndc = np.array([qx / W * 2 - 1, qy / H * 2 - 1])
        w = P[3, 2] * depth + P[3, 3]
        return np.array([(ndc[0] * w - P[0, 2] * depth - P[0, 3]) / P[0, 0],
                         (ndc[1] * w - P[1, 2] * depth - P[1, 3]) / P[1, 1], depth])

    total = 0.0
    for y in range(1, H - 1):
        for x in range(1, W - 1):
            if not (has[y, x] and has[y, x - 1] and has[y, x + 1] and has[y - 1, x] and has[y + 1, x]):
                continue
            qx, qy = x + 0.5, y + 0.5
            n = np.cross(point(qx + 1, qy, z[y, x + 1]) - point(qx - 1, qy, z[y, x - 1]),
                         point(qx, qy + 1, z[y + 1, x]) - point(qx, qy - 1, z[y - 1, x]))
            if n @ point(qx, qy, z[y, x]) > 0:
                n = -n
            if N[y, x] @ N[y, x] < 1e-12 or n @ n < 1e-24:
                continue
            s = 0.5 - 0.5 * (N[y, x] / np.linalg.norm(N[y, x])) @ (n / np.linalg.norm(n))
            total += s + np.sqrt(max(s, 1e-12))
    return WEIGHT * total


def _gradients(pipeline, camera, scene) -> dict[str, np.ndarray]:
    pipeline.set_primitive_from_numpy(**scene)
    pipeline.optimizer.zero_grad()
    pipeline.forward_and_loss(camera)
    with pipeline.commands.recording("backward"):
        pipeline.run_backward()
    pipeline.runtime.wait_for_idle()
    return pipeline.read_gradients()


@pytest.mark.parametrize("variant", ["per-bucket", "per-splat", "portable"])
def test_the_normal_consistency_gradient_matches_finite_differences(gpu_device, monkeypatch, variant) -> None:
    if variant == "portable":   # the backward of cards without 32-lane waves, run here on purpose
        monkeypatch.setattr("engine.backend.render.backward.wide_waves", lambda device: False)
    per_bucket = variant != "per-splat"
    camera = _camera()
    on = _pipeline(gpu_device, WEIGHT, use_flat_bucket_backward=per_bucket)
    off = _pipeline(gpu_device, 0.0, use_flat_bucket_backward=per_bucket)
    scene = _scene()
    assert _loss(on, camera, scene) > 1.0, "the splats' normals disagree with the depth's"
    grad = {k: v - off_v for (k, v), off_v in zip(_gradients(on, camera, scene).items(),
                                                     _gradients(off, camera, scene).values())}
    unit = on.backward.position_unit
    eps = 1e-3
    analytic, numeric, names = [], [], []
    for splat in range(3):
        for key, axis, name, scale in [("means", 0, "mean_x", unit), ("means", 1, "mean_y", unit),
                                       ("means", 2, "mean_z", unit), ("log_scales", 0, "log_scale_x", 1.0),
                                       ("rot_quats", 0, "rot_w", 1.0), ("rot_quats", 1, "rot_x", 1.0),
                                       ("rot_quats", 2, "rot_y", 1.0), ("rot_quats", 3, "rot_z", 1.0)]:
            plus, minus = ({**scene, key: scene[key].copy()} for _ in range(2))
            plus[key][splat, axis] += eps
            minus[key][splat, axis] -= eps
            numeric.append((_loss(on, camera, plus) - _loss(on, camera, minus)) / (2 * eps))
            analytic.append(grad[name][splat] / scale)
            names.append(f"{splat}:{name}")
    # As the distortion's test: each component within 2% of the largest, since the forward drops weights
    # under 1/255 and so moves a small component's finite difference with eps.
    largest = max(abs(v) for v in numeric)
    assert largest > 0.1
    np.testing.assert_allclose(analytic, numeric, rtol=0.01, atol=0.02 * largest,
                               err_msg=str(list(zip(names, np.round(analytic, 4), np.round(numeric, 4)))))
