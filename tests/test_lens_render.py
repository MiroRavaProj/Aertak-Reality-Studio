# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Training draws through the camera's lens (#54, the fisheye #55).

The lens kernels are the projecting kernels compiled with ``TRAIN_LENS_OPENCV`` (or
``TRAIN_LENS_FISHEYE``); pinhole cameras keep the
kernels they had. These tests check the shared camera layout, the lens maths against the alignment's
float64 reference, that a lens with no coefficients draws and trains as the pinhole does, and that a
barrel lens draws what a pinhole picture resampled through the same lens shows.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import slangpy as spy

from _pipeline_testkit import TestPipeline
from engine.backend.render.camera_data import CAMERA_BYTES, pack_camera
from engine.backend.render.pipeline import TrainingPipeline
from engine.config.config import RasterConfig
from engine.data.colmap import _projection_matrix
from engine.data.dataset import Camera, simple_camera
from engine.data.distortion import Lens, fisheye_lens, fisheye_theta_d, lens_of
from engine.sfm import reference as ref

pytestmark = pytest.mark.gpu

SHADER = Path(__file__).parent / "shaders" / "lens_tests.slang"
W, H = 160, 120
FOCAL = 100.0


def _module(device) -> spy.Module:
    return spy.Module.load_from_file(device, str(SHADER))


def _camera(lens_params=None, width=W, height=H, focal=FOCAL) -> Camera:
    base = simple_camera(width, height, eye=(0.0, 0.0, -3.0), target=(0.0, 0.0, 0.0))
    proj = _projection_matrix(focal, focal, width / 2, height / 2, width, height, 0.01, 100.0)
    lens = None if lens_params is None else lens_of("OPENCV", [focal, focal, width / 2, height / 2, *lens_params],
                                                     width, height)
    return Camera(base.view_matrix, proj, (width, height), lens=lens)


def _zero_lens(camera: Camera) -> Camera:
    """A camera with a lens whose coefficients are all zero: the pinhole, through the lens kernels."""
    p = camera.proj_matrix
    lens = Lens(k=(0.0,) * 6, p=(0.0, 0.0), r2_max=16.0,
                half_extent=(1.0 / abs(float(p[0, 0])), 1.0 / abs(float(p[1, 1]))))
    return replace(camera, lens=lens)


def _splats(n: int = 160, seed: int = 5, spread: float = 1.6) -> dict:
    rng = np.random.default_rng(seed)
    means = np.column_stack([rng.uniform(-spread, spread, n), rng.uniform(-spread * 0.75, spread * 0.75, n),
                             rng.uniform(-0.5, 0.5, n)]).astype(np.float32)
    return dict(
        means=means,
        log_scales=np.log(rng.uniform(0.06, 0.18, (n, 3))).astype(np.float32),
        rot_quats=np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), (n, 1)),
        opacities=rng.uniform(0.4, 0.95, n).astype(np.float32),
        color_logits=rng.normal(0.0, 1.0, (n, 3)).astype(np.float32),
    )


def _render(device, camera: Camera, cluster_cull: bool = True, splats: dict | None = None) -> np.ndarray:
    w, h = camera.image_size
    pipeline = TrainingPipeline(device=device, width=w, height=h, max_splats=256, viewer_only=True,
                                raster_config=RasterConfig(cluster_cull=cluster_cull))
    pipeline.set_gaussians(**(splats or _splats()))
    pipeline.render(camera)
    return pipeline.read_output_image()


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    return float(10 * np.log10(1.0 / max(np.mean((a - b) ** 2), 1e-20)))


def test_the_camera_reads_back_as_python_packs_it(gpu_device) -> None:
    lens = lens_of("FULL_OPENCV", [800.0, 801.0, 400.0, 300.0, -0.12, 0.05, 0.001, -0.0005, 0.01, 0.002, 0.003,
                                   0.004], 800, 600)
    rng = np.random.default_rng(1)
    camera = Camera(rng.normal(size=(4, 4)).astype(np.float32), rng.normal(size=(4, 4)).astype(np.float32),
                    (800, 600), lens=lens)
    packed = pack_camera(camera, 0.25)
    buffer = gpu_device.create_buffer(size=CAMERA_BYTES, usage=spy.BufferUsage.shader_resource)
    buffer.copy_from_numpy(packed.view(np.uint8))
    fields = gpu_device.create_buffer(size=CAMERA_BYTES, usage=spy.BufferUsage.unordered_access)
    session = gpu_device.slang_session
    kernel = gpu_device.create_compute_kernel(session.load_program(str(SHADER), ["readCamera"]))
    kernel.dispatch(thread_count=[1, 1, 1], camera=buffer, fields=fields)
    got = fields.to_numpy().view(np.float32)
    assert got.view(np.uint32).tolist() == packed.view(np.uint32).tolist()


def test_the_lens_matches_the_alignment_reference(gpu_device) -> None:
    module = _module(gpu_device)
    rng = np.random.default_rng(2)
    x = rng.uniform(-0.8, 0.8, (64, 2)).astype(np.float32)
    k8 = np.array([-0.12, 0.05, 0.001, -0.0005, 0.01, 0.02, 0.003, 0.004])     # k1 k2 p1 p2 k3 k4 k5 k6
    k_num = np.tile(np.float32([k8[0], k8[1], k8[4]]), (64, 1))
    k_den = np.tile(np.float32([k8[5], k8[6], k8[7]]), (64, 1))
    p = np.tile(np.float32([k8[2], k8[3]]), (64, 1))
    tensors = [spy.Tensor.from_numpy(gpu_device, a) for a in (x, k_num, k_den, p)]
    distorted = module.opencvDistort(*tensors).to_numpy()
    jacobian = module.opencvJacobian(*tensors).to_numpy().reshape(-1, 2, 2)
    expected, d_expected, _ = ref.distort(np.repeat(k8[None], 64, 0), x.astype(np.float64))
    np.testing.assert_allclose(distorted, expected, rtol=0, atol=2e-6)
    np.testing.assert_allclose(jacobian, d_expected, rtol=0, atol=2e-5)
    # And the analytic reference against finite differences, so that both are the derivative.
    h = 1e-6
    for axis in range(2):
        step = np.zeros(2)
        step[axis] = h
        plus, _, _ = ref.distort(np.repeat(k8[None], 64, 0), x + step)
        minus, _, _ = ref.distort(np.repeat(k8[None], 64, 0), x - step)
        np.testing.assert_allclose(d_expected[:, :, axis], (plus - minus) / (2 * h), atol=1e-6)


def test_a_lens_with_no_coefficients_draws_as_the_pinhole(gpu_device) -> None:
    camera = _camera()
    pinhole = _render(gpu_device, camera)
    through_lens = _render(gpu_device, _zero_lens(camera))
    assert pinhole[..., 3].max() > 0.5
    np.testing.assert_allclose(through_lens, pinhole, atol=2e-5)


@pytest.mark.parametrize("fused", [False, True], ids=["split", "fused"])
def test_a_lens_with_no_coefficients_trains_as_the_pinhole(gpu_device, fused) -> None:
    camera = _camera()
    target = np.random.default_rng(3).uniform(0, 1, (H, W, 3)).astype(np.float32)
    finals = []
    for view in (camera, _zero_lens(camera)):
        pipeline = TestPipeline(device=gpu_device, width=W, height=H, max_splats=256, fused_step=fused)
        pipeline.set_gaussians(**_splats())
        for _ in range(3):
            pipeline.targets.set_image(target)
            pipeline.train_step(view)
        pipeline.runtime.wait_for_idle()
        assert pipeline.rasterizer.lens == (view.lens is not None)
        finals.append(pipeline.primitives.read())
    for name in finals[0].dtype.names:
        np.testing.assert_allclose(finals[1][name], finals[0][name], rtol=1e-4, atol=1e-6, err_msg=name)


def _reference_through_lens(device, camera: Camera, scale: int = 4) -> np.ndarray:
    """A pinhole picture ``scale`` times finer that covers the lens's whole field, sampled where the lens
    puts each pixel of ``camera``: what the lens camera must see."""
    lens = camera.lens
    hx, hy = (1.05 * e for e in lens.half_extent)
    focal = scale * FOCAL
    w4, h4 = int(np.ceil(2 * hx * focal)), int(np.ceil(2 * hy * focal))
    proj = _projection_matrix(focal, focal, w4 / 2, h4 / 2, w4, h4, 0.01, 100.0)
    big = _render(device, Camera(camera.view_matrix, proj, (w4, h4)))
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    pixels = np.column_stack([u.ravel(), v.ravel()])
    params = np.array([FOCAL, FOCAL, W / 2, H / 2, lens.k[0], lens.k[1], lens.p[0], lens.p[1]])
    x, ok = ref.undistort("OPENCV", np.repeat(params[None], len(pixels), 0), pixels)
    assert ok.all()
    map_x = (x[:, 0] * focal + w4 / 2 - 0.5).reshape(H, W).astype(np.float32)
    map_y = (x[:, 1] * focal + h4 / 2 - 0.5).reshape(H, W).astype(np.float32)
    import cv2
    return cv2.remap(big, map_x, map_y, cv2.INTER_LINEAR)


def test_a_barrel_lens_draws_what_the_lens_shows(gpu_device) -> None:
    camera = _camera([-0.15, 0.0, 0.0, 0.0])
    expected = _reference_through_lens(gpu_device, camera)
    through_lens = _render(gpu_device, camera)
    without_lens = _render(gpu_device, replace(camera, lens=None))
    near, far = _psnr(through_lens, expected), _psnr(without_lens, expected)
    assert near > 32.0, (near, far)
    assert near > far + 8.0, (near, far)


def test_the_cluster_cull_keeps_what_the_lens_sees_past_the_pinhole_field(gpu_device) -> None:
    camera = _camera([-0.15, 0.0, 0.0, 0.0])
    splats = _splats(spread=2.6)
    np.testing.assert_array_equal(_render(gpu_device, camera, True, splats), _render(gpu_device, camera, False, splats))


def test_splats_past_the_trust_radius_are_not_drawn(gpu_device) -> None:
    camera = _camera([-0.3, 0.0, 0.0, 0.0])          # folds at r^2 = 1.11, inside the picture's corners
    lens = camera.lens
    assert lens.r2_max == pytest.approx(1 / 0.9, rel=1e-5)
    # One small splat on the axis, one just past the trust radius, at depth 3 (the camera is at z = -3).
    z = 3.0
    r = np.sqrt(lens.r2_max) * 1.05 * z
    splats = dict(means=np.float32([[0.0, 0.0, 0.0], [r, 0.0, 0.0]]),
                  log_scales=np.log(np.full((2, 3), 0.02, np.float32)),
                  rot_quats=np.tile(np.float32([[1, 0, 0, 0]]), (2, 1)),
                  opacities=np.float32([0.9, 0.9]), color_logits=np.zeros((2, 3), np.float32))
    alone = dict(splats, **{k: v[:1] for k, v in splats.items()})
    np.testing.assert_array_equal(_render(gpu_device, camera, False, splats), _render(gpu_device, camera, False, alone))


FISHEYE_K = (0.03, -0.012, 0.002, -0.0003)


def test_the_fisheye_projects_by_angle_past_90_degrees(gpu_device) -> None:
    module = _module(gpu_device)
    rng = np.random.default_rng(8)
    directions = rng.normal(size=(96, 3))
    directions[:, 2] = np.abs(directions[:, 2]) * np.sign(rng.uniform(-0.3, 1, 96))    # some behind the lens
    p = (directions / np.linalg.norm(directions, axis=1, keepdims=True) * rng.uniform(0.5, 5, (96, 1)))
    p = p[np.arctan2(np.hypot(p[:, 0], p[:, 1]), p[:, 2]) < 2.0]
    k = np.tile(np.float32(FISHEYE_K), (len(p), 1))
    tensors = [spy.Tensor.from_numpy(gpu_device, a) for a in (p.astype(np.float32), k)]
    got = module.fisheyeProject(*tensors).to_numpy()

    def project(q):
        rho = np.hypot(q[:, 0], q[:, 1])
        return fisheye_theta_d(np.arctan2(rho, q[:, 2]), FISHEYE_K)[:, None] * q[:, :2] / rho[:, None]

    np.testing.assert_allclose(got, project(p), rtol=2e-5, atol=2e-6)
    for row in range(2):
        jac = module.fisheyeJacobianRow(*tensors, row).to_numpy()
        for axis in range(3):
            step = np.zeros(3)
            step[axis] = 1e-6
            fd = (project(p + step) - project(p - step))[:, row] / 2e-6
            np.testing.assert_allclose(jac[:, axis], fd, rtol=2e-3, atol=2e-4)


def test_the_fisheyes_closed_form_jacobian_is_its_derivative(gpu_device) -> None:
    """The renderer takes the fisheye's D = dd/dx in closed form (#151): it must be the derivative of the
    fisheye at x = p.xy / p.z."""
    module = _module(gpu_device)
    x = np.random.default_rng(12).uniform(-1.5, 1.5, (96, 2))
    k = np.tile(np.float32(FISHEYE_K), (len(x), 1))
    tensors = [spy.Tensor.from_numpy(gpu_device, a) for a in (x.astype(np.float32), k)]

    def distort(q):
        rho = np.hypot(q[:, 0], q[:, 1])
        return fisheye_theta_d(np.arctan(rho), FISHEYE_K)[:, None] * q / rho[:, None]

    np.testing.assert_allclose(module.fisheyeDistort(*tensors).to_numpy(), distort(x), rtol=2e-5, atol=2e-6)
    jac = module.fisheyeDistortJacobian(*tensors).to_numpy().reshape(-1, 2, 2)
    for axis in range(2):
        step = np.zeros(2)
        step[axis] = 1e-6
        fd = (distort(x + step) - distort(x - step)) / 2e-6
        np.testing.assert_allclose(jac[:, :, axis], fd, rtol=2e-3, atol=2e-4)


def _fisheye_camera(theta_max: float, focal: float = 30.0) -> Camera:
    base = simple_camera(W, H, eye=(0.0, 0.0, -3.0), target=(0.0, 0.0, 0.0))
    proj = _projection_matrix(focal, focal, W / 2, H / 2, W, H, 0.01, 100.0)
    return Camera(base.view_matrix, proj, (W, H),
                  lens=fisheye_lens([focal, focal, W / 2, H / 2, 0.0, 0.0, 0.0, 0.0], W, H, theta_max))


def _dots(camera: Camera, degrees) -> tuple[dict, np.ndarray]:
    """Small splats 3 away from the camera at ``degrees`` from its axis, in its x-z plane, and the pixel
    the equidistant fisheye puts each at."""
    view = np.asarray(camera.view_matrix, np.float64)
    eye = -view[:3, :3].T @ view[:3, 3]
    angles = np.radians(np.asarray(degrees, np.float64))
    local = np.column_stack([3 * np.sin(angles), np.zeros_like(angles), 3 * np.cos(angles)])
    means = eye + local @ view[:3, :3]
    proj = np.asarray(camera.proj_matrix, np.float64)
    w, h = camera.image_size
    pixels = np.column_stack([(proj[0, 0] * angles + proj[0, 2]) * 0.5 * w + 0.5 * w,
                              np.full_like(angles, (proj[1, 2] * 0.5 + 0.5) * h)])
    n = len(angles)
    splats = dict(means=means.astype(np.float32), log_scales=np.log(np.full((n, 3), 0.01, np.float32)),
                  rot_quats=np.tile(np.float32([[1, 0, 0, 0]]), (n, 1)), opacities=np.full(n, 0.9, np.float32),
                  color_logits=np.zeros((n, 3), np.float32))
    return splats, pixels


def test_the_fisheye_draws_splats_beside_and_behind_its_lens_where_it_sees_them(gpu_device) -> None:
    camera = _fisheye_camera(np.radians(110))
    splats, pixels = _dots(camera, [80.0, -100.0])
    alpha = _render(gpu_device, camera, False, splats)[..., 3]
    ys, xs = np.mgrid[0:H, 0:W] + 0.5
    for pixel in pixels:
        near = np.hypot(xs - pixel[0], ys - pixel[1]) < 6
        assert alpha[near].sum() > 0.3, pixel
        centre = np.array([(xs * alpha)[near].sum(), (ys * alpha)[near].sum()]) / alpha[near].sum()
        np.testing.assert_allclose(centre, pixel, atol=0.35)
    assert alpha[np.hypot(xs[..., None] - pixels[:, 0], ys[..., None] - pixels[:, 1]).min(-1) >= 6].max() < 1e-3


def test_the_fisheye_leaves_out_splats_past_theta_max(gpu_device) -> None:
    camera = _fisheye_camera(np.radians(100))
    splats, _ = _dots(camera, [40.0, 105.0])
    alone = {k: v[:1] for k, v in splats.items()}
    np.testing.assert_array_equal(_render(gpu_device, camera, False, splats), _render(gpu_device, camera, False, alone))


def _around(n: int = 200, seed: int = 9) -> dict:
    """Splats all around the fisheye camera at (0, 0, -3), behind it too."""
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    means = (d / np.linalg.norm(d, axis=1, keepdims=True) * rng.uniform(1.0, 4.0, (n, 1)) + [0, 0, -3])
    return dict(means=means.astype(np.float32), log_scales=np.log(rng.uniform(0.05, 0.2, (n, 3))).astype(np.float32),
                rot_quats=np.tile(np.float32([[1, 0, 0, 0]]), (n, 1)), opacities=rng.uniform(0.4, 0.9, n).astype(np.float32),
                color_logits=rng.normal(0, 1, (n, 3)).astype(np.float32))


def test_the_fisheye_cone_cull_keeps_what_the_fisheye_sees(gpu_device) -> None:
    camera = _fisheye_camera(np.radians(120))
    splats = _around()
    on = _render(gpu_device, camera, True, splats)
    assert on[..., 3].max() > 0.5
    np.testing.assert_array_equal(on, _render(gpu_device, camera, False, splats))


@pytest.mark.parametrize("fused", [False, True], ids=["split", "fused"])
def test_a_fisheye_camera_trains(gpu_device, fused) -> None:
    camera = _fisheye_camera(np.radians(100))
    target = np.random.default_rng(4).uniform(0, 1, (H, W, 3)).astype(np.float32)
    pipeline = TestPipeline(device=gpu_device, width=W, height=H, max_splats=256, fused_step=fused)
    pipeline.set_gaussians(**_around())
    before = pipeline.primitives.read()
    for _ in range(3):
        pipeline.targets.set_image(target)
        pipeline.train_step(camera)
    pipeline.runtime.wait_for_idle()
    assert pipeline.rasterizer.lens == 2
    after = pipeline.primitives.read()
    for name in after.dtype.names:
        assert np.isfinite(after[name][:200]).all(), name
    assert not np.array_equal(after["mean"][:200], before["mean"][:200])
