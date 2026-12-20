# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Mei's unified lens (#56), the lens of each picture of a two-lens 360° camera: the Python model against the
calibration's own projection (``engine.survey.insta360.Lens``), its inverse, and the training shader against both."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from engine.data import distortion as D
from engine.survey import insta360

# Two lenses with the shape of real factory calibrations: a level camera's (xi 1.5) and one whose radial terms are
# large (xi 1.95). Pixels of the calibrated square picture.
LENSES = {
    "level": dict(focal=(3750.5, 3750.4), centre=(2624.2, 2612.2), side=5248.0, xi=1.504,
                  radial=(-0.0531, 0.1899, -0.5290), tangential=(-1.67e-4, 5.34e-4, 0.0, 0.0)),
    "wide": dict(focal=(4613.0, 4612.6), centre=(2877.9, 2888.8), side=5760.0, xi=1.948,
                 radial=(0.4018, 1.1887, -3.7675), tangential=(-1.763e-3, 6.63e-4, 0.0, 0.0)),
}


def _calibrated(name: str) -> insta360.Lens:
    return insta360.Lens(turn=np.eye(3), **LENSES[name])


def _params(lens: insta360.Lens, side: int) -> list[float]:
    """The MEI camera of a calibrated lens in a picture of ``side`` pixels (pixel corners at whole numbers)."""
    scale = side / lens.side
    return [lens.focal[0] * scale, lens.focal[1] * scale, (lens.centre[0] + 0.5) * scale,
            (lens.centre[1] + 0.5) * scale, lens.xi, *(*lens.radial, 0.0, 0.0)[:5], *lens.tangential[:2]]


def _directions(theta_max: float, rings: int = 60, spokes: int = 72) -> np.ndarray:
    t, p = np.meshgrid(np.linspace(0, theta_max, rings), np.linspace(0, 2 * math.pi, spokes, endpoint=False))
    return np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1).reshape(-1, 3)


@pytest.mark.parametrize("name", LENSES)
def test_the_mei_lens_projects_as_the_calibration_says(name) -> None:
    calibrated, side = _calibrated(name), 1920
    params = _params(calibrated, side)
    lens = D.mei_lens(params, side, side)
    assert math.radians(95) < lens.theta_max < math.radians(101)
    d = _directions(lens.theta_max) * np.random.default_rng(1).uniform(0.5, 9, (1, 1))
    m = D.mei_direction(d, lens.xi, lens.k, lens.p)
    u, v = calibrated.project(d, side)
    np.testing.assert_allclose(params[0] * m[:, 0] + params[2] - 0.5, u, atol=1e-9)
    np.testing.assert_allclose(params[1] * m[:, 1] + params[3] - 0.5, v, atol=1e-9)


@pytest.mark.parametrize("name", LENSES)
def test_the_mei_ray_is_the_inverse_of_the_projection(name) -> None:
    lens = D.mei_lens(_params(_calibrated(name), 1920), 1920, 1920)
    d = _directions(lens.theta_max)
    ray, ok = D.mei_ray(D.mei_direction(d, lens.xi, lens.k, lens.p), lens.xi, lens.k, lens.p)
    assert ok.all()
    np.testing.assert_allclose(ray, d, atol=1e-12)


def test_the_circle_of_a_mei_picture_is_what_it_sees() -> None:
    from engine.data.colmap import _projection_matrix
    from engine.data.dataset import Camera, simple_camera
    side = 240
    params = _params(_calibrated("level"), side)
    lens = D.lens_of("MEI", params, side, side)
    assert lens.model == "mei" and lens.xi == pytest.approx(1.504)
    base = simple_camera(side, side, eye=(0.0, 0.0, -3.0), target=(0.0, 0.0, 0.0))
    camera = Camera(base.view_matrix, _projection_matrix(*params[:4], side, side, 0.01, 100.0), (side, side), lens=lens)
    circle = D.image_circle(camera, side, side)
    assert circle is not None and circle[side // 2, side // 2] and not circle[0, 0] and not circle[-1, -1]
    radius = np.sqrt(circle.sum() / math.pi)
    assert abs(radius - side / 2) < 3


# GPU: the training shader's Mei lens.

SHADER = Path(__file__).parent / "shaders" / "lens_tests.slang"


def _gpu_lens(lens: D.Lens, n: int) -> tuple[np.ndarray, np.ndarray]:
    a = np.tile(np.float32([lens.k[0], lens.k[1], lens.k[2], lens.xi]), (n, 1))
    b = np.tile(np.float32([lens.k[3], lens.k[4], lens.p[0], lens.p[1]]), (n, 1))
    return a, b


@pytest.mark.gpu
@pytest.mark.parametrize("name", LENSES)
def test_the_shader_projects_the_mei_lens_as_the_calibration_says(gpu_device, name) -> None:
    import slangpy as spy
    module = spy.Module.load_from_file(gpu_device, str(SHADER))
    calibrated, side = _calibrated(name), 1920
    params = _params(calibrated, side)
    lens = D.mei_lens(params, side, side)
    rng = np.random.default_rng(3)
    d = _directions(lens.theta_max, 80, 96) * rng.uniform(0.3, 30, (1, 1))
    tensors = [spy.Tensor.from_numpy(gpu_device, x) for x in (d.astype(np.float32), *_gpu_lens(lens, len(d)))]
    m = module.meiProject(*tensors).to_numpy().astype(np.float64)
    u, v = calibrated.project(d.astype(np.float32).astype(np.float64), side)
    # Over the whole circle of a 1920-pixel picture of the lens, to float32's last bit or two of m (6e-8 of 0.6 is
    # 4e-5 px here): 1e-4 px for most, 2e-4 px at worst near the rim of the lens with the large radial terms.
    error = np.hypot(params[0] * m[:, 0] + params[2] - 0.5 - u, params[1] * m[:, 1] + params[3] - 0.5 - v)
    assert np.percentile(error, 90) < 1e-4 and error.max() < 3e-4


@pytest.mark.gpu
@pytest.mark.parametrize("name", LENSES)
def test_the_mei_jacobian_is_the_projections_derivative(gpu_device, name) -> None:
    import slangpy as spy
    module = spy.Module.load_from_file(gpu_device, str(SHADER))
    lens = D.mei_lens(_params(_calibrated(name), 1920), 1920, 1920)
    rng = np.random.default_rng(6)
    p = _directions(lens.theta_max, 12, 16) * rng.uniform(0.5, 5, (192, 1))
    tensors = [spy.Tensor.from_numpy(gpu_device, x) for x in (p.astype(np.float32), *_gpu_lens(lens, len(p)))]
    for row in range(2):
        jac = module.meiJacobianRow(*tensors, row).to_numpy()
        for axis in range(3):
            step = np.zeros(3)
            step[axis] = 1e-6
            fd = (D.mei_direction(p + step, lens.xi, lens.k, lens.p)
                  - D.mei_direction(p - step, lens.xi, lens.k, lens.p))[:, row] / 2e-6
            np.testing.assert_allclose(jac[:, axis], fd, rtol=2e-3, atol=2e-4)


def _mei_camera(side: int = 160):
    from engine.data.colmap import _projection_matrix
    from engine.data.dataset import Camera, simple_camera
    params = _params(_calibrated("level"), side)
    base = simple_camera(side, side, eye=(0.0, 0.0, -3.0), target=(0.0, 0.0, 0.0))
    return Camera(base.view_matrix, _projection_matrix(*params[:4], side, side, 0.01, 100.0), (side, side),
                  lens=D.lens_of("MEI", params, side, side)), params


@pytest.mark.gpu
def test_the_mei_camera_reads_back_as_python_packs_it(gpu_device) -> None:
    import slangpy as spy
    from engine.backend.render.camera_data import CAMERA_BYTES, LENS_MEI, pack_camera
    camera, _ = _mei_camera()
    packed = pack_camera(camera)
    assert packed[35:36].view(np.uint32)[0] == LENS_MEI and packed.nbytes == CAMERA_BYTES
    buffer = gpu_device.create_buffer(size=CAMERA_BYTES, usage=spy.BufferUsage.shader_resource)
    buffer.copy_from_numpy(packed.view(np.uint8))
    fields = gpu_device.create_buffer(size=CAMERA_BYTES, usage=spy.BufferUsage.unordered_access)
    kernel = gpu_device.create_compute_kernel(gpu_device.slang_session.load_program(str(SHADER), ["readCamera"]))
    kernel.dispatch(thread_count=[1, 1, 1], camera=buffer, fields=fields)
    assert fields.to_numpy().view(np.uint32).tolist() == packed.view(np.uint32).tolist()


@pytest.mark.gpu
def test_the_mei_camera_draws_splats_where_its_lens_sees_them(gpu_device) -> None:
    """Small splats beside and behind the lens's plane land on the pixel the calibration's projection gives."""
    from test_lens_render import _render
    camera, params = _mei_camera()
    view = np.asarray(camera.view_matrix, np.float64)
    eye = -view[:3, :3].T @ view[:3, 3]
    angles = np.radians([0.0, 50.0, 85.0, -95.0])
    local = np.column_stack([3 * np.sin(angles), 0.6 * np.sin(angles), 3 * np.cos(angles)])
    calibrated, side = _calibrated("level"), 160
    u, v = calibrated.project(local, side)
    pixels = np.column_stack([u, v]) + 0.5  # The calibration's pixel centres are whole numbers.
    n = len(angles)
    splats = dict(means=(eye + local @ view[:3, :3]).astype(np.float32),
                  log_scales=np.log(np.full((n, 3), 0.008, np.float32)),
                  rot_quats=np.tile(np.float32([[1, 0, 0, 0]]), (n, 1)), opacities=np.full(n, 0.9, np.float32),
                  color_logits=np.zeros((n, 3), np.float32))
    alpha = _render(gpu_device, camera, False, splats)[..., 3]
    ys, xs = np.mgrid[0:side, 0:side] + 0.5
    for pixel in pixels:
        near = np.hypot(xs - pixel[0], ys - pixel[1]) < 5
        assert alpha[near].sum() > 0.3, pixel
        centre = np.array([(xs * alpha)[near].sum(), (ys * alpha)[near].sum()]) / alpha[near].sum()
        np.testing.assert_allclose(centre, pixel, atol=0.35)


@pytest.mark.gpu
@pytest.mark.parametrize("fused", [False, True], ids=["split", "fused"])
def test_a_mei_camera_trains(gpu_device, fused) -> None:
    from _pipeline_testkit import TestPipeline
    from test_lens_render import _around
    camera, _ = _mei_camera()
    target = np.random.default_rng(4).uniform(0, 1, (160, 160, 3)).astype(np.float32)
    pipeline = TestPipeline(device=gpu_device, width=160, height=160, max_splats=256, fused_step=fused)
    pipeline.set_gaussians(**_around())
    before = pipeline.primitives.read()
    for _ in range(3):
        pipeline.targets.set_image(target)
        pipeline.train_step(camera)
    pipeline.runtime.wait_for_idle()
    assert pipeline.rasterizer.lens == 3
    after = pipeline.primitives.read()
    for name in after.dtype.names:
        assert np.isfinite(after[name][:200]).all(), name
    assert not np.array_equal(after["mean"][:200], before["mean"][:200])


@pytest.mark.gpu
@pytest.mark.parametrize("name", LENSES)
def test_the_shaders_mei_ray_is_the_pixels_direction(gpu_device, name) -> None:
    """For ray evaluation (#55 phase 3): the ray of each point of the picture, and a radius no direction passes."""
    import slangpy as spy
    module = spy.Module.load_from_file(gpu_device, str(SHADER))
    lens = D.mei_lens(_params(_calibrated(name), 1920), 1920, 1920)
    d = _directions(lens.theta_max, 60, 72)
    m = D.mei_direction(d, lens.xi, lens.k, lens.p)
    a, b = _gpu_lens(lens, len(d))
    ray = module.meiRay(*[spy.Tensor.from_numpy(gpu_device, x) for x in (m.astype(np.float32), a, b)]).to_numpy()
    assert np.linalg.norm(ray - d, axis=1).max() < 3e-6  # Radians: a thousandth of a pixel of a 1920-pixel picture.
    t, p = np.meshgrid(np.linspace(0.01, lens.theta_max, 40), np.linspace(0, 2 * math.pi, 180, endpoint=False))
    turned = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1)
    most = np.linalg.norm(D.mei_direction(turned, lens.xi, lens.k, lens.p), axis=-1).max(0)
    a, b = _gpu_lens(lens, 40)
    bound = module.meiRadius(spy.Tensor.from_numpy(gpu_device, t[0].astype(np.float32)), *[
        spy.Tensor.from_numpy(gpu_device, x) for x in (a, b)]).to_numpy()
    assert (bound >= most * (1 - 1e-5)).all() and (bound <= most * 1.01).all()
    assert (np.diff(bound) > 0).all()
