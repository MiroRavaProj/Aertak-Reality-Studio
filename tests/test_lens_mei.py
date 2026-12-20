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
    # Over the whole circle, to a ten-thousandth of a pixel of a 1920-pixel picture of the lens.
    assert np.abs(params[0] * m[:, 0] + params[2] - 0.5 - u).max() < 1e-4 * 2
    assert np.abs(params[1] * m[:, 1] + params[3] - 0.5 - v).max() < 1e-4 * 2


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
