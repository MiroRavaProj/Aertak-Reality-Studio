# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Ray-evaluated splats for wide fisheye lenses (#55 phase 3).

A fisheye wider than ``RasterConfig.ray_lens_fov`` draws each splat by its Mahalanobis distance to every
pixel's ray (``primitives/gaussian/ray.slang``) instead of a projected 2D ellipse. These tests hold the shader
maths to a float64 reference (pixel rays, the distance along the half-line, a whole image), its gradients to
finite differences (alone and through the training pipeline), the silhouette-disc tile bound to every pixel a
splat draws, and the other kernels to what they drew before.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import slangpy as spy

from _pipeline_testkit import TestPipeline
from engine.backend.render.camera_data import LENS_FISHEYE, LENS_FISHEYE_RAY, lens_kind
from engine.backend.render.pipeline import TrainingPipeline
from engine.config.config import LossConfig, RasterConfig
from engine.data.colmap import _projection_matrix
from engine.data.dataset import Camera, simple_camera
from engine.data.distortion import fisheye_lens, fisheye_theta, fisheye_theta_d

pytestmark = pytest.mark.gpu

SHADER = Path(__file__).parent / "shaders" / "ray_tests.slang"
W, H = 128, 96
K = (0.02, -0.008, 0.001, -0.0002)
RAYS = RasterConfig(cluster_cull=False, ray_lens_fov=0.0)
KERNEL_SIZE = RasterConfig.kernel_size
SH_C0 = 0.28209479177387814


def _module(device) -> spy.Module:
    return spy.Module.load_from_file(device, str(SHADER))


def _fisheye(theta_max_deg: float = 100.0, focal: float = 28.0, k=K, eye=(0.0, 0.0, -3.0),
             target=(0.0, 0.0, 0.0)) -> Camera:
    base = simple_camera(W, H, eye=eye, target=target)
    proj = _projection_matrix(focal, focal, W / 2 + 0.3, H / 2 - 0.2, W, H, 0.01, 100.0)
    return Camera(base.view_matrix, proj, (W, H),
                  lens=fisheye_lens([focal, focal, W / 2 + 0.3, H / 2 - 0.2, *k], W, H, np.radians(theta_max_deg)))


# ---- float64 reference ----

def _pixel_rays(camera: Camera) -> np.ndarray:
    """(H, W, 3) unit rays of the pixel centres in camera space; pixels past theta_max get its ray."""
    p = np.asarray(camera.proj_matrix, np.float64)
    ys, xs = np.mgrid[0:H, 0:W] + 0.5
    m = np.stack([((2 * xs / W - 1) - p[0, 2]) / p[0, 0], ((2 * ys / H - 1) - p[1, 2]) / p[1, 1]], -1)
    r = np.linalg.norm(m, axis=-1)
    k = camera.lens.k[:4]
    theta_d = np.minimum(r, fisheye_theta_d(camera.lens.theta_max, k))
    theta, _ = fisheye_theta(theta_d, k, camera.lens.theta_max)
    scale = np.sin(theta) / np.maximum(r, 1e-300)
    return np.concatenate([m * scale[..., None], np.cos(theta)[..., None]], -1)


def _inside(camera: Camera) -> np.ndarray:
    """(H, W) pixels inside the image circle: the only ones training compares (frontend.app)."""
    rays = _pixel_rays(camera)
    return np.arccos(np.clip(rays[..., 2], -1, 1)) < camera.lens.theta_max - 1e-4


def _rotation(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _focal(camera: Camera) -> float:
    p = np.asarray(camera.proj_matrix, np.float64)
    return 0.25 * (abs(p[0, 0]) * W + abs(p[1, 1]) * H)


def _record(camera: Camera, mean, log_scale, quat, kernel_size=KERNEL_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """The splat's ray record as ray.slang makes it: camera-space mean and covariance, scaled, dilated."""
    view = np.asarray(camera.view_matrix, np.float64)
    mu = view[:3, :3] @ np.asarray(mean, np.float64) + view[:3, 3]
    scale = np.exp(np.asarray(log_scale, np.float64))
    lam = _focal(camera) / max(np.linalg.norm(mu), scale.max())
    rc = view[:3, :3] @ _rotation(np.asarray(quat, np.float64))
    sigma = rc @ np.diag((lam * scale) ** 2) @ rc.T + kernel_size * np.eye(3)
    return lam * mu, sigma


def _ray_d2(mu: np.ndarray, sigma: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Squared Mahalanobis distance of the half-lines t d, t >= 0, from the splat (mu, sigma)."""
    gi = np.linalg.inv(sigma)
    gd = d @ gi
    t = np.maximum(0.0, (gd @ mu) / np.einsum("...i,...i->...", gd, d))
    r = t[..., None] * d - mu
    return np.einsum("...i,ij,...j->...", r, gi, r)


def _reference_image(camera: Camera, splats: dict, z_near: float = 0.01) -> np.ndarray:
    """Front-to-back blend of every splat along every pixel's ray, as forward.slang does it."""
    rays = _pixel_rays(camera)
    view = np.asarray(camera.view_matrix, np.float64)
    n = len(splats["means"])
    mu_c = splats["means"].astype(np.float64) @ view[:3, :3].T + view[:3, 3]
    order = np.argsort(np.linalg.norm(mu_c, axis=1), kind="stable")
    alphas, colours = [], []
    for i in order:
        theta = np.arctan2(np.hypot(*mu_c[i, :2]), mu_c[i, 2])
        if np.linalg.norm(mu_c[i]) < z_near or theta > camera.lens.theta_max:
            continue
        mu, sigma = _record(camera, splats["means"][i], splats["log_scales"][i], splats["rot_quats"][i])
        amplitude = float(np.clip(splats["opacities"][i], 1e-5, 1 - 1e-5))
        alphas.append(np.minimum(amplitude * np.exp(-0.5 * _ray_d2(mu, sigma, rays)), 0.99))
        colours.append(0.5 + SH_C0 * splats["color_logits"][i].astype(np.float64))
    colour = np.zeros((H, W, 3))
    transmittance = np.ones((H, W))
    for alpha, c in zip(alphas, colours):
        live = (alpha >= 1 / 255) & (transmittance >= 1e-4)
        a = np.where(live, alpha, 0.0)
        colour += (a * transmittance)[..., None] * c
        transmittance *= 1 - a
    del n
    return np.concatenate([colour, (1 - transmittance)[..., None]], -1)


def _around(n: int = 60, seed: int = 3, spread=(0.8, 3.0), scales=(0.04, 0.25)) -> dict:
    """Splats all around the camera at (0, 0, -3), anisotropic and turned, beside and behind it too."""
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    means = d / np.linalg.norm(d, axis=1, keepdims=True) * rng.uniform(*spread, (n, 1)) + [0, 0, -3]
    q = rng.normal(size=(n, 4))
    return dict(means=means.astype(np.float32),
                log_scales=np.log(rng.uniform(*scales, (n, 3))).astype(np.float32),
                rot_quats=(q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32),
                opacities=rng.uniform(0.3, 0.9, n).astype(np.float32),
                color_logits=rng.normal(0, 1, (n, 3)).astype(np.float32))


def _render(device, camera: Camera, splats: dict, config: RasterConfig = RAYS) -> tuple[np.ndarray, TrainingPipeline]:
    pipeline = TrainingPipeline(device=device, width=W, height=H, max_splats=256, viewer_only=True,
                                raster_config=config)
    pipeline.set_gaussians(**splats)
    pipeline.render(camera)
    return pipeline.read_output_image(), pipeline


# ---- the maths ----

def test_lens_kind_takes_rays_past_the_field_of_view() -> None:
    camera = _fisheye(100.0)
    assert lens_kind(camera) == LENS_FISHEYE
    assert lens_kind(camera, ray_fov=199.0) == LENS_FISHEYE_RAY
    assert lens_kind(camera, ray_fov=201.0) == LENS_FISHEYE
    pinhole = simple_camera(W, H, eye=(0, 0, -3), target=(0, 0, 0))
    assert lens_kind(pinhole, ray_fov=0.0) == 0


def test_pixel_rays_invert_the_fisheye(gpu_device) -> None:
    module = _module(gpu_device)
    camera = _fisheye(100.0)
    p = np.asarray(camera.proj_matrix, np.float32)
    ndc = spy.float4(float(p[0, 0]), float(p[1, 1]), float(p[0, 2]), float(p[1, 2]))
    size = spy.float2(W, H)
    rng = np.random.default_rng(1)
    pixels = np.column_stack([rng.uniform(0, W, 400), rng.uniform(0, H, 400)]).astype(np.float32)
    got = module.pixelRay(spy.Tensor.from_numpy(gpu_device, pixels), spy.float4(*K), float(camera.lens.theta_max),
                          ndc, size).to_numpy()
    want = _pixel_rays(camera)
    ys, xs = np.mgrid[0:H, 0:W]
    # Pixel centres through the grid; random pixels through the projection back to themselves.
    grid = module.pixelRay(spy.Tensor.from_numpy(gpu_device, np.stack([xs + 0.5, ys + 0.5], -1).astype(np.float32)),
                           spy.float4(*K), float(camera.lens.theta_max), ndc, size).to_numpy()
    np.testing.assert_allclose(grid, want, atol=2e-6)
    np.testing.assert_allclose(np.linalg.norm(got, axis=-1), 1.0, atol=1e-6)
    inside = np.arccos(np.clip(got[:, 2], -1, 1)) < camera.lens.theta_max - 1e-3
    back = module.pixelOfRay(spy.Tensor.from_numpy(gpu_device, got.astype(np.float32)), spy.float4(*K),
                             float(camera.lens.theta_max), ndc, size).to_numpy()
    np.testing.assert_allclose(back[inside], pixels[inside], atol=2e-3)


def test_the_ray_distance_matches_the_half_line_reference(gpu_device) -> None:
    module = _module(gpu_device)
    rng = np.random.default_rng(2)
    n = 2000
    mean = rng.normal(size=(n, 3)) * 40
    a = rng.normal(size=(n, 3, 3))
    sigma = np.einsum("nij,nkj->nik", a, a) * rng.uniform(1, 400, (n, 1, 1)) + 0.3 * np.eye(3)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    # Some rays straight at the mean, and some cameras inside the splat.
    d[:200] = mean[:200] / np.linalg.norm(mean[:200], axis=1, keepdims=True)
    mean[200:300] *= 0.01
    want = np.array([_ray_d2(mean[i], sigma[i], d[i]) for i in range(n)])
    f = lambda x: spy.Tensor.from_numpy(gpu_device, np.ascontiguousarray(x, np.float32))  # noqa: E731
    got = module.rayDistance(f(mean), f(sigma[:, [0, 1, 2], [0, 1, 2]]), f(sigma[:, [0, 0, 1], [1, 2, 2]]),
                             f(d)).to_numpy()
    near = want < 50
    np.testing.assert_allclose(got[near], want[near], rtol=2e-3, atol=2e-3)
    assert (got[~near] > 45).all()


def test_ray_alpha_gradients_match_finite_differences(gpu_device) -> None:
    module = _module(gpu_device)
    rng = np.random.default_rng(4)
    n = 64
    mean = rng.normal(size=(n, 3)) * 0.4 + [0, 0, 2.5]
    mean[:16, 2] *= -1          # beside and behind the camera's plane: the fisheye's rays reach them
    mean[:16, 0] += 1.5
    log_scale = np.log(rng.uniform(0.05, 0.4, (n, 3)))
    rot = rng.normal(size=(n, 4))
    rot /= np.linalg.norm(rot, axis=1, keepdims=True)
    to_mean = mean / np.linalg.norm(mean, axis=1, keepdims=True)
    d = to_mean + rng.normal(size=(n, 3)) * 0.05     # rays through the splats, not at their centres
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    f = lambda x: spy.Tensor.from_numpy(gpu_device, np.ascontiguousarray(x, np.float32))  # noqa: E731
    camera_focal = 50.0

    def alpha(m, s, q):
        scale = np.exp(s)
        lam = camera_focal / max(np.linalg.norm(m), scale.max())
        r = _rotation(q)
        sigma = r @ np.diag((lam * scale) ** 2) @ r.T + KERNEL_SIZE * np.eye(3)
        return 0.8 * np.exp(-0.5 * _ray_d2(lam * m, sigma, d_i))

    got = np.concatenate([module.rayAlphaGradMean(f(mean), f(log_scale), f(rot), f(d)).to_numpy(),
                          module.rayAlphaGradLogScale(f(mean), f(log_scale), f(rot), f(d)).to_numpy(),
                          module.rayAlphaGradRot(f(mean), f(log_scale), f(rot), f(d)).to_numpy()], axis=1)
    values = module.rayAlphaValue(f(mean), f(log_scale), f(rot), f(d)).to_numpy()
    eps = 1e-5
    checked = 0
    for i in range(n):
        d_i = d[i]
        params = [mean[i].copy(), log_scale[i].copy(), rot[i].copy()]
        np.testing.assert_allclose(values[i], alpha(*params), rtol=1e-4, atol=1e-6)
        if values[i] < 1e-3:
            continue
        fd = []
        for block in range(3):
            for axis in range(len(params[block])):
                plus = [p.copy() for p in params]
                minus = [p.copy() for p in params]
                plus[block][axis] += eps
                minus[block][axis] -= eps
                fd.append((alpha(*plus) - alpha(*minus)) / (2 * eps))
        np.testing.assert_allclose(got[i], fd, rtol=0.02, atol=2e-3 * max(1.0, np.abs(fd).max()))
        checked += 1
    assert checked > n // 2


# ---- the pipeline ----

def test_the_render_matches_the_ray_reference(gpu_device) -> None:
    camera = _fisheye(100.0)
    splats = _around()
    image, pipeline = _render(gpu_device, camera, splats)
    assert pipeline.rasterizer.lens == LENS_FISHEYE_RAY
    want = _reference_image(camera, splats)
    assert want[..., 3].max() > 0.5
    # Outside the image circle every pixel gets the rim's ray, and only splats whose tiles reach it draw there.
    err = np.abs(image - want)[_inside(camera)]
    assert np.percentile(err, 99.9) < 2e-3, np.percentile(err, 99.9)
    assert err.max() < 2e-2, err.max()


@pytest.mark.parametrize("theta_max", [80.0, 100.0, 125.0])
def test_the_tile_bound_holds_every_pixel_a_splat_draws(gpu_device, theta_max) -> None:
    """The bound blend_data carries (centre and conic at SplatTiles' cut-off) holds every pixel of the image
    circle where the splat's alpha reaches 1/255, for large, near, thin and wrapping splats, and for pixels
    past the axis."""
    camera = _fisheye(theta_max)
    splats = _around(n=120, seed=int(theta_max), spread=(0.35, 3.0), scales=(0.01, 0.6))
    splats["log_scales"][:20, 0] = np.log(1.5)      # long splats that wrap around the lens
    splats["log_scales"][20:30] = np.log(0.002)     # tiny ones
    _, pipeline = _render(gpu_device, camera, splats)
    pipeline.runtime.wait_for_idle()
    blend = pipeline.buffers.raster.blend_data.storage.to_numpy().view(np.float32).reshape(-1, 10)
    tiles = pipeline.buffers.raster.tile_count_per_gaussian.storage.to_numpy().view(np.uint32)
    rays = _pixel_rays(camera)
    inside = _inside(camera)
    ys, xs = np.mgrid[0:H, 0:W] + 0.5
    view = np.asarray(camera.view_matrix, np.float64)
    drawn = 0
    for i in range(len(splats["means"])):
        mu_c = view[:3, :3] @ splats["means"][i] + view[:3, 3]
        if np.arctan2(np.hypot(*mu_c[:2]), mu_c[2]) > camera.lens.theta_max:
            continue
        mu, sigma = _record(camera, splats["means"][i], splats["log_scales"][i], splats["rot_quats"][i])
        amplitude = float(splats["opacities"][i])
        reach = inside & (amplitude * np.exp(-0.5 * _ray_d2(mu, sigma, rays)) >= 1 / 255 * 1.01)
        if not reach.any():
            continue
        drawn += 1
        assert tiles[i] > 0, i
        centre, conic = blend[i, 0:2], blend[i, 2:5]
        q = 2 * np.log(255 * amplitude)
        dx, dy = xs[reach] - centre[0], ys[reach] - centre[1]
        m = conic[0] * dx * dx + 2 * conic[1] * dx * dy + conic[2] * dy * dy
        # Tiles are whole: a pixel just outside the ellipse but inside one of its tiles still draws.
        assert (m <= q * 1.001 + 1e-3).all(), (i, float(m.max() / q))
    assert drawn > 40


def test_narrow_fisheye_rays_agree_with_the_projected_splats(gpu_device) -> None:
    """Small splats in a fisheye: ray evaluation and EWA draw nearly the same picture."""
    camera = _fisheye(60.0, focal=60.0)
    rng = np.random.default_rng(5)
    n = 80
    means = np.column_stack([rng.uniform(-1, 1, n), rng.uniform(-0.8, 0.8, n), rng.uniform(-0.5, 0.5, n)])
    splats = dict(means=means.astype(np.float32), log_scales=np.log(rng.uniform(0.02, 0.06, (n, 3))).astype(np.float32),
                  rot_quats=np.tile(np.float32([[1, 0, 0, 0]]), (n, 1)), opacities=rng.uniform(0.4, 0.9, n).astype(np.float32),
                  color_logits=rng.normal(0, 1, (n, 3)).astype(np.float32))
    rays, _ = _render(gpu_device, camera, splats)
    ewa, pipeline = _render(gpu_device, camera, splats, RasterConfig(cluster_cull=False))
    assert pipeline.rasterizer.lens == LENS_FISHEYE
    psnr = 10 * np.log10(1 / np.mean((rays - ewa) ** 2))
    assert psnr > 32, psnr


def test_without_rays_the_fisheye_and_the_pinhole_draw_as_before(gpu_device) -> None:
    """ray_lens_fov past the lens keeps the EWA kernels; a pinhole camera never draws rays."""
    camera = _fisheye(100.0)
    splats = _around()
    default, pipeline = _render(gpu_device, camera, splats, RasterConfig(cluster_cull=False))
    assert pipeline.rasterizer.lens == LENS_FISHEYE
    assert pipeline.buffers.raster.ray_splats is None
    wide, _ = _render(gpu_device, camera, splats, RasterConfig(cluster_cull=False, ray_lens_fov=201.0))
    np.testing.assert_array_equal(default, wide)
    pinhole = simple_camera(W, H, eye=(0.0, 0.0, -3.0), target=(0.0, 0.0, 0.0))
    before, _ = _render(gpu_device, pinhole, splats, RasterConfig(cluster_cull=False))
    after, pipeline = _render(gpu_device, pinhole, splats, RAYS)
    assert pipeline.rasterizer.lens == 0
    assert pipeline.buffers.raster.ray_splats is None
    np.testing.assert_array_equal(before, after)


def test_ray_gradients_through_the_pipeline_match_finite_differences(gpu_device) -> None:
    from test_gradients import finite_difference_mismatches

    # The image circle holds the whole frame: outside it the loss would see pixels that only the rim's ray draws.
    camera = _fisheye(100.0, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0))
    w = h = 24
    f = 10.5
    camera = Camera(camera.view_matrix, _projection_matrix(f, f, w / 2, h / 2, w, h, 0.01, 100.0), (w, h),
                    lens=fisheye_lens([f, f, w / 2, h / 2, *K], w, h, np.radians(100)))
    pipeline = TestPipeline(device=gpu_device, width=w, height=h, max_splats=16, raster_config=RAYS,
                            loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0))
    pipeline.targets.set_image(np.ones((h, w, 3), np.float32))
    scene = dict(
        # Off the axis, so that no gradient is zero by symmetry; the last splat is behind the lens's plane.
        means=np.array([[0.25, -0.3, 3.0], [1.2, 0.3, 1.0], [-1.5, -0.2, -0.3]], np.float32),
        log_scales=np.log(np.array([[0.4, 0.3, 0.35], [0.3, 0.2, 0.25], [0.3, 0.35, 0.25]], np.float32)),
        rot_quats=np.array([[1, 0, 0, 0], [0.9659, 0, 0.2588, 0], [0.9239, 0, 0, 0.3827]], np.float32),
        opacities=np.array([0.8, 0.6, 0.7], np.float32),
        color_logits=np.array([[1.5, -1.5, -1.5], [-1.5, 1.5, -1.5], [-1.5, -1.5, 1.5]], np.float32))
    # The pinhole test's step. A wider one moves pixels of the near splat across its 1/255 cut-off, a true
    # step of the drawn image (the float64 reference steps there too), not a gradient error.
    mismatches = finite_difference_mismatches(pipeline, camera, scene)
    assert pipeline.rasterizer.lens == LENS_FISHEYE_RAY
    assert not mismatches, "\n".join(mismatches)


def test_the_depth_render_draws_rays_too(gpu_device) -> None:
    """forward_depth.slang with rays: the colour of the plain render, and an opaque splat's range as depth."""
    camera = _fisheye(100.0, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0))
    splats = _around()
    splats["means"] = splats["means"] - np.float32([0, 0, -3])
    splats["opacities"][0] = 0.99999
    splats["log_scales"][0] = np.log(0.3)
    splats["means"][0] = 0.8 * np.float32([np.sin(np.radians(70)), 0.0, np.cos(np.radians(70))])
    plain, pipeline = _render(gpu_device, camera, splats)
    pipeline.rasterizer.depth = True
    try:
        pipeline.rasterize(camera)
        pipeline.runtime.wait_for_idle()
        rgba = pipeline.read_output_image()
        expected, median = pipeline.read_depth_image()
    finally:
        pipeline.rasterizer.depth = False
    # The depth kernel is compiled on its own: the same picture to the last bits of fp32 (test_depth_render).
    assert np.abs(plain - rgba).max() <= 2.4e-7 and np.array_equal(plain[..., 3], rgba[..., 3])
    rays = _pixel_rays(camera)
    direction = np.asarray(camera.view_matrix, np.float64)[:3, :3] @ (splats["means"][0] / 0.8)
    toward = np.unravel_index(np.argmax(rays @ direction), rays.shape[:2])
    assert rgba[toward][3] > 0.9
    # A splat's depth is its centre's range, not z, as for the projected fisheye (lensDepth); the faint splats
    # in front of it pull the expected depth a little nearer.
    assert median[toward] == pytest.approx(0.8, abs=1e-4)
    assert 0.6 < expected[toward] <= 0.8 + 1e-4


def test_removal_cost_through_rays_matches_rendering_without_each_splat(gpu_device) -> None:
    from engine.backend.compute.fixed_point import FIXED_POINT_INT64, fixed_point_format

    camera = _fisheye(100.0, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0))
    pipeline = TestPipeline(device=gpu_device, width=W, height=H, max_splats=16, raster_config=RAYS)
    scene = dict(means=np.float32([[0.3, 0.1, 2.0], [0.5, 0.0, 3.0], [0.0, 0.0, -50.0]]),
                 log_scales=np.log(np.float32([[0.3, 0.4, 0.3], [0.5, 0.3, 0.4], [1, 1, 1]])),
                 rot_quats=np.tile(np.float32([1, 0, 0, 0]), (3, 1)), opacities=np.float32([0.65, 0.4, 0.9]),
                 color_logits=np.float32([[1, -1, 0], [0, 1, -1], [1, 1, 1]]))

    def render(keep):
        pipeline.set_primitive_from_numpy(**{k: v[keep] for k, v in scene.items()})
        pipeline.render(camera)
        return pipeline.read_output_image()[..., :3].astype(np.float64)

    omissions = [render([1, 2]), render([0, 2])]
    image = render([0, 1, 2])
    assert pipeline.rasterizer.lens == LENS_FISHEYE_RAY
    expected = [np.sum((image - omitted) ** 2) for omitted in omissions]
    pipeline.densify_stats.clear()
    for phase in range(16):
        pipeline.removal_pruner.record(phase, 1.0)
    fmt = fixed_point_format(pipeline.slang_session)
    scores = pipeline.buffers.densification.blend_weight.storage.to_numpy().view(fmt.dtype).reshape(-1)[:3]
    np.testing.assert_allclose(scores / fmt.removal_cost_scale, [*expected, 0], atol=1e-5,
                               rtol=2e-4 if fmt is FIXED_POINT_INT64 else 1e-2)


@pytest.mark.parametrize("fused", [False, True], ids=["split", "fused"])
def test_a_wide_fisheye_trains_with_rays(gpu_device, fused) -> None:
    camera = _fisheye(100.0)
    target = np.random.default_rng(4).uniform(0, 1, (H, W, 3)).astype(np.float32)
    pipeline = TestPipeline(device=gpu_device, width=W, height=H, max_splats=256, fused_step=fused,
                            raster_config=RAYS)
    pipeline.set_gaussians(**_around())
    before = pipeline.primitives.read()
    for _ in range(3):
        pipeline.targets.set_image(target)
        pipeline.train_step(camera)
    pipeline.runtime.wait_for_idle()
    assert pipeline.rasterizer.lens == LENS_FISHEYE_RAY
    after = pipeline.primitives.read()
    for name in after.dtype.names:
        assert np.isfinite(after[name][:60]).all(), name
    assert not np.array_equal(after["mean"][:60], before["mean"][:60])
    assert not np.array_equal(after["log_scale"][:60], before["log_scale"][:60])
