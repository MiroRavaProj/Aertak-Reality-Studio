"""Camera models of ``shaders/sfm/camera.slang`` against the float64 reference of
``engine.sfm.reference``, and the reference against finite differences."""
from __future__ import annotations

import numpy as np
import pytest

from engine.sfm import reference as ref
from engine.sfm.state import SceneState, world_rotation_jacobian

EXTRA = {
    "SIMPLE_PINHOLE": [],
    "PINHOLE": [],
    "SIMPLE_RADIAL": [-0.06],
    "RADIAL": [-0.08, 0.015],
    "OPENCV": [-0.1, 0.03, 8e-4, -6e-4],
    "FULL_OPENCV": [-0.1, 0.03, 8e-4, -6e-4, -0.004, 0.02, -0.003, 0.001],
    "OPENCV_FISHEYE": [-0.03, 0.004, -5e-4, 4e-5],
}
WIDTH, HEIGHT = 1200, 900


def make_params(name: str, rng) -> np.ndarray:
    info = ref.MODELS[name]
    rows = []
    for _ in range(2):
        f = rng.uniform(850, 1000, info.num_focal)
        c = [WIDTH / 2, HEIGHT / 2] + rng.normal(0, 15, 2)
        rows.append(np.concatenate([f, c, np.asarray(EXTRA[name]) * rng.uniform(0.7, 1.3)]))
    return np.array(rows)


def make_scene(name: str, seed: int, offset=(4.2e5, 5.07e6, 120.0)):
    """Downward-looking cameras over a rough ground, far from the world origin; observations
    are the projections inside the image plus pixel noise."""
    rng = np.random.default_rng(seed)
    params = make_params(name, rng)
    n_images, n_points = 12, 400
    offset = np.asarray(offset)
    down = np.diag([1.0, -1.0, -1.0])
    rotations = ref.so3_exp(rng.normal(0, 0.08, (n_images, 3))) @ down
    centres = offset + np.column_stack([rng.uniform(-30, 30, (n_images, 2)), rng.uniform(35, 50, n_images)])
    translations = -np.einsum("nij,nj->ni", rotations, centres)
    points = offset + np.column_stack([rng.uniform(-45, 45, (n_points, 2)), rng.normal(0, 3, n_points)])
    image_camera = rng.integers(0, 2, n_images)
    obs_image, obs_point = np.meshgrid(np.arange(n_images), np.arange(n_points), indexing="ij")
    obs_image, obs_point = obs_image.ravel(), obs_point.ravel()
    pixels, valid = ref.residuals(name, params, rotations, translations, points, image_camera, obs_image,
                                  obs_point, np.zeros((len(obs_image), 2)))
    camera = np.einsum("nij,nj->ni", rotations[obs_image], points[obs_point]) + translations[obs_image]
    radius = np.linalg.norm(camera[:, :2] / camera[:, 2:], axis=1)
    inside = valid & (radius < 0.75) & (pixels[:, 0] > 0) & (pixels[:, 0] < WIDTH) & (pixels[:, 1] > 0) \
        & (pixels[:, 1] < HEIGHT)
    obs_image, obs_point = obs_image[inside], obs_point[inside]
    obs_xy = (pixels[inside] + rng.normal(0, 1.0, (inside.sum(), 2))).astype(np.float32).astype(np.float64)
    behind = rng.choice(len(obs_image), 5, replace=False)
    scene = dict(params=params, image_camera=image_camera, rotations=rotations, translations=translations,
                 points=points, obs_image=obs_image, obs_point=obs_point, obs_xy=obs_xy)
    scene["points_behind"] = points.copy()
    scene["points_behind"][obs_point[behind]] = centres[obs_image[behind]] + [0, 0, 5]
    return scene


def gpu_state(device, name, scene, **kw):
    return SceneState(device, name, scene["params"], scene["image_camera"], scene["rotations"],
                      scene["translations"], scene["points"], scene["obs_image"], scene["obs_point"],
                      scene["obs_xy"], **kw)


def reference(name, scene, jacobians=False, points=None):
    return ref.residuals(name, scene["params"], scene["rotations"], scene["translations"],
                         scene["points"] if points is None else points, scene["image_camera"],
                         scene["obs_image"], scene["obs_point"], scene["obs_xy"], jacobians=jacobians)


def assert_pixels_close(residuals, expected, scene):
    """float32 ends at a few ulps of f m: the mean error stays under 1e-4 px, the largest under
    4e-7 f (2e-4 px at f = 500, 1.4e-3 px at f = 3500)."""
    error = np.abs(residuals - expected).max(1)
    assert error.mean() < 1e-4
    assert error.max() < 4e-7 * scene["params"][:, 0].max()


def relative(a, b):
    """Largest difference per observation row over the row's largest reference entry."""
    scale = np.abs(b).max(axis=-1, keepdims=True) + 1e-12
    return float((np.abs(a - b) / scale).max())


MODEL_NAMES = list(EXTRA)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_reference_jacobians_match_finite_differences(name):
    scene = make_scene(name, 1, offset=(20.0, -10.0, 5.0))
    keep = slice(0, 60)
    for key in ("obs_image", "obs_point", "obs_xy"):
        scene[key] = scene[key][keep]
    _, valid, j_camera, j_point = reference(name, scene, jacobians=True)
    assert valid.all()
    h = 1e-6

    def residual(**changes):
        s = {**scene, **changes}
        return reference(name, s)[0]

    numeric = np.zeros_like(j_camera)
    for k in range(3):
        w = np.zeros(3)
        w[k] = h
        plus = residual(rotations=ref.so3_exp(np.tile(w, (12, 1))) @ scene["rotations"])
        minus = residual(rotations=ref.so3_exp(np.tile(-w, (12, 1))) @ scene["rotations"])
        numeric[:, :, k] = (plus - minus) / (2 * h)
        t = scene["translations"].copy()
        t[:, k] += h * 1e3
        plus = residual(translations=t)
        t[:, k] -= 2 * h * 1e3
        numeric[:, :, 3 + k] = (plus - residual(translations=t)) / (2 * h * 1e3)
    for k in range(ref.MODELS[name].num_params):
        p = scene["params"].copy()
        step = h * max(1.0, abs(p[0, k]))
        p[:, k] += step
        plus = residual(params=p)
        p[:, k] -= 2 * step
        numeric[:, :, 6 + k] = (plus - residual(params=p)) / (2 * step)
    numeric_point = np.zeros_like(j_point)
    for k in range(3):
        x = scene["points"].copy()
        x[:, k] += h * 1e3
        plus = residual(points=x)
        x[:, k] -= 2 * h * 1e3
        numeric_point[:, :, k] = (plus - residual(points=x)) / (2 * h * 1e3)
    assert relative(numeric, j_camera) < 1e-5
    assert relative(numeric_point, j_point) < 1e-5


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_residuals_match_reference(gpu_device, name):
    scene = make_scene(name, 2)
    state = gpu_state(gpu_device, name, scene)
    residuals, valid = state.residuals()
    expected, expected_valid = reference(name, scene)
    assert len(residuals) > 1000
    assert (valid == expected_valid).all() and valid.all()
    assert_pixels_close(residuals, expected, scene)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_jacobians_match_reference(gpu_device, name):
    scene = make_scene(name, 3)
    state = gpu_state(gpu_device, name, scene)
    residuals, valid, j_camera, j_point = state.jacobians()
    expected, expected_valid, e_camera, e_point = reference(name, scene, jacobians=True)
    assert (valid == expected_valid).all()
    assert_pixels_close(residuals, expected, scene)
    rotations = scene["rotations"][scene["obs_image"]]
    j_world = world_rotation_jacobian(j_camera.astype(np.float64), rotations, state.origin)
    assert relative(j_world, e_camera) < 1e-4
    assert relative(j_point, e_point) < 1e-4
    local = world_rotation_jacobian(e_camera, rotations, -state.origin)
    assert relative(j_camera, local) < 1e-4


def test_points_behind_cameras_are_invalid_with_zero_rows(gpu_device):
    name = "OPENCV"
    scene = make_scene(name, 4)
    scene["points_original"], scene["points"] = scene["points"], scene["points_behind"]
    state = gpu_state(gpu_device, name, scene)
    residuals, valid, j_camera, j_point = state.jacobians()
    expected, expected_valid = reference(name, scene)
    assert (~valid).sum() >= 5 and (valid == expected_valid).all()
    assert not residuals[~valid].any() and not j_camera[~valid].any() and not j_point[~valid].any()
    kept = (scene["points"] == scene["points_original"]).all(1)[scene["obs_point"]]
    assert_pixels_close(residuals[kept], expected[kept], scene)


def test_world_origin_keeps_precision(gpu_device):
    """Points and centres millions of units from the GPU origin keep their differences."""
    name = "OPENCV"
    scene = make_scene(name, 5)
    state = gpu_state(gpu_device, name, scene, origin=np.zeros(3))
    residuals, _ = state.residuals()
    assert_pixels_close(residuals, reference(name, scene)[0], scene)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_project_and_unproject(gpu_device, name):
    rng = np.random.default_rng(6)
    scene = make_scene(name, 6)
    params = scene["params"]
    state = gpu_state(gpu_device, name, scene)
    n = 2000
    normalized = rng.uniform(-0.55, 0.55, (n, 2))
    depth = rng.uniform(5, 60, n)
    points = np.column_stack([normalized * depth[:, None], depth])
    cameras = rng.integers(0, 2, n)
    pixels, valid, d_point, d_params = state.project(points, cameras)
    e_pixels, e_valid, e_point, e_params = ref.project(name, params[cameras], points)
    assert valid.all() and e_valid.all()
    assert np.abs(pixels - e_pixels).max() < 1e-3
    assert relative(d_point, e_point) < 1e-4
    assert relative(d_params, e_params) < 1e-4
    back, ok = state.unproject(e_pixels, cameras)
    e_back, e_ok = ref.undistort(name, params[cameras], e_pixels)
    assert ok.all() and e_ok.all()
    assert np.abs(e_back - normalized).max() < 1e-9
    assert np.abs(back - normalized).max() < 2e-6
