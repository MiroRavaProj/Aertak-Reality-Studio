# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Cameras that keep their lens (#54): read from COLMAP, packed for the shaders, kept by the survey."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from engine.backend.render.camera_data import CAMERA_BYTES, CAMERA_FLOATS, LENS_OPENCV, pack_camera
from engine.data.colmap import _parse_cameras_bin, load_colmap
from engine.data.dataset import Camera
from engine.data.distortion import lens_of, trust_radius2
from engine.sfm import reference as ref

cv2 = pytest.importorskip("cv2")

DRONE = [2400.0, 2400.0, 2000.0, 1500.0, -0.12, 0.05, 0.001, -0.0005]   # OPENCV at 4000 x 3000


def test_the_layout_is_192_bytes() -> None:
    assert CAMERA_FLOATS == 48 and CAMERA_BYTES == 192


def test_a_pinhole_packs_as_before_with_zero_lens_fields() -> None:
    camera = Camera(np.eye(4, dtype=np.float32), np.arange(16, dtype=np.float32).reshape(4, 4), (64, 48))
    data = pack_camera(camera, 0.5)
    assert list(data[32:35]) == [64.0, 48.0, 0.5]
    assert data[35:36].view(np.uint32)[0] == 0
    assert not data[36:].any()


def test_a_lens_packs_its_coefficients_trust_radius_and_field() -> None:
    lens = lens_of("FULL_OPENCV", [*DRONE, 0.01, 0.002, 0.003, 0.004], 4000, 3000)
    camera = Camera(np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32), (1600, 1200), lens=lens)
    data = pack_camera(camera)
    assert data[35:36].view(np.uint32)[0] == LENS_OPENCV
    np.testing.assert_allclose(data[36:40], [-0.12, 0.05, 0.01, lens.r2_max], rtol=1e-6)
    np.testing.assert_allclose(data[40:44], [0.002, 0.003, 0.004, 0.0], rtol=1e-6)
    np.testing.assert_allclose(data[44:48], [0.001, -0.0005, *lens.half_extent], rtol=1e-6)


@pytest.mark.parametrize("k1", [-0.3, -0.15, -0.05])
def test_the_trust_radius_is_where_a_barrel_lens_folds(k1) -> None:
    # r (1 + k1 r^2) stops growing at 1 + 3 k1 r^2 = 0.
    assert trust_radius2([k1, 0, 0, 0, 0, 0, 0, 0]) == pytest.approx(1 / (-3 * k1), rel=1e-6)


def test_a_lens_that_never_folds_is_trusted_to_the_largest_radius() -> None:
    assert trust_radius2([0.05, 0.0, 0, 0, 0, 0, 0, 0]) == pytest.approx(16.0)


def test_the_field_encloses_the_photo_undistorted() -> None:
    w, h = 4000, 3000
    lens = lens_of("OPENCV", DRONE, w, h)
    fx, fy, cx, cy = DRONE[:4]
    t = np.linspace(0, 1, 2001)
    border = np.concatenate([np.column_stack([t * w, np.zeros_like(t)]), np.column_stack([t * w, np.full_like(t, h)]),
                             np.column_stack([np.zeros_like(t), t * h]), np.column_stack([np.full_like(t, w), t * h])])
    undistorted, ok = ref.undistort("OPENCV", np.repeat(np.asarray(DRONE)[None], len(border), 0), border)
    assert ok.all()
    # Undistorted then distorted again: the border's own pixels.
    np.testing.assert_allclose(lens.distort(undistorted) * [fx, fy] + [cx, cy], border, atol=1e-6)
    dense = np.abs(undistorted).max(0)
    assert lens.half_extent == pytest.approx(tuple(dense), rel=1e-3)
    # Barrel distortion: the photo sees more than the pinhole of the same focal length.
    assert lens.half_extent[0] > cx / fx and lens.half_extent[1] > cy / fy


def test_a_lens_with_no_coefficients_is_a_pinhole() -> None:
    assert lens_of("OPENCV", [*DRONE[:4], 0, 0, 0, 0], 4000, 3000) is None
    assert lens_of("PINHOLE", DRONE[:4], 4000, 3000) is None


def _write_model(root, cameras_txt: str) -> None:
    sparse = root / "sparse" / "0"
    sparse.mkdir(parents=True)
    (root / "images").mkdir()
    (sparse / "cameras.txt").write_text(cameras_txt + "\n")
    (sparse / "images.txt").write_text("1 1 0 0 0 0 0 0 1 a.png\n0 0 -1\n2 1 0 0 0 1 0 0 1 b.png\n0 0 -1\n")
    (sparse / "points3D.txt").write_text("".join(f"{p} {p * 0.1} {p * 0.2} {3 + p * 0.3} 200 100 50 0.5\n"
                                                 for p in range(8)))
    for name in ("a.png", "b.png"):
        cv2.imwrite(str(root / "images" / name), np.zeros((300, 400, 3), np.uint8))


@pytest.mark.parametrize("model, params", [
    ("SIMPLE_RADIAL", [240.0, 200.0, 150.0, -0.1]),
    ("RADIAL", [240.0, 200.0, 150.0, -0.1, 0.02]),
    ("OPENCV", [240.0, 241.0, 200.0, 150.0, -0.1, 0.02, 0.001, -0.002]),
    ("FULL_OPENCV", [240.0, 241.0, 200.0, 150.0, -0.1, 0.02, 0.001, -0.002, 0.003, 0.01, 0.0, 0.0]),
])
def test_lens_models_load_with_their_lens(tmp_path, model, params) -> None:
    _write_model(tmp_path, f"1 {model} 400 300 " + " ".join(map(str, params)))
    scene = load_colmap(tmp_path)
    f, c, k = (a[0] for a in ref.full_params(model, np.asarray(params)[None]))
    for entry in scene.images:
        camera = entry.camera
        assert camera.lens is not None
        k1, k2, p1, p2, k3, k4, k5, k6 = k
        assert camera.lens.k == pytest.approx((k1, k2, k3, k4, k5, k6))
        assert camera.lens.p == pytest.approx((p1, p2))
        assert camera.proj_matrix[0, 0] == pytest.approx(2 * f[0] / 400)
        assert camera.proj_matrix[1, 1] == pytest.approx(2 * f[1] / 300)


def test_a_pinhole_model_loads_without_a_lens(tmp_path) -> None:
    _write_model(tmp_path, "1 PINHOLE 400 300 240 240 200 150")
    assert all(entry.camera.lens is None for entry in load_colmap(tmp_path).images)


def test_the_binary_reader_reads_every_model_with_its_own_parameter_count(tmp_path) -> None:
    """It read 5 parameters for OPENCV and 12 for OPENCV_FISHEYE: every camera after one was garbage."""
    rows = [(1, 4, 400, 300, [240.0, 241.0, 200.0, 150.0, -0.1, 0.02, 0.001, -0.002]),
            (2, 5, 400, 300, [240.0, 241.0, 200.0, 150.0, 0.1, 0.0, 0.0, 0.0]),
            (3, 6, 400, 300, [240.0, 241.0, 200.0, 150.0, -0.1, 0.02, 0.001, -0.002, 0.003, 0.01, 0.0, 0.0]),
            (4, 1, 640, 480, [500.0, 501.0, 320.0, 240.0])]
    data = struct.pack("<Q", len(rows)) + b"".join(
        struct.pack("<iIQQ", cid, mid, w, h) + struct.pack(f"<{len(p)}d", *p) for cid, mid, w, h, p in rows)
    path = tmp_path / "cameras.bin"
    path.write_bytes(data)
    cameras = _parse_cameras_bin(path)
    assert sorted(cameras) == [1, 2, 3, 4]
    assert cameras[2]["model"] == "OPENCV_FISHEYE" and cameras[2]["params"][4] == 0.1
    assert cameras[1]["model"] == "OPENCV" and cameras[1]["params"][4] == -0.1
    assert cameras[3]["model"] == "FULL_OPENCV" and cameras[3]["params"][-3] == 0.01
    assert cameras[4] == {"model": "PINHOLE", "width": 640, "height": 480, "fx": 500.0, "fy": 501.0,
                          "cx": 320.0, "cy": 240.0, "params": [500.0, 501.0, 320.0, 240.0]}


FISHEYE_K = (0.02, -0.01, 0.003, -0.0005)


def test_the_fisheye_angle_is_opencvs() -> None:
    from engine.data.distortion import fisheye_theta, fisheye_theta_d
    rng = np.random.default_rng(6)
    points = rng.normal(size=(200, 3)) * [1.0, 1.0, 0.6] + [0.0, 0.0, 0.8]
    points = points[points[:, 2] > 0.05]          # OpenCV's fisheye takes atan(r / z): in front of the lens only
    fx, fy, cx, cy = 300.0, 301.0, 640.0, 480.0
    projected, _ = cv2.fisheye.projectPoints(points[:, None], np.zeros(3), np.zeros(3),
                                             np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), np.array(FISHEYE_K))
    rho = np.hypot(points[:, 0], points[:, 1])
    theta = np.arctan2(rho, points[:, 2])
    ours = fisheye_theta_d(theta, FISHEYE_K)[:, None] * points[:, :2] / rho[:, None] * [fx, fy] + [cx, cy]
    np.testing.assert_allclose(ours, projected[:, 0], atol=1e-6)
    # Past 90 degrees (beside and behind the lens) the angle still inverts.
    theta = np.linspace(0.0, 2.0, 300)            # this lens folds at about 2.15 rad
    back, ok = fisheye_theta(fisheye_theta_d(theta, FISHEYE_K), FISHEYE_K)
    assert ok.all()
    np.testing.assert_allclose(back, theta, atol=1e-9)


def test_the_fisheye_folds_where_its_angle_stops_growing() -> None:
    from engine.data.distortion import LARGEST_ANGLE, fisheye_fold
    assert fisheye_fold((0.0, 0.0, 0.0, 0.0)) == pytest.approx(LARGEST_ANGLE)
    # theta (1 + k1 theta^2) stops growing at 1 + 3 k1 theta^2 = 0.
    assert fisheye_fold((-0.2, 0.0, 0.0, 0.0)) == pytest.approx(np.sqrt(1 / 0.6), rel=1e-6)


def test_the_image_circle_is_the_pixels_inside_theta_max() -> None:
    from engine.data.distortion import fisheye_mask
    mask = fisheye_mask((0.0, 0.0, 0.0, 0.0), np.pi / 2, 100.0, 100.0, 200.0, 200.0, 400, 400)
    # Equidistant at 100 px per radian: 90 degrees is 157 px from the centre.
    y, x = np.mgrid[0:400, 0:400] + 0.5
    inside = np.hypot(x - 200, y - 200) <= 100 * np.pi / 2
    assert (mask != inside).sum() <= 4


def test_a_fisheye_scene_loads_with_its_lens_and_angle(tmp_path) -> None:
    import json
    _write_model(tmp_path, "1 OPENCV_FISHEYE 400 300 120 121 200 150 0.02 -0.01 0.003 -0.0005")
    loaded = load_colmap(tmp_path).images[0].camera
    assert loaded.lens.model == "fisheye" and loaded.lens.k[:4] == pytest.approx(FISHEYE_K)
    assert loaded.proj_matrix[0, 0] == pytest.approx(2 * 120 / 400)
    # Without the aligner's record: as far as the picture's corner reaches (250 px at about 120 px per
    # radian), here past where this lens folds, so the fold.
    from engine.data.distortion import fisheye_fold
    assert loaded.lens.theta_max == pytest.approx(fisheye_fold(FISHEYE_K))
    (tmp_path / "sparse" / "0" / "fisheye.json").write_text(
        json.dumps({"cameras": {"1": {"theta_max": 1.5, "degrees": 85.9}}}))
    assert load_colmap(tmp_path).images[0].camera.lens.theta_max == pytest.approx(1.5)


def test_an_equidistant_fisheye_always_keeps_its_lens() -> None:
    from engine.data.distortion import lens_of
    lens = lens_of("OPENCV_FISHEYE", [100.0, 100.0, 200.0, 150.0, 0.0, 0.0, 0.0, 0.0], 400, 300)
    assert lens is not None and lens.model == "fisheye"


def test_the_image_circle_follows_the_camera() -> None:
    from engine.backend.render.camera_data import LENS_FISHEYE, pack_camera
    from engine.data.colmap import _projection_matrix
    from engine.data.dataset import Camera
    from engine.data.distortion import fisheye_lens, image_circle
    proj = _projection_matrix(100.0, 100.0, 200.0, 150.0, 400, 300, 0.01, 100.0)
    camera = Camera(np.eye(4, dtype=np.float32), proj, (400, 300),
                    lens=fisheye_lens([100.0, 100.0, 200.0, 150.0, 0.0, 0.0, 0.0, 0.0], 400, 300, np.pi / 2))
    mask = image_circle(camera, 400, 300)
    y, x = np.mgrid[0:300, 0:400] + 0.5
    assert (mask != (np.hypot(x - 200, y - 150) <= 100 * np.pi / 2)).sum() <= 4
    half = image_circle(camera, 200, 150)                  # the same circle at half the size
    assert abs(int(half.sum()) * 4 - int(mask.sum())) < 0.02 * mask.sum()
    assert image_circle(Camera(np.eye(4, dtype=np.float32), proj, (400, 300)), 400, 300) is None
    packed = pack_camera(camera)
    assert packed[35:36].view(np.uint32)[0] == LENS_FISHEYE
    assert packed[36:40].tolist() == pytest.approx([0.0, 0.0, 0.0, np.pi / 2])
