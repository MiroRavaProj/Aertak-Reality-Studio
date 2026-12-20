# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The alignment-points depth loss (#52) and the depth gradient of the backward (#50)."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from engine.backend.render.losses import pack_depth_points
from engine.config.config import LossConfig, ShaderSpecialization, tracking_buffers
from engine.data.colmap import load_colmap, load_observations
from engine.frontend.factory import shader_defines

# --- packing --------------------------------------------------------------------------------------------------


def test_points_are_packed_one_per_pixel_inside_the_image() -> None:
    views = [
        np.array([[1.2, 2.7, 1.0, 2.0, 3.0],     # pixel (1, 2)
                  [1.9, 2.1, 9.0, 9.0, 9.0],     # the same pixel: left out
                  [-0.5, 1.0, 0.0, 0.0, 1.0],    # outside
                  [7.99, 3.5, 4.0, 5.0, 6.0],    # pixel (7, 3)
                  [8.0, 0.0, 0.0, 0.0, 1.0]]),   # x = width: outside
        None,
        np.array([[0.0, 0.0, np.nan, 0.0, 1.0],  # not finite
                  [3.0, 3.0, -1.0, -2.0, -3.0]]),
    ]
    data, ranges = pack_depth_points(views, width=8, height=4)
    assert data.dtype == np.float32 and data.shape == (3, 4)
    np.testing.assert_array_equal(ranges, [[0, 2], [2, 0], [2, 1]])
    np.testing.assert_array_equal(data[:, :3], [[1, 2, 3], [4, 5, 6], [-1, -2, -3]])
    packed = data[:, 3].view(np.uint32)
    np.testing.assert_array_equal(packed & 0xFFFF, [1, 7, 3])
    np.testing.assert_array_equal(packed >> 16, [2, 3, 3])


def test_no_points_pack_to_nothing() -> None:
    data, ranges = pack_depth_points([None, np.zeros((0, 5))], width=4, height=4)
    assert data.shape == (0, 4)
    np.testing.assert_array_equal(ranges, [[0, 0], [0, 0]])


# --- the alignment's observations -----------------------------------------------------------------------------

def _qvec(angle: float) -> tuple[float, float, float, float]:
    """A rotation about y, as COLMAP's (w, x, y, z)."""
    return (np.cos(angle / 2), 0.0, np.sin(angle / 2), 0.0)


POINTS = {7: (0.5, -0.2, 4.0), 11: (-1.0, 0.3, 5.0), 42: (0.0, 0.0, 6.0)}
IMAGES = [  # name, qvec, tvec, observations (x, y, point id; -1 = unmatched)
    ("b.jpg", _qvec(0.1), (0.2, 0.0, 0.1), [(10.5, 20.5, 42), (30.0, 5.0, -1), (50.25, 40.75, 7)]),
    ("a.jpg", _qvec(0.0), (0.0, 0.0, 0.0), [(64.0, 48.0, 11), (1.0, 2.0, 99)]),   # 99: no such point
]


def _write_text(sparse) -> None:
    sparse.mkdir(parents=True)
    (sparse / "cameras.txt").write_text("1 PINHOLE 128 96 100 100 64 48\n")
    lines = []
    for i, (name, q, t, obs) in enumerate(IMAGES, start=1):
        lines.append(f"{i} {' '.join(map(str, q))} {' '.join(map(str, t))} 1 {name}")
        lines.append(" ".join(f"{x} {y} {pid}" for x, y, pid in obs))
    (sparse / "images.txt").write_text("\n".join(lines) + "\n")
    (sparse / "points3D.txt").write_text("".join(
        f"{pid} {x} {y} {z} 128 128 128 0.5\n" for pid, (x, y, z) in POINTS.items()))


def _write_bin(sparse, tracks: bool = True) -> None:
    """``tracks=False`` writes the model as Aertak's alignment does: no observations, no tracks."""
    sparse.mkdir(parents=True)
    with (sparse / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<iIQQ", 1, 1, 128, 96))
        f.write(struct.pack("<4d", 100, 100, 64, 48))
    with (sparse / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(IMAGES)))
        for i, (name, q, t, obs) in enumerate(IMAGES, start=1):
            f.write(struct.pack("<i4d3di", i, *q, *t, 1))
            f.write(name.encode() + b"\x00")
            f.write(struct.pack("<Q", len(obs) if tracks else 0))
            for x, y, pid in obs if tracks else ():
                f.write(struct.pack("<2dq", x, y, pid))
    with (sparse / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(POINTS)))
        for pid, (x, y, z) in POINTS.items():
            f.write(struct.pack("<Q3d3BdQ", pid, x, y, z, 128, 128, 128, 0.5, int(tracks)))
            if tracks:
                f.write(struct.pack("<ii", 1, 0))


@pytest.mark.parametrize("fmt", ["text", "bin"])
def test_observations_follow_the_dataset_order_and_resolution(tmp_path, fmt) -> None:
    (_write_text if fmt == "text" else _write_bin)(tmp_path / "sparse" / "0")
    (tmp_path / "images").mkdir()
    dataset = load_colmap(tmp_path, width=64, height=48)
    names = [entry.image_name for entry in dataset.images]
    assert names == ["a.jpg", "b.jpg"]
    obs = load_observations(tmp_path, dataset, 64, 48)
    origin = np.asarray(dataset.origin)
    # a.jpg: point 99 does not exist, so only point 11; pixels at half the alignment's size.
    np.testing.assert_allclose(obs[0], [[32.0, 24.0, *(np.array(POINTS[11]) - origin)]])
    # b.jpg: the unmatched feature is left out.
    np.testing.assert_allclose(obs[1], [[5.25, 10.25, *(np.array(POINTS[42]) - origin)],
                                        [25.125, 20.375, *(np.array(POINTS[7]) - origin)]])


def test_without_observations_the_points_each_photo_shows_are_found(tmp_path) -> None:
    """Aertak's alignment keeps no observations: the points are projected into each photo."""
    _write_bin(tmp_path / "sparse" / "0", tracks=False)
    (tmp_path / "images").mkdir()
    dataset = load_colmap(tmp_path, width=64, height=48)
    obs = load_observations(tmp_path, dataset, 64, 48)
    origin = np.asarray(dataset.origin)
    for entry, found in zip(dataset.images, obs):
        assert found is not None and len(found) == len(POINTS)   # three points in front, none hiding another
        view = np.asarray(entry.camera.view_matrix, np.float64)
        proj = np.asarray(entry.camera.proj_matrix, np.float64)
        x = np.c_[found[:, 2:5], np.ones(len(found))] @ view.T
        u = proj[0, 0] * 32 * x[:, 0] / x[:, 2] + (proj[0, 2] + 1) * 32
        v = proj[1, 1] * 24 * x[:, 1] / x[:, 2] + (proj[1, 2] + 1) * 24
        np.testing.assert_allclose(np.c_[u, v], found[:, :2], atol=1e-3)
        np.testing.assert_allclose(np.sort(found[:, 4]), np.sort([p[2] for p in POINTS.values()]) - origin[2])


def test_no_alignment_gives_no_observations(tmp_path) -> None:
    _write_text(tmp_path / "sparse" / "0")
    (tmp_path / "images").mkdir()
    dataset = load_colmap(tmp_path, width=64, height=48)
    empty = tmp_path / "elsewhere"
    empty.mkdir()
    assert load_observations(empty, dataset, 64, 48) == [None, None]


# --- switches -------------------------------------------------------------------------------------------------

def test_the_depth_loss_is_off_by_default_and_changes_nothing() -> None:
    assert LossConfig().depth_points_weight == 0.0
    assert "depth_gradients" not in tracking_buffers(None)
    assert tracking_buffers(None, depth_loss=True)["depth_gradients"] is True
    assert shader_defines(ShaderSpecialization()) is None
    assert shader_defines(ShaderSpecialization(raster_depth=True)) == {"RASTER_DEPTH": "1"}


def test_the_flag_reaches_the_loss_and_the_shaders() -> None:
    from engine.config.resolve import RunConfig, shader_specialization
    from engine.frontend.cli import build_parser
    args = build_parser().parse_args(["--depth-points", "0.05"])
    assert shader_specialization(args).raster_depth
    assert RunConfig.from_args(args, scene_extent=1.0).loss.depth_points_weight == pytest.approx(0.05)
    off = build_parser().parse_args([])
    assert not shader_specialization(off).raster_depth
    assert RunConfig.from_args(off, scene_extent=1.0).loss.depth_points_weight == 0.0


# --- the gradient (GPU) ---------------------------------------------------------------------------------------

W = H = 16


def _scene():
    """A large, nearly opaque splat in front (the median everywhere it covers) and one behind it."""
    return {
        "means": np.array([[0.05, -0.03, 2.0], [0.1, 0.1, 3.0]], dtype=np.float32),
        "log_scales": np.log(np.array([[0.6, 0.5, 0.3], [0.4, 0.4, 0.4]], dtype=np.float32)),
        "rot_quats": np.array([[0.9659, 0.0, 0.2588, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        "opacities": np.array([0.9, 0.7], dtype=np.float32),
        "color_logits": np.array([[1.0, -1.0, 0.5], [-1.0, 1.0, 0.0]], dtype=np.float32),
    }


def _depth_pipeline(gpu_device, **kwargs):
    from _pipeline_testkit import TestPipeline
    from engine.backend.compute.device import create_slang_session
    session = create_slang_session(gpu_device, shader_defines(ShaderSpecialization(raster_depth=True)))
    return TestPipeline(device=gpu_device, width=W, height=H, max_splats=16, slang_session=session,
                        loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0, solid_weight=0.0,
                                               depth_points_weight=0.25), **kwargs)


def _gradients(pipeline, camera, view: int | None) -> dict[str, np.ndarray]:
    pipeline.depth_points.select(view)
    pipeline.set_primitive_from_numpy(**_scene())
    pipeline.optimizer.zero_grad()
    pipeline.forward_and_loss(camera)
    with pipeline.commands.recording("backward"):
        pipeline.run_backward()
    pipeline.runtime.wait_for_idle()
    return pipeline.read_gradients()


@pytest.mark.parametrize("per_bucket", [True, False], ids=["per-bucket", "per-splat"])
@pytest.mark.parametrize("eye", [(0.0, 0.0, 0.0), (0.6, 0.4, -0.3)], ids=["straight", "oblique"])
def test_the_median_depth_gradient_goes_to_the_median_splat(gpu_device, per_bucket, eye) -> None:
    from engine.data.dataset import simple_camera
    pipeline = _depth_pipeline(gpu_device, use_flat_bucket_backward=per_bucket)
    camera = simple_camera(width=W, height=H, eye=eye, target=(0.05, -0.03, 2.0), up=(0.0, 1.0, 0.0),
                           fovy_degrees=60.0)
    pipeline.targets.set_image(np.ones((H, W, 3), dtype=np.float32))
    view = np.asarray(camera.view_matrix, dtype=np.float64)

    # One alignment point, seen at the centre pixel, further away than the surface the model renders there.
    point = np.array([0.05, -0.03, 2.0]) + 1.5 * (np.array([0.05, -0.03, 2.0]) - np.array(eye)) \
        / np.linalg.norm(np.array([0.05, -0.03, 2.0]) - np.array(eye))
    pixel = (W // 2, H // 2)
    assert pipeline.depth_points.upload([np.array([[pixel[0] + 0.5, pixel[1] + 0.5, *point]])]) == 1

    off = _gradients(pipeline, camera, None)
    on = _gradients(pipeline, camera, 0)
    _, median = pipeline.read_depth_image()
    z = (view @ np.append(point, 1.0))[2]
    m = median[pixel[1], pixel[0]]
    front = (view @ np.append(_scene()["means"][0], 1.0))[2]
    assert m == pytest.approx(front, rel=1e-5), "the front splat is the median at the point's pixel"
    assert m < z

    expected = 0.25 * np.sign(m - z) / z * view[2, :3] * pipeline.backward.position_unit
    for axis, name in enumerate(("mean_x", "mean_y", "mean_z")):
        delta = on[name] - off[name]
        assert delta[0] == pytest.approx(expected[axis], rel=1e-3, abs=2e-4), (name, delta, expected)
        assert delta[1] == pytest.approx(0.0, abs=2e-4), (name, delta)
    # Only the mean moves: the median does not depend on the splat's shape, opacity or colour.
    for name in ("log_scale_x", "rot_w", "opacity", "color_r"):
        np.testing.assert_allclose(on[name], off[name], atol=2e-4)


def test_without_a_surface_or_a_point_the_gradient_is_unchanged(gpu_device) -> None:
    from engine.data.dataset import simple_camera
    pipeline = _depth_pipeline(gpu_device)
    camera = simple_camera(width=W, height=H, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0),
                           up=(0.0, 1.0, 0.0), fovy_degrees=60.0)
    pipeline.targets.set_image(np.ones((H, W, 3), dtype=np.float32))
    # The corner pixel: nothing hides half of it, so no median and no gradient.
    pipeline.depth_points.upload([np.array([[0.5, 0.5, 5.0, 5.0, 9.0]])])
    off = _gradients(pipeline, camera, None)
    on = _gradients(pipeline, camera, 0)
    _, median = pipeline.read_depth_image()
    assert np.isnan(median[0, 0])
    for name in off:
        np.testing.assert_allclose(on[name], off[name], atol=2e-4)


def _front_mean_after_steps(gpu_device, *, fused: bool, weight: float) -> np.ndarray:
    from engine.config.config import AdamLRs
    from engine.data.dataset import simple_camera
    camera = simple_camera(width=W, height=H, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0),
                           up=(0.0, 1.0, 0.0), fovy_degrees=60.0)
    pipeline = _depth_pipeline(gpu_device, fused_step=fused)
    pipeline.loss.config = pipeline.loss_config = pipeline.depth_points.config = LossConfig(
        ssim_weight=0.0, alpha_weight=0.0, solid_weight=0.0, depth_points_weight=weight)
    pipeline.targets.set_image(np.ones((H, W, 3), dtype=np.float32))
    pipeline.set_primitive_from_numpy(**_scene())
    # The camera looks along +z from the origin, so a point's view depth is its z: 6, behind both splats.
    points = np.array([[x + 0.5, y + 0.5, 0.0, 0.0, 6.0] for x in range(4, 12) for y in range(4, 12)])
    pipeline.depth_points.upload([points])
    pipeline.depth_points.select(0)
    for _ in range(5):
        pipeline.train_step(camera, lrs=AdamLRs())
    pipeline.runtime.wait_for_idle()
    return pipeline.primitives.read()["mean"][0].astype(np.float64)


def test_the_fused_step_takes_the_depth_gradient_like_the_split_chain(gpu_device) -> None:
    """The fused step (#94) reads the depth seed too. Adam moves a coordinate by about its learning rate whatever
    the gradient's size, so the weight is one at which the depth term outweighs the image's and turns the front
    splat back toward the points."""
    without = _front_mean_after_steps(gpu_device, fused=False, weight=0.0)
    split = _front_mean_after_steps(gpu_device, fused=False, weight=400.0)
    fused = _front_mean_after_steps(gpu_device, fused=True, weight=400.0)
    assert without[2] < 2.0 < split[2], (without, split)
    np.testing.assert_allclose(fused, split, atol=1e-6)
