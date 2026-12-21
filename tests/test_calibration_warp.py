# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The calibration warp (#77): the photo resampled through a per-view warp, and its Gauss-Newton fit."""

from __future__ import annotations

import json

import numpy as np
import pytest
from test_ppisp import _write_exposure_scene

from engine.backend.render.pipeline import TrainingPipeline, estimate_pipeline_bytes
from engine.config.config import WarpConfig
from engine.data.dataset import Camera
from engine.frontend.app import TrainingApplication
from engine.frontend.cli import parse_args

WIDTH, HEIGHT = 100, 80
FOCAL = 1000.0          # pixels, so one milliradian is one pixel (exactly, at this size)


def _camera() -> Camera:
    proj = np.zeros((4, 4), np.float32)
    proj[0, 0] = 2.0 * FOCAL / WIDTH
    proj[1, 1] = 2.0 * FOCAL / HEIGHT
    proj[2, 2], proj[2, 3], proj[3, 2] = 1.0, -0.01, 1.0
    return Camera(view_matrix=np.eye(4, dtype=np.float32), proj_matrix=proj, image_size=(WIDTH, HEIGHT))


def _texture(x, y, scale=1.0):
    """A smooth texture in sRGB, different in each channel."""
    return np.stack([0.5 + 0.2 * np.sin(2 * np.pi * x / (13 * scale) + k)
                     + 0.2 * np.sin(2 * np.pi * y / (11 * scale) + 2 * k) for k in range(3)], axis=-1)


def _pipeline(device):
    return TrainingPipeline(device, WIDTH, HEIGHT, max_splats=1, max_sort_pairs=128, warp_views=(0, 1, 2),
                            warp_config=WarpConfig(enabled=True, start=0))


def _upload(pipeline, rgb, alpha=None):
    rgba = np.concatenate([rgb, np.ones((*rgb.shape[:2], 1)) if alpha is None else alpha[..., None]], axis=-1)
    return pipeline.targets.create(rgba.astype(np.float32))


def _set_table(pipeline, slot, table):
    t = pipeline.warp.read_table()
    t[slot] = table
    pipeline.buffers.warp.table.storage.copy_from_numpy(t.ravel())


def test_warp_is_on_by_default_and_planned(gpu_device) -> None:
    assert WarpConfig().enabled is True
    plain = TrainingPipeline(gpu_device, WIDTH, HEIGHT, max_splats=1, max_sort_pairs=128, warp_views=(0, 1, 2),
                             warp_config=WarpConfig(enabled=False))
    assert plain.warp is None and plain.buffers.warp is None
    pipeline = _pipeline(gpu_device)
    args = dict(max_splats=1, max_sort_pairs=128, width=WIDTH, height=HEIGHT, sh_degree=0)
    off = estimate_pipeline_bytes(pipeline.shared_data_module, **args)
    on = estimate_pipeline_bytes(pipeline.shared_data_module, tracking={"warp_view_count": 3, "warp_grid": 9},
                                 **args)
    r = pipeline.buffers.warp
    assert on - off == WIDTH * HEIGHT * 8 + r.table.storage.size + r.sums.storage.size
    assert r.table.storage.size == 3 * 81 * 8


def test_zero_table_copies_the_photo_and_a_shift_moves_it_by_whole_pixels(gpu_device) -> None:
    pipeline = _pipeline(gpu_device)
    warp = pipeline.warp
    rng = np.random.default_rng(1)
    photo = rng.uniform(0.0, 1.0, (HEIGHT, WIDTH, 3))
    alpha = np.where(rng.random((HEIGHT, WIDTH)) < 0.2, 0.5, 1.0)
    alpha[rng.random((HEIGHT, WIDTH)) < 0.1] = 0.0
    target = _upload(pipeline, photo, alpha)
    expected = target.to_numpy().astype(np.float32) / 255.0
    rendered = pipeline.buffers.raster.output_image
    render = np.full((HEIGHT, WIDTH, 4), 0.25, np.float32)
    rendered.copy_from_numpy(render)

    copy = warp.record_target(target, rendered, 1, _camera()).to_numpy().astype(np.float32)
    # The colours to one float16 step (the store may truncate rather than round), the alpha codes exactly.
    np.testing.assert_allclose(copy[..., :3], expected[..., :3], atol=2.0 ** -11, rtol=0.0)
    np.testing.assert_array_equal(copy[..., 3], expected[..., 3].astype(np.float16).astype(np.float32))

    # One pixel to the right everywhere: each pixel reads its right neighbour, colour and alpha code alike;
    # the last column falls off the photo and takes the render, to be ignored.
    _set_table(pipeline, 1, np.tile([1.0, 0.0], (9, 9, 1)))
    shifted = warp.record_target(target, rendered, 1, _camera()).to_numpy().astype(np.float32)
    # The bilinear blend of equal control points may round a hair below one pixel.
    np.testing.assert_allclose(shifted[:, :-1], expected[:, 1:], atol=1e-3)
    np.testing.assert_array_equal(shifted[:, -1, :3], 0.25)
    np.testing.assert_array_equal(shifted[:, -1, 3], 0.0)

    # Off the photo the loss has nothing to learn.
    pipeline.record_loss(None, rendered=rendered, target=pipeline.buffers.warp.warped)
    gradient = pipeline.buffers.loss.image_gradient.to_numpy()
    np.testing.assert_array_equal(gradient[:, -1], 0.0)
    assert np.abs(gradient[:, :-1, :3]).max() > 0.0


def test_resampling_does_not_ring(gpu_device) -> None:
    """Between pixels the resampled photo stays within its 4 nearest pixels: no overshoot at edges."""
    pipeline = _pipeline(gpu_device)
    rng = np.random.default_rng(5)
    photo = (rng.random((HEIGHT, WIDTH, 3)) > 0.5).astype(np.float64)
    target = _upload(pipeline, photo)
    rendered = pipeline.buffers.raster.output_image
    _set_table(pipeline, 0, np.tile([0.37, 0.61], (9, 9, 1)))
    out = pipeline.warp.record_target(target, rendered, 0, _camera()).to_numpy().astype(np.float32)[:-2, :-2, :3]
    p = target.to_numpy()[..., :3].astype(np.float32) / 255.0
    lo = np.minimum.reduce([p[:-2, :-2], p[1:-1, :-2], p[:-2, 1:-1], p[1:-1, 1:-1]])
    hi = np.maximum.reduce([p[:-2, :-2], p[1:-1, :-2], p[:-2, 1:-1], p[1:-1, 1:-1]])
    assert np.all(out >= lo - 1e-3) and np.all(out <= hi + 1e-3)
    assert 0.05 < np.mean((out > 0.01) & (out < 0.99)) < 0.95


def test_the_fit_recovers_a_known_smooth_warp(gpu_device) -> None:
    """A photo displaced from the render by a smooth field (a shift, a rotation and a zoom) is brought back onto
    it by the fit alone, to 0.1 px at the control points, with the render frozen."""
    pipeline = _pipeline(gpu_device)
    warp = pipeline.warp
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    cx, cy = (WIDTH - 1) / 2, (HEIGHT - 1) / 2

    def field(px, py):
        return (0.9 + 0.01 * (px - cx) - 0.008 * (py - cy), -0.6 + 0.008 * (px - cx) + 0.006 * (py - cy))

    # The photo at q shows what the render shows at q - d(q); to first order the warp p + d(p) undoes it.
    dx, dy = field(x, y)
    photo = _texture(x - dx, y - dy)
    target = _upload(pipeline, np.clip(photo, 0.0, 1.0))
    rendered = pipeline.buffers.raster.output_image
    render = np.concatenate([_texture(x, y), np.ones((HEIGHT, WIDTH, 1))], axis=-1).astype(np.float32)
    rendered.copy_from_numpy(render)
    camera = _camera()
    for _ in range(60):
        warp.record_target(target, rendered, 2, camera)
        pipeline.record_loss(None, rendered=rendered, target=pipeline.buffers.warp.warped)
        warp.record_accumulate(rendered, pipeline.buffers.loss.image_gradient, 2)
        warp.record_solve(2)
    table = warp.read_table()
    np.testing.assert_array_equal(table[[0, 1]], 0.0)
    u = np.linspace(0.0, 1.0, 9)
    gx, gy = np.meshgrid(u * WIDTH - 0.5, u * HEIGHT - 0.5)
    expected = np.stack(field(gx, gy), axis=-1)
    # Inside the photo; the edge points see half their pixels.
    inner = np.s_[1:-1, 1:-1]
    assert np.abs(table[2][inner] - expected[inner]).max() < 0.1
    report = warp.report()
    assert [v["view"] for v in report["views"]] == [2]
    assert report["views"][0]["shift_px"] == pytest.approx(np.hypot(0.9, 0.6), abs=0.1)


def test_steps_and_displacements_are_capped(gpu_device) -> None:
    """However large the residual says, a visit moves a point by at most 1.5 px, and no point goes past 3 px."""
    pipeline = _pipeline(gpu_device)
    warp = pipeline.warp
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    target = _upload(pipeline, np.clip(_texture(x - 6.0, y, scale=3.0), 0.0, 1.0))
    rendered = pipeline.buffers.raster.output_image
    rendered.copy_from_numpy(np.concatenate([_texture(x, y, scale=3.0), np.ones((HEIGHT, WIDTH, 1))],
                                            -1).astype(np.float32))
    previous = warp.read_table()[0]
    for _ in range(12):
        warp.record_target(target, rendered, 0, _camera())
        pipeline.record_loss(None, rendered=rendered, target=pipeline.buffers.warp.warped)
        warp.record_accumulate(rendered, pipeline.buffers.loss.image_gradient, 0)
        warp.record_solve(0)
        table = warp.read_table()[0]
        assert np.linalg.norm(table - previous, axis=-1).max() <= 0.5 * 1.5 + 1e-4
        assert np.linalg.norm(table, axis=-1).max() <= 3.0 + 1e-4
        previous = table
    assert np.linalg.norm(table, axis=-1).max() > 2.5


def test_training_with_the_grid_and_the_warp(gpu_device, tmp_path, monkeypatch) -> None:
    """Both corrections on from step 200 in a short training: they run, stay finite, are written after it, and
    the held-out score (which never sees them) stays near the ISP's own."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("engine.frontend.app.create_training_device", lambda _args: gpu_device)
    monkeypatch.setattr("engine.frontend.app.available_bytes", lambda *_: None)
    root = tmp_path / "exposure_scene"
    _write_exposure_scene(gpu_device, root)
    scores = []
    for k, toggle in enumerate((("--no-ppisp-grid", "--no-calibration-warp"), ("--ppisp-grid", "--ppisp-grid-start", "200", "--calibration-warp",
                                     "--calibration-warp-start", "200"))):
        args = parse_args([
            "--scene", str(root), "--no-viewer", "--downsample", "1", "--no-stereo-init",
            "--no-auto-lens", "--no-mip-splatting", "--densify-mode", "none",
            "--sh-degree", "0", "--init-opacity", "0.55", "--iters", "650",
            "--max-splats", "32", "--max-sort-pairs", "1024", "--adam-moments", "fp32",
            "--stbn-source", "white", "--eval-holdout-stride", "4", "--evaluation", "--eval-every", "650",
            "--appearance-start", "off", "--final-test-psnr", "--run-name", f"variant{k}", *toggle,
        ])
        app = TrainingApplication(args)
        app.prepare_training_context()
        app.run_training_and_post(hold_viewer=False)
        scores.append(json.loads((app.paths.root / "test_psnr.json").read_text())["psnr_srgb"])
        pipeline = app.pipeline
        if k == 0:
            assert pipeline.warp is None and not (app.paths.root / "calibration_warp.json").exists()
            continue
        grids = np.load(app.paths.root / "appearance_grid.npy")
        assert grids.shape == (6, 8, 16, 16, 9) and np.isfinite(grids).all() and np.abs(grids).max() > 0.0
        report = json.loads((app.paths.root / "calibration_warp.json").read_text())
        assert len(report["views"]) == 6
        assert all(np.isfinite(v["max_px"]) and v["max_px"] <= 3.0 + 1e-3 for v in report["views"])
    assert np.isfinite(scores).all()
    assert scores[1] > scores[0] - 1.0, scores


def test_held_out_photos_are_aligned_for_the_aligned_scores(gpu_device) -> None:
    """The evaluation's aligner brings a held-out photo shifted by a pixel and a half onto the render, on a
    training pipeline without a warp of its own; where it reads off the photo, the photo's own pixel stays."""
    from engine.backend.render.calibration_warp import PhotoAligner
    from engine.common.metrics import psnr

    pipeline = TrainingPipeline(gpu_device, WIDTH, HEIGHT, max_splats=1, max_sort_pairs=128)
    assert pipeline.warp is None
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    render = _texture(x, y)
    pipeline.buffers.raster.output_image.copy_from_numpy(
        np.concatenate([render, np.ones((HEIGHT, WIDTH, 1))], -1).astype(np.float32))
    photo = np.concatenate([np.clip(_texture(x - 1.5, y + 0.5), 0.0, 1.0), np.ones((HEIGHT, WIDTH, 1))], -1)
    photo = (np.rint(photo * 255) / 255).astype(np.float32)
    aligned = PhotoAligner(pipeline).align(_camera(), photo)
    inner = np.s_[4:-4, 4:-4]
    assert psnr(render[inner], photo[inner][..., :3]) < 25.0
    assert psnr(render[inner], aligned[inner][..., :3]) > 35.0
    np.testing.assert_array_equal(aligned[:, -1:], photo[:, -1:])          # read off the right edge: as it was
