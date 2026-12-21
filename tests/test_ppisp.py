# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Photometric compensation gradients, allocation and canonical reconstruction."""

from __future__ import annotations

import json

import numpy as np
import pytest
from _gpu_testkit import get_slang_session
from PIL import Image
from plyfile import PlyData

from engine.backend.compute.fixed_point import FIXED_POINT_INT32, INT32_DEFINE, fixed_point_format
from engine.backend.memory.buffers import PPISP_PARAMS
from engine.backend.render.pipeline import TrainingPipeline, estimate_pipeline_bytes
from engine.common import isp as isp_numpy
from engine.common.color import srgb_to_linear
from engine.config.config import IspConfig
from engine.common.metrics import psnr
from engine.data.colmap import load_colmap
from engine.data.ply import load_ply
from engine.frontend.app import TrainingApplication
from engine.frontend.cli import parse_args


@pytest.mark.parametrize("force_int32,colour,gauge", [(False, "white_balance", "stops"), (True, "white_balance", "stops"),
                                                      (False, "chroma", "gain"), (True, "chroma", "gain")],
                         ids=["native-wb", "cas-wb", "native-chroma", "cas-chroma"])
def test_ppisp_backward_matches_finite_differences(gpu_device, force_int32, colour, gauge) -> None:
    width, height = 65, 69
    session = get_slang_session(gpu_device, {INT32_DEFINE: "1"} if force_int32 else None)
    pipeline = TrainingPipeline(gpu_device, width, height, max_splats=1, max_sort_pairs=128,
                                ppisp_views=(1, 3), slang_session=session,
                                ppisp_config=IspConfig(gauge=gauge, colour=colour, grid=False))
    r = pipeline.buffers.ppisp
    output = pipeline.buffers.raster.output_image
    gradient = pipeline.buffers.loss.image_gradient
    isp = pipeline.ppisp
    args = dict(max_splats=1, max_sort_pairs=128, width=width, height=height, sh_degree=0)
    planned = estimate_pipeline_bytes(pipeline.shared_data_module, **args)
    assert estimate_pipeline_bytes(pipeline.shared_data_module, ppisp_view_count=0, **args) == planned
    assert estimate_pipeline_bytes(pipeline.shared_data_module, ppisp_view_count=2, **args) - planned == (
        width * height * 16 + sum(buf.storage.size for buf in (r.params, r.moments, r.gradients, r.grid_cells,
                                                               r.grid_accumulator, r.grid_gradients, r.grid_step)))

    rng = np.random.default_rng(42)
    rgba = rng.uniform(-0.15, 1.15, (height, width, 4)).astype(np.float32)
    # Keep the finite-difference interval within each branch of the sRGB transfer.
    rgb = rgba[..., :3]
    rgb[(rgb > 0.02) & (rgb < 0.06)] = 0.02
    rgba[..., 3] = rng.uniform(0.1, 0.9, (height, width))
    seed = rng.uniform(-1.0, 1.0, rgba.shape).astype(np.float32)
    seed[rng.random((height, width)) < 0.6] = 0.0
    seed[::3, ::3, :3] = 0.0
    # Two views, the running mean (of the gain for exposure in the gain gauge) and the anchor.
    params = np.zeros((4, PPISP_PARAMS), np.float32)
    params[1] = [0.34, 0.12, -0.02, 0.4, -0.3, 0.2, 0.5, -0.6, 0.3, 0.05, 0.04, -0.10]
    params[2, 0] = 1.0 if gauge == "gain" else 0.0
    params[2, 1:] = [0.03, -0.02, 0.1, 0.0, -0.1, 0.2, 0.0, 0.1, 0.00, -0.08, 0.06]
    params[3] = [0.05, 0.01, 0.0, -0.2, 0.1, 0.0, 0.0, 0.1, -0.1, 0.0, 0.02, 0.0]
    if colour == "white_balance":
        params[:, 3:9] = 0.0
    slot = 1

    def forward(pixels, values):
        output.copy_from_numpy(pixels)
        r.params.storage.copy_from_numpy(values.ravel())
        isp.record_forward(output, slot)
        return r.image.to_numpy()

    neutral = np.zeros_like(params)
    neutral[2, 0] = params[2, 0]
    np.testing.assert_allclose(forward(rgba, neutral), rgba, atol=3e-7)
    rendered = forward(rgba, params)
    used = params[slot] - params[2] + params[3]
    if gauge == "gain":
        used[0] = params[slot, 0] - np.log2(params[2, 0]) + params[3, 0]
    np.testing.assert_allclose(rendered[..., :3], isp_numpy.apply_isp(rgba[..., :3], used, colour), atol=2e-5)
    np.testing.assert_array_equal(rendered[..., 3], rgba[..., 3])
    assert not np.array_equal(rendered[..., :3], rgba[..., :3])
    np.testing.assert_array_equal(output.to_numpy(), rgba)
    gradient.copy_from_numpy(seed)
    isp.record_backward(output, gradient, slot)
    canonical = gradient.to_numpy()
    fmt = fixed_point_format(session)
    raw = r.gradients.storage.to_numpy().view(fmt.dtype)
    assert raw.size == np.prod(tuple(r.gradients.shape))
    values = raw.view(np.float32) if fmt is FIXED_POINT_INT32 else raw / fmt.scale
    sums = values.reshape(-1, PPISP_PARAMS).sum(axis=0)
    np.testing.assert_array_equal(canonical[..., 3], seed[..., 3])
    np.testing.assert_array_equal(canonical[np.all(seed == 0.0, axis=-1)], 0.0)

    eps = 0.001
    for channel in range(4):
        delta = np.zeros_like(rgba)
        delta[..., channel] = eps
        hi = forward(rgba + delta, params)
        lo = forward(rgba - delta, params)
        # The colour map mixes the channels: the gradient of one input channel gathers all outputs, and an
        # output that crosses the sRGB curve's kink (or an input that crosses zero) makes the difference wrong.
        expected = np.sum((hi - lo) * seed, axis=-1) / (2 * eps)
        kink = 0.04045
        smooth = (np.all((np.abs(hi[..., :3]) > kink) == (np.abs(lo[..., :3]) > kink), axis=-1)
                  & np.all((hi[..., :3] > 0) == (lo[..., :3] > 0), axis=-1)
                  & ((rgba[..., channel] - eps > 0) == (rgba[..., channel] + eps > 0)))
        assert smooth.mean() > 0.99
        np.testing.assert_allclose(canonical[..., channel][smooth], expected[smooth], atol=4e-4, rtol=2e-3)

    for channel in range(PPISP_PARAMS):
        if colour == "white_balance" and 3 <= channel < 9:
            assert sums[channel] == 0.0
            continue
        # In float64 on the numpy port, which the forward matches: float32 differences summed over every
        # pixel, some across the sRGB kink, are off by more than the tolerance (a chroma latent: 0.047 for 0.052).
        step = np.zeros(PPISP_PARAMS)
        step[channel] = 1e-6

        def shown(values):
            return np.sum(isp_numpy.apply_isp(rgba[..., :3].astype(np.float64), values, colour) * seed[..., :3])
        expected = (shown(used + step) - shown(used - step)) / 2e-6
        assert sums[channel] == pytest.approx(expected, abs=0.004, rel=0.003)


def _write_exposure_scene(device, root):
    size = 40
    sparse = root / "sparse" / "0"
    sparse.mkdir(parents=True)
    images_dir = root / "images"
    images_dir.mkdir()
    (sparse / "cameras.txt").write_text(f"1 PINHOLE {size} {size} 38 38 20 20\n")
    translations = [(-0.03, 0.0), (-0.20, 0.06), (0.13, 0.10), (0.06, -0.15),
                    (0.04, 0.02), (-0.13, -0.10), (0.17, -0.05), (0.03, 0.19)]
    (sparse / "images.txt").write_text("".join(
        f"{i + 1} 1 0 0 0 {x} {y} 0 1 {i:02}.png\n0 0 -1\n"
        for i, (x, y) in enumerate(translations)))

    rng = np.random.default_rng(14)
    x, y = np.meshgrid(np.linspace(-0.9, 0.9, 5), np.linspace(-0.9, 0.9, 5))
    points = np.column_stack((x.ravel(), y.ravel(), rng.uniform(2.6, 3.0, x.size)))
    colors = rng.integers(65, 165, size=points.shape)
    (sparse / "points3D.txt").write_text("".join(
        f"{i + 1} {x} {y} {z} {r} {g} {b} 0.1\n"
        for i, ((x, y, z), (r, g, b)) in enumerate(zip(points, colors))))
    scene = load_colmap(root)
    truth = dict(scene.initial_points, log_scales=np.log(rng.uniform(0.18, 0.28, points.shape)).astype(np.float32),
                 opacities=rng.uniform(0.65, 0.9, len(points)).astype(np.float32))
    renderer = TrainingPipeline(device, size, size, max_splats=32, max_sort_pairs=1024,
                                initial_state=truth, viewer_only=True)
    # Mean-zero EV and chromaticity stops across the training views. Views 0 and 4 are held out.
    stops = np.array([
        [0.0, 0.0, 0.0], [1.2, 0.40, -0.28], [-0.6, -0.25, 0.16], [-0.6, -0.12, 0.08],
        [0.0, 0.0, 0.0], [1.2, 0.24, -0.32], [-0.6, -0.08, 0.15], [-0.6, -0.19, 0.21],
    ])
    for entry, (ev, red, blue) in zip(scene.images, stops):
        renderer.render(entry.camera)
        linear = srgb_to_linear(renderer.read_output_image()[..., :3])
        linear *= np.exp2(ev + np.array([red, -red - blue, blue]))
        rgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
        Image.fromarray(np.rint(np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)).save(
            images_dir / entry.image_name)
    return stops


def test_ppisp_improves_canonical_heldout_and_exports_standard_ply(gpu_device, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("engine.frontend.app.create_training_device", lambda _args: gpu_device)
    monkeypatch.setattr("engine.frontend.app.available_bytes", lambda *_: None)
    root = tmp_path / "exposure_scene"
    stops = _write_exposure_scene(gpu_device, root)
    scores = []
    variants = (("--no-ppisp",),
                ("--ppisp", "--ppisp-colour", "white_balance", "--ppisp-gauge", "stops", "--ppisp-optimizer", "adam"),
                ("--ppisp", "--ppisp-colour", "chroma", "--ppisp-gauge", "gain", "--ppisp-optimizer", "adam"),
                ("--ppisp",))                                                  # the defaults: chroma, gain, AdaGrad
    for k, toggle in enumerate(variants):
        args = parse_args([
            "--scene", str(root), "--no-viewer", "--downsample", "1", "--no-stereo-init",
            "--no-auto-lens", "--no-mip-splatting", "--densify-mode", "none",
            "--sh-degree", "0", "--init-opacity", "0.55", "--iters", "650",
            "--max-splats", "32", "--max-sort-pairs", "1024", "--adam-moments", "fp32",
            "--stbn-pixel-fraction", "0.5", "--stbn-source", "white",
            "--eval-holdout-stride", "4", "--evaluation", "--eval-every", "650", "--appearance-start", "off",
            "--final-test-psnr", "--run-report", "--save-ply", "--run-name", f"variant{k}", *toggle,
        ])
        app = TrainingApplication(args)
        app.prepare_training_context()
        app.run_training_and_post(hold_viewer=False)
        pipeline, scene = app.pipeline, app.scene_context
        score = json.loads((app.paths.root / "test_psnr.json").read_text())["psnr_srgb"]
        report = json.loads((app.paths.root / "run_report.json").read_text())
        sweep = json.loads((app.paths.root / "eval_curve.jsonl").read_text())
        assert score == report["quality"]["psnr_srgb"] == sweep["psnr_srgb"]
        scores.append(score)
        if not args.ppisp:
            assert pipeline.buffers.ppisp is None
            assert all("ppisp" not in path for path, _ in pipeline.kernels._kernels)
            continue

        assert scene.test_indices == [0, 4]
        train = stops[scene.train_indices]
        np.testing.assert_allclose(train.mean(axis=0), 0.0, atol=1e-8)
        n = len(scene.train_indices)
        rows = pipeline.ppisp.read_params()
        assert rows.shape == (n + 2, PPISP_PARAMS)
        np.testing.assert_array_equal(rows[n + 1], 0.0)                       # no anchor
        centered = pipeline.ppisp.appearance()["params"]
        saved = json.loads((app.paths.root / "appearance.json").read_text())
        names = [scene.colmapScene.images[i].image_name for i in scene.train_indices]
        assert [photo["name"] for photo in saved["photos"]] == names
        np.testing.assert_allclose([photo["params"] for photo in saved["photos"]], centered, atol=1e-6)
        assert "luminance_difference" in report["quality"]["canonical_brightness"]
        gain = args.ppisp_gauge == "gain"
        if gain:
            # The canonical model is as bright as the average training photo in linear light.
            np.testing.assert_allclose(np.mean(np.exp2(centered[:, 0])), 1.0, atol=2e-6)
            np.testing.assert_allclose(centered[:, 1:].mean(axis=0), 0.0, atol=2e-6)
            np.testing.assert_allclose(centered[:, 0] - centered[:, 0].mean(), train[:, 0], atol=0.25)
            # AdaGrad's steps shrink as it goes: in 650 steps of this small scene the canonical model is left
            # 6.8 % darker than its training photos, Adam 4.0 % (on Charlie, Papi and Paestum both within 1.1 %).
            bound = 0.05 if args.ppisp_optimizer == "adam" else 0.08
            assert abs(report["quality"]["canonical_brightness"]["luminance_difference"]) < bound
        else:
            np.testing.assert_allclose(centered.mean(axis=0), 0.0, atol=2e-6)
            np.testing.assert_allclose(centered[:, :3], train, atol=0.25)
        # The held-out photos are at 0 EV; the gain gauge sits at the training photos' mean gain.
        offset = np.log2(np.mean(np.exp2(train[:, 0]))) if gain else 0.0

        path = app.paths.root / "output.ply"
        assert PlyData.read(path).comments == []
        assert list(path.parent.glob("*.ply")) == [path]
        viewer = TrainingPipeline(gpu_device, scene.width, scene.height, max_splats=32,
                                  max_sort_pairs=1024, viewer_only=True, initial_state=load_ply(path))
        manual_scores = []
        for index in scene.test_indices:
            camera = scene.colmapScene.images[index].camera
            pipeline.render(camera)
            canonical = np.clip(pipeline.read_output_image()[..., :3], 0.0, 1.0)
            target = app.targets.srgb[index]
            manual_scores.append(psnr(canonical, target))
            brightness_ev = np.log2(srgb_to_linear(canonical).mean() / srgb_to_linear(target).mean())
            assert abs(brightness_ev - offset) < 0.15
            viewer.render(camera)
            np.testing.assert_allclose(viewer.read_output_image()[..., :3], canonical, atol=2e-6)
        assert score == pytest.approx(np.mean(manual_scores))
    assert scores[1] >= scores[0] + 4.0, scores
    assert scores[2] >= scores[0] + 2.0, scores
    assert scores[3] >= scores[0] + 2.0, scores


@pytest.mark.parametrize("optimizer", ["adam", "adagrad"])
def test_the_gain_gauge_holds_after_many_sparse_updates(gpu_device, optimizer) -> None:
    """#75: whatever the updates, the mean gain 2^e over the views stays one and the other parameters keep a
    zero mean; the starts and the anchor are where the buffer begins."""
    views = tuple(range(7))
    pipeline = TrainingPipeline(gpu_device, 16, 16, max_splats=1, max_sort_pairs=128, ppisp_views=views,
                                ppisp_config=IspConfig(gauge="gain", colour="chroma", optimizer=optimizer))
    isp = pipeline.ppisp
    rng = np.random.default_rng(11)
    start = rng.normal(0.0, 0.5, (len(views), PPISP_PARAMS)).astype(np.float32)
    anchor = np.zeros(PPISP_PARAMS, np.float32)
    isp.set_start(start, anchor)
    rows = isp.read_params()
    np.testing.assert_array_equal(rows[:len(views)], start)
    np.testing.assert_allclose(rows[len(views), 0], np.mean(np.exp2(start[:, 0].astype(np.float64))), rtol=1e-6)
    fmt = fixed_point_format(pipeline.kernels.session)
    shards = np.zeros(tuple(pipeline.buffers.ppisp.gradients.shape), fmt.dtype)
    for step in range(100, 10_100):
        slot = int(rng.integers(len(views)))
        values = rng.normal(0.0, 200.0, PPISP_PARAMS)
        shards[:] = 0
        if fmt is FIXED_POINT_INT32:
            shards.view(np.float32)[:PPISP_PARAMS] = values
        else:
            shards[:PPISP_PARAMS] = np.round(values * fmt.scale).astype(fmt.dtype)
        pipeline.buffers.ppisp.gradients.storage.copy_from_numpy(shards)
        isp.record_step(slot, step, update=True)
    used = isp.appearance()["params"]
    assert np.abs(used - (start - start.mean(axis=0))).max() > 0.1                # it did move
    rows = isp.read_params()
    exact = np.mean(np.exp2(rows[:len(views), 0].astype(np.float64)))
    np.testing.assert_allclose(rows[len(views), 0], exact, rtol=1e-6)
    np.testing.assert_allclose(rows[len(views), 1:], rows[:len(views), 1:].astype(np.float64).mean(axis=0),
                               atol=1e-6)
