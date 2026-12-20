# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""A model without GPS has no units: training must give the same result at any size (#105).

The same small scene is trained at its own size and scaled. Every length the trainer uses must follow
the scene extent: the position learning rate and the size thresholds always did; the near plane, the
3D filter's nearest camera and the fixed-point unit of the position gradient now do too.
"""

from __future__ import annotations

import numpy as np
import pytest

from engine.config.config import MIP_MIN_DEPTH_PER_EXTENT, NEAR_PER_EXTENT
from engine.config.resolve import RunConfig
from engine.frontend.app import TrainingApplication
from engine.frontend.cli import build_parser
from engine.frontend.evaluation.evaluation import eval_test_psnr_srgb
from engine.frontend.factory import TrainingPipeline


def _write_scene(root, scale: float, views: int = 8, size: int = 192, points: int = 8_000):
    """A small textured scene seen by a row of cameras, with every length multiplied by scale."""
    import cv2

    rng = np.random.default_rng(11)
    sparse, images = root / "sparse" / "0", root / "images"
    sparse.mkdir(parents=True)
    images.mkdir()
    cameras, poses = ["# cameras"], ["# images"]
    texture = cv2.GaussianBlur(rng.integers(0, 256, (size, size * 2, 3), dtype=np.uint8), (5, 5), 0)
    for i in range(1, views + 1):
        cameras.append(f"{i} PINHOLE {size} {size} {size} {size} {size / 2} {size / 2}")
        poses.append(f"{i} 1 0 0 0 {0.2 * i * scale:.9g} 0 0 {i} {i}.png")
        poses.append("0.0 0.0 -1")
        shift = 12 * i   # one wall seen from a moving camera: the views agree with each other
        cv2.imwrite(str(images / f"{i}.png"), texture[:, shift:shift + size])
    (sparse / "cameras.txt").write_text("\n".join(cameras) + "\n")
    (sparse / "images.txt").write_text("\n".join(poses) + "\n")
    xyz = rng.uniform([-1.8, -0.6, 2.0], [0.2, 0.6, 2.4], (points, 3)) * scale
    rgb = rng.integers(0, 256, (points, 3))
    rows = ["# points"] + [f"{k} {x:.9g} {y:.9g} {z:.9g} {r} {g} {b} 0.5 0"
                           for k, ((x, y, z), (r, g, b)) in enumerate(zip(xyz, rgb, strict=True))]
    (sparse / "points3D.txt").write_text("\n".join(rows) + "\n")
    return root


def _train(device, scene, seed: int, monkeypatch,
           opacity: tuple[str, ...] = ()) -> tuple[float, int, np.ndarray, float, int]:
    args = build_parser().parse_args([
        "--scene", str(scene), "--no-viewer", "--iters", "300", "--max-splats", "400000",
        "--sh-degree", "0", "--seed", str(seed), "--eval-holdout-stride", "4",
        "--no-write-ground-truths", "--preview-every", "0",
        "--densify-mode", "simple", "--densify-from", "50", "--densify-to", "250",
        "--densify-every", "50", "--grad-thresh", "0.0001", *opacity,
    ])
    monkeypatch.setattr("engine.frontend.app.create_training_device", lambda _args: device)
    monkeypatch.setattr("engine.frontend.app.available_bytes", lambda *_: None)
    monkeypatch.setattr("engine.frontend.factory.TrainingPipeline",
                        lambda **kwargs: TrainingPipeline(max_sort_pairs=1 << 20, **kwargs))
    app = TrainingApplication(args)
    app.prepare_training_context()
    try:
        app.build_training_loop().launch_training_loop()
        pipeline = app.pipeline
        pipeline.runtime.wait_for_idle()
        context = app._sceneContext
        psnr, count = eval_test_psnr_srgb(pipeline, context.colmapScene, context.test_indices,
                                          app._targets.srgb)
        means = pipeline.primitives.read()["mean"][:count].astype(np.float64)
        return psnr, count, means, float(context.extent), int(context.initial_gaussian_count)
    finally:
        app.runtime.artifacts.close_all()


SEEDS = tuple(range(5, 13))   # Eight: with fewer, the seeds' noise alone could fail the checks (#114).
# The opacity method the scale test trains with. The position check needs a quiet median, and only resets give
# one: under the default regularizer and dead-splat test (#110) which faint splats die varies from seed to seed,
# and one run's median moves by about 3 % of the extent between seeds, ten times as much (#110). It keeps the
# densification its limits were measured with: threshold growth, the 3DGS split and no pruning of unseen splats.
RESETS = ("--opacity-control", "reset", "--densify-growth", "threshold", "--split-rule", "3dgs",
          "--dead-after-epochs", "0")
_trained: dict[tuple[float, tuple[str, ...]], tuple[float, float, np.ndarray, float, float]] = {}


def _trained_at(device, scale: float, root, monkeypatch,
                opacity: tuple[str, ...] = RESETS) -> tuple[float, float, np.ndarray, float, float]:
    """Over SEEDS: the mean PSNR, splat count and median splat position (#114), the extent and the mean initial
    splat count, at one scale and opacity method."""
    if (scale, opacity) not in _trained:
        scene = _write_scene(root / f"x{scale}-{len(opacity)}", scale)
        runs = [_train(device, scene, seed, monkeypatch, opacity) for seed in SEEDS]
        _trained[scale, opacity] = (float(np.mean([r[0] for r in runs])), float(np.mean([r[1] for r in runs])),
                                    np.mean([np.median(r[2], axis=0) for r in runs], axis=0), runs[0][3],
                                    float(np.mean([r[4] for r in runs])))
    return _trained[scale, opacity]


@pytest.mark.parametrize("scale", [2.0, 0.01, 1000.0])
def test_a_scaled_scene_trains_the_same(gpu_device, scale, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    psnr_1, count_1, centre_1, extent_1, _ = _trained_at(gpu_device, 1.0, tmp_path, monkeypatch)
    psnr_s, count_s, centre_s, extent_s, _ = _trained_at(gpu_device, scale, tmp_path, monkeypatch)
    assert extent_s == pytest.approx(scale * extent_1, rel=1e-5)
    assert count_1 > 10 * 8_000, "densification should have added splats"
    # One run's held-out PSNR varies by about 0.15 dB between seeds and its splat count by 0.4 %. Over three
    # seeds the means of two scales differed by up to 0.46 dB and 1.2 %, over eight by at most 0.21 dB and 0.5 %.
    # Before #105, at x0.01 the Mip-Splatting compensation underflowed and the count fell by a third.
    assert psnr_s == pytest.approx(psnr_1, abs=0.25), f"PSNR {psnr_1:.3f} at x1, {psnr_s:.3f} at x{scale}"
    assert count_s == pytest.approx(count_1, rel=0.01), f"{count_1:.0f} splats at x1, {count_s:.0f} at x{scale}"
    # Scaled back, the splats sit where the unscaled training put them. One run's median moves by about 0.5 % of
    # the extent between seeds, and float rounding alone sends two scales of one seed that far apart, so the
    # check takes the mean of every seed's median: over eight seeds at most 0.36 of the limit (#114).
    assert np.abs(centre_s / scale - centre_1).max() < 0.01 * extent_1, \
        f"median {centre_1} at x1, {centre_s / scale} at x{scale} scaled back"


@pytest.mark.parametrize("scale", [2.0, 0.01, 1000.0])
def test_the_default_opacity_method_trains_the_same_at_any_size(gpu_device, scale, tmp_path, monkeypatch) -> None:
    """The default training, with the opacity regularizer, the dead-splat test and recycling (#110, #69), at any size.

    PSNR and count keep test_a_scaled_scene_trains_the_same's limits: over eight seeds they agreed to 0.12 dB and
    0.7 %. Its position check is left out here: with dead splats removed one run's median moves by 3 % of the
    extent between seeds, and the 1.001x control missed the limit as often as 1000x did, so the check would
    measure that noise and not the size. The median of the opaque splats alone moved even more. Both methods
    share every length the position depends on, which the test with resets checks."""
    monkeypatch.chdir(tmp_path)
    psnr_1, count_1, _, extent_1, initial_1 = _trained_at(gpu_device, 1.0, tmp_path, monkeypatch, opacity=())
    psnr_s, count_s, _, extent_s, _ = _trained_at(gpu_device, scale, tmp_path, monkeypatch, opacity=())
    assert extent_s == pytest.approx(scale * extent_1, rel=1e-5)
    # Recycling turns the dead splats into the splits, so on this small scene, where many of the random seed
    # points die, the count grows only by what is over the threshold beyond them: 1.07 times the initial splats.
    # Without densification it would shrink, as the dead splats are pruned.
    assert count_1 > initial_1, f"densification should have added splats: {initial_1:.0f} -> {count_1:.0f}"
    assert psnr_s == pytest.approx(psnr_1, abs=0.25), f"PSNR {psnr_1:.3f} at x1, {psnr_s:.3f} at x{scale}"
    assert count_s == pytest.approx(count_1, rel=0.01), f"{count_1:.0f} splats at x1, {count_s:.0f} at x{scale}"


def test_stereo_seeds_sit_in_the_same_place_at_any_size(tmp_path) -> None:
    """The scene's cameras are evenly spaced, so two neighbours tie as stereo partners. Float rounding chose
    one at x1 and the other at x1000, and moved the seed median by 7 % of the extent (#114)."""
    from engine.data.colmap import load_colmap
    from engine.data.stereo import seed_from_stereo

    seeds = {}
    for scale in (1.0, 1000.0):
        dataset = load_colmap(str(_write_scene(tmp_path / f"x{scale}", scale)))
        before = len(dataset.initial_points["means"])
        train = [i for i in range(len(dataset.images)) if i % 4 != 0]   # --eval-holdout-stride 4
        assert seed_from_stereo(dataset, train) > 1_000
        seeds[scale] = (dataset.initial_points["means"][before:] / scale, dataset.scene_extent / scale)
    (seeds_1, extent), (seeds_s, _) = seeds[1.0], seeds[1000.0]
    assert len(seeds_s) == pytest.approx(len(seeds_1), rel=0.01)
    assert np.abs(np.median(seeds_s, axis=0) - np.median(seeds_1, axis=0)).max() < 0.01 * extent


def test_near_lengths_follow_the_scene_extent() -> None:
    args = build_parser().parse_args(["--scene", "unused"])
    for extent in (0.5, 100.0, 2.0e6):
        assert RunConfig.from_args(args, extent).raster.z_near_cull == pytest.approx(NEAR_PER_EXTENT * extent)
    explicit = build_parser().parse_args(["--scene", "unused", "--z-near-cull", "0.25"])
    assert RunConfig.from_args(explicit, 2.0e6).raster.z_near_cull == 0.25
    # At an extent of 100 the old absolute values hold, so ordinary scenes train as before.
    assert NEAR_PER_EXTENT * 100.0 == pytest.approx(0.01)
    assert MIP_MIN_DEPTH_PER_EXTENT * 100.0 == pytest.approx(0.2)
