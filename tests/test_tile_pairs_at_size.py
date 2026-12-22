# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The tile pairs of one view at a large training's size, checked stage by stage against numpy (#151).

On an M5 Max a tile with room for 3 million splats asked for 505,588,166 pairs where the same tile asks for 6 to 8
million on Vulkan. No other test has room for enough splats to run the third level of the prefix scan. The checks
follow the pairs' own order, so the first to fail names the stage: the clusters culled, each splat's tile count, the
depth order, the counts in that order, their offsets, the total. Once in the viewer's pipeline, on splats that stay as
they are, and once in the trainer itself, on splats that every step moves. Run with -s for the numbers.
"""

from __future__ import annotations

import numpy as np
import pytest

from _pipeline_testkit import TestPipeline
from engine.backend.compute.execution import CLUSTER_SIZE
from engine.data.dataset import simple_camera
from engine.frontend.app import TrainingApplication
from engine.frontend.cli import build_parser
from engine.frontend.factory import TrainingPipeline

pytestmark = pytest.mark.gpu

SPLATS, WIDTH, HEIGHT, TILE = 411_317, 1600, 899, 8
TRAIN_ROOM, UNREAD_STEPS, READ_STEPS = 3_000_000, 6, 4


def _splats() -> dict[str, np.ndarray]:
    """Round splats in front of and behind the camera, with the spread of sizes a landscape's first points have."""
    rng = np.random.default_rng(151)
    depth = np.exp(rng.uniform(np.log(20.0), np.log(4000.0), SPLATS)) * np.where(rng.random(SPLATS) < 0.2, -1.0, 1.0)
    means = np.stack([rng.uniform(-1.2, 1.2, SPLATS) * depth, rng.uniform(-0.8, 0.8, SPLATS) * depth, depth], axis=1)
    size = np.abs(depth) * np.exp(rng.normal(np.log(0.003), 0.8, SPLATS))
    return dict(means=means.astype(np.float32),
                log_scales=np.repeat(np.log(size)[:, None], 3, axis=1).astype(np.float32),
                rot_quats=np.tile(np.array([1, 0, 0, 0], np.float32), (SPLATS, 1)),
                opacities=np.full(SPLATS, 0.1, np.float32),
                color_logits=np.zeros((SPLATS, 3), np.float32))


def _box_tiles(records: np.ndarray, camera) -> np.ndarray:
    """The tiles of the box around each splat's circle of the sphere's widest radius: no splat may touch more."""
    view, proj = np.asarray(camera.view_matrix, np.float64), np.asarray(camera.proj_matrix, np.float64)
    seen = records["mean"].astype(np.float64) @ view[:3, :3].T + view[:3, 3]
    z = seen[:, 2]
    front = z > 0.0
    z = np.where(front, z, 1.0)
    focal = np.array([proj[0, 0] * WIDTH, proj[1, 1] * HEIGHT]) / 2
    centre = seen[:, :2] / z[:, None] * focal + (proj[:2, 2] + 1) * np.array([WIDTH, HEIGHT]) / 2
    slope = np.minimum(np.abs(seen[:, :2] / z[:, None]), 1.3 * np.array([WIDTH, HEIGHT]) / 2 / np.abs(focal))
    widest = np.exp(records["log_scale"].astype(np.float64).max(axis=1, keepdims=True))
    sigma = widest / z[:, None] * np.abs(focal) * np.sqrt(1 + slope ** 2)
    alpha = 1 / (1 + np.exp(-records["opacity"].astype(np.float64).reshape(-1, 1)))
    radius = np.sqrt(2 * np.log(np.maximum(255 * alpha, 1.0)) * (sigma ** 2 + 0.3)) + 1.0
    size = np.array([WIDTH, HEIGHT])
    lo, hi = np.clip(centre - radius, 0, size), np.clip(centre + radius, 0, size)
    tiles = np.where(hi > lo, np.floor(hi / TILE) - np.floor(lo / TILE) + 1, 0)
    return np.where(front, tiles.prod(axis=1), 0).astype(np.int64)


def _check_pairs(pipeline, records: np.ndarray, camera, label: str) -> tuple[int, int]:
    """Read back every stage of the last view, which drew ``records``: the pairs it counted, the most asked so far."""
    raster, n, room = pipeline.buffers.raster, len(records), pipeline.max_splats

    def words(tensor, count: int) -> np.ndarray:
        return tensor.storage.to_numpy().view(np.uint32)[:count].astype(np.int64)

    counts, box = words(raster.tile_count_per_gaussian, room), _box_tiles(records, camera)
    order = words(raster.depth_sort.values, n)
    ranked, offsets = words(raster.tile_count_by_depth, room), words(raster.pair_offset_by_depth, room)
    asked = int(words(pipeline.buffers.sort.stats, 1)[0])
    finite = np.logical_and.reduce([np.isfinite(records[f]).reshape(n, -1).all(axis=1) for f in records.dtype.names])
    print(f"[pairs] {label}: {asked:,} asked at most so far, {counts.sum():,} counted, {ranked.sum():,} in order, "
          f"{(counts > 0).sum():,} visible, {(counts > 20_000).sum():,} over the whole picture, box {box.sum():,}, "
          f"over their box {(counts[:n] > box).sum():,}, not finite {(~finite).sum():,}", flush=True)
    assert finite.all(), "splats that are not finite"
    if pipeline.raster_config.cluster_cull:
        culled = words(raster.cluster_visible, (n + CLUSTER_SIZE - 1) // CLUSTER_SIZE) == 0
        assert (counts[:n][culled[np.arange(n) // CLUSTER_SIZE]] == 0).all(), "a splat of a culled cluster counts tiles"
    assert (counts[:n] <= box).all(), "a splat counts more tiles than its box holds"
    assert (counts[n:] == 0).all(), "a slot past the last splat counts tiles"
    assert (np.sort(order) == np.arange(n)).all(), "the depth order lost or repeated a splat"
    assert (ranked[:n] == counts[order]).all() and (ranked[n:] == 0).all(), "counts in depth order"
    assert (offsets == np.cumsum(ranked) - ranked).all(), "the scanned offsets"
    return int(counts.sum()), asked


@pytest.mark.parametrize("room", [1_000_000, 3_000_000, 6_000_000])
def test_a_large_view_asks_for_the_pairs_its_splats_touch(gpu_device, room) -> None:
    splats = _splats()
    camera = simple_camera(WIDTH, HEIGHT, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0), fovy_degrees=45.0)
    pipeline = TestPipeline(gpu_device, WIDTH, HEIGHT, max_splats=room, max_sort_pairs=18_000_000, viewer_only=True)
    pipeline.set_gaussians(**splats)
    for view in range(3):
        pipeline.render(camera)
        records = pipeline.primitives.read()
        assert len(records) == SPLATS
        assert (records["mean"] == splats["means"]).all() and (records["log_scale"] == splats["log_scales"]).all()
        counted, asked = _check_pairs(pipeline, records, camera, f"room {room:,}, view {view}")
        assert asked == counted, "the scan's total"
        assert 1_000_000 < asked < 18_000_000


def _write_scene(root, views: int = 8):
    """A rough ground below a row of cameras, with a few points strewn far beyond it, as in an aerial survey's
    alignment; blurred noise as photos."""
    import cv2

    rng = np.random.default_rng(7)
    sparse, images = root / "sparse" / "0", root / "images"
    sparse.mkdir(parents=True)
    images.mkdir()
    cameras, poses = [], []
    for i in range(1, views + 1):
        cameras.append(f"{i} PINHOLE {WIDTH} {HEIGHT} 1085 1085 {WIDTH / 2} {HEIGHT / 2}")
        poses += [f"{i} 1 0 0 0 {2.0 * i} 0 0 {i} {i}.png", "0.0 0.0 -1"]
        noise = rng.integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        cv2.imwrite(str(images / f"{i}.png"), cv2.GaussianBlur(noise, (9, 9), 0))
    means = np.stack([rng.uniform(-150, 150, SPLATS), rng.uniform(-90, 90, SPLATS), rng.normal(100, 1, SPLATS)], axis=1)
    far = rng.random(SPLATS) < 0.03
    means[far] *= np.exp(rng.uniform(0, np.log(30), (int(far.sum()), 1)))
    colours = rng.integers(0, 256, (SPLATS, 3))
    (sparse / "cameras.txt").write_text("\n".join(cameras) + "\n")
    (sparse / "images.txt").write_text("\n".join(poses) + "\n")
    (sparse / "points3D.txt").write_text("\n".join(
        f"{k} {x:.4f} {y:.4f} {z:.4f} {r} {g} {b} 0.5 0"
        for k, ((x, y, z), (r, g, b)) in enumerate(zip(means, colours, strict=True))) + "\n")
    return root


def test_the_trainer_asks_for_the_pairs_its_splats_touch(gpu_device, tmp_path, monkeypatch) -> None:
    """The app's own training steps, with the gradient sums of the device: the first ones run on without a wait, as
    in a real run, and the most pairs any of them asked for shows in the statistics; the last ones are read back."""
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args([
        "--scene", str(_write_scene(tmp_path / "scene")), "--no-viewer", "--iters", str(UNREAD_STEPS + READ_STEPS),
        "--max-splats", str(TRAIN_ROOM), "--sh-degree", "1", "--seed", "3", "--no-evaluation",
        "--no-write-ground-truths", "--preview-every", "0", "--densify-mode", "structure_aware",
        "--downsample", "1", "--image-residency", "gpu"])
    monkeypatch.setattr("engine.frontend.app.create_training_device", lambda _args: gpu_device)
    monkeypatch.setattr("engine.frontend.app.available_bytes", lambda *_: None)
    train_step, seen = TrainingPipeline.train_step, []

    def checked_step(self, camera, **kwargs) -> None:
        read = self.iteration >= UNREAD_STEPS
        if read:
            self.runtime.wait_for_idle()
            records = self.primitives.read()
        train_step(self, camera, **kwargs)
        if read:
            self.runtime.wait_for_idle()
            seen.append(_check_pairs(self, records, camera, f"training step {self.iteration}"))

    monkeypatch.setattr(TrainingPipeline, "train_step", checked_step)
    app = TrainingApplication(args)
    app.prepare_training_context()
    try:
        assert app.pipeline.frame == (WIDTH, HEIGHT) and app.pipeline.max_splats == TRAIN_ROOM
        assert app.pipeline.raster_config.cluster_cull
        app.build_training_loop().launch_training_loop()
    finally:
        app.runtime.artifacts.close_all()
    assert len(seen) == READ_STEPS
    most = max(counted for counted, _ in seen)
    assert 1_000_000 < most
    assert most <= seen[-1][1] < 2 * most, "a step asked for far more pairs than its splats touch"
