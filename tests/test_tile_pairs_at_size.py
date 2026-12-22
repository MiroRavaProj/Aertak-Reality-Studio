# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The tile pairs of one view at a large training's size, checked stage by stage against numpy (#151).

On an M5 Max a tile with room for 3 million splats asked for 505,588,166 pairs where the same tile asks for 6 to 8
million on Vulkan. The other tests have room for far fewer splats: none runs the third level of the prefix scan.
Each check here names the stage that goes wrong first: the splats, each
splat's tile count, the depth order, the counts in that order, their offsets, the total. Run with -s for the numbers.
"""

from __future__ import annotations

import numpy as np
import pytest

from _pipeline_testkit import TestPipeline
from engine.data.dataset import simple_camera

pytestmark = pytest.mark.gpu

SPLATS, WIDTH, HEIGHT, TILE = 411_317, 1600, 899, 8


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


def _box_tiles(splats: dict[str, np.ndarray], camera) -> np.ndarray:
    """The tiles of the box around each splat's circle of the sphere's widest radius: no splat may touch more."""
    view, proj = np.asarray(camera.view_matrix, np.float64), np.asarray(camera.proj_matrix, np.float64)
    seen = splats["means"].astype(np.float64) @ view[:3, :3].T + view[:3, 3]
    z = seen[:, 2]
    front = z > 0.0
    z = np.where(front, z, 1.0)
    focal = np.array([proj[0, 0] * WIDTH, proj[1, 1] * HEIGHT]) / 2
    centre = seen[:, :2] / z[:, None] * focal + (proj[:2, 2] + 1) * np.array([WIDTH, HEIGHT]) / 2
    slope = np.minimum(np.abs(seen[:, :2] / z[:, None]), 1.3 * np.array([WIDTH, HEIGHT]) / 2 / np.abs(focal))
    sigma = np.exp(splats["log_scales"][:, :1].astype(np.float64)) / z[:, None] * np.abs(focal) * np.sqrt(1 + slope ** 2)
    radius = np.sqrt(2 * np.log(255 * 0.1) * (sigma ** 2 + 0.3)) + 1.0
    size = np.array([WIDTH, HEIGHT])
    lo, hi = np.clip(centre - radius, 0, size), np.clip(centre + radius, 0, size)
    tiles = np.where(hi > lo, np.floor(hi / TILE) - np.floor(lo / TILE) + 1, 0)
    return np.where(front, tiles.prod(axis=1), 0).astype(np.int64)


@pytest.mark.parametrize("room", [1_000_000, 3_000_000, 6_000_000])
def test_a_large_view_asks_for_the_pairs_its_splats_touch(gpu_device, room) -> None:
    splats = _splats()
    camera = simple_camera(WIDTH, HEIGHT, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0), fovy_degrees=45.0)
    pipeline = TestPipeline(gpu_device, WIDTH, HEIGHT, max_splats=room, max_sort_pairs=18_000_000, viewer_only=True)
    pipeline.set_gaussians(**splats)
    box, raster = _box_tiles(splats, camera), pipeline.buffers.raster

    def words(tensor, count: int) -> np.ndarray:
        return tensor.storage.to_numpy().view(np.uint32)[:count].astype(np.int64)

    for view in range(3):
        pipeline.render(camera)
        records = pipeline.primitives.read()
        assert len(records) == SPLATS
        assert (records["mean"] == splats["means"]).all() and (records["log_scale"] == splats["log_scales"]).all()
        counts = words(raster.tile_count_per_gaussian, room)
        order = words(raster.depth_sort.values, SPLATS)
        ranked, offsets = words(raster.tile_count_by_depth, room), words(raster.pair_offset_by_depth, room)
        asked = int(words(pipeline.buffers.sort.stats, 1)[0])
        print(f"[pairs] room {room:,}, view {view}: {asked:,} asked, {counts.sum():,} counted, {ranked.sum():,} in "
              f"order, {(counts > 0).sum():,} visible, {(counts > 20_000).sum():,} over the whole picture, "
              f"box {box.sum():,}, over their box {(counts[:SPLATS] > box).sum():,}", flush=True)
        assert (counts[:SPLATS] <= box).all(), "a splat counts more tiles than its box holds"
        assert (counts[SPLATS:] == 0).all(), "a slot past the last splat counts tiles"
        assert (np.sort(order) == np.arange(SPLATS)).all(), "the depth order lost or repeated a splat"
        assert (ranked[:SPLATS] == counts[order]).all() and (ranked[SPLATS:] == 0).all(), "counts in depth order"
        assert (offsets == np.cumsum(ranked) - ranked).all(), "the scanned offsets"
        assert asked == counts.sum(), "the scan's total"
        assert 1_000_000 < asked < 18_000_000
