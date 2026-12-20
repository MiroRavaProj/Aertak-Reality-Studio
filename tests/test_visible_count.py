# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The count of splats a view sees, and the most any view saw (#119 #122)."""

from __future__ import annotations

import numpy as np

from _pipeline_testkit import TestPipeline
from engine.data.dataset import simple_camera


def test_visible_count_is_the_splats_with_tiles(gpu_device) -> None:
    n = 3000  # more than one 256-thread group, so the per-wave adds from several groups are summed
    rng = np.random.default_rng(0)
    means = np.zeros((n, 3), dtype=np.float32)
    means[:, 0] = rng.uniform(-3.0, 3.0, n)   # the view at x = 0 sees about a third
    means[:, 1] = rng.uniform(-0.5, 0.5, n)
    means[:, 2] = 5.0
    pipeline = TestPipeline(device=gpu_device, width=128, height=128, max_splats=4096)
    pipeline.set_primitive_from_numpy(
        means=means, log_scales=np.log(np.full((n, 3), 0.01, np.float32)),
        rot_quats=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
        opacities=np.full(n, 0.8, np.float32), color_logits=np.zeros((n, 3), np.float32))
    stats = pipeline.buffers.raster.visible_stats.storage

    def view(x: float) -> tuple[int, int, int]:
        cam = simple_camera(width=128, height=128, eye=(x, 0.0, 0.0), target=(x, 0.0, 1.0))
        pipeline.rasterize(cam)
        pipeline.device.wait_for_idle()
        tiles = pipeline.buffers.raster.tile_count_per_gaussian.storage.to_numpy().view(np.uint32)[:n]
        current, peak = (int(v) for v in stats.to_numpy().view(np.uint32))
        return int((tiles > 0).sum()), current, peak

    wide, current, peak = view(0.0)
    assert 0 < wide < n
    assert current == wide and peak == wide

    edge, current, peak = view(2.5)          # the edge of the strip: fewer splats in view
    assert 0 < edge < wide
    assert current == edge                   # reset for each view
    assert peak == wide                      # the most any view saw

    none, current, peak = view(50.0)         # nothing in view
    assert none == 0 and current == 0 and peak == wide
