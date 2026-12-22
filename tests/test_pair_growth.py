# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Tile-pair capacity that grows during training (#120): when a view needed most of the capacity, the pair
buffers get room before a later view drops pairs, and a grown pipeline trains exactly like one that had the
room from the start."""

from __future__ import annotations

import numpy as np
import pytest

from engine.backend.render.pipeline import MAX_SORT_PAIRS, next_sort_pairs


def test_capacity_grows_only_past_ninety_percent() -> None:
    kw = {"num_tiles": 100, "max_splats": 1000, "headroom_bytes": None}
    assert next_sort_pairs(0, 1000, **kw) == 1000
    assert next_sort_pairs(900, 1000, **kw) == 1000
    assert next_sort_pairs(901, 1000, **kw) == 1127          # 1.25 x the peak, rounded up
    assert next_sort_pairs(5000, 1000, **kw) == 6250         # a view that already overflowed
    assert next_sort_pairs(MAX_SORT_PAIRS, MAX_SORT_PAIRS - 1, **kw) == MAX_SORT_PAIRS


def test_growth_stays_within_free_memory() -> None:
    from engine.backend.memory.buffers import pair_buffer_bytes

    kw = {"num_tiles": 100, "max_splats": 1000}
    base = pair_buffer_bytes(1000, 100, 1000)
    full = next_sort_pairs(2000, 1000, headroom_bytes=None, **kw)
    limited = next_sort_pairs(2000, 1000, headroom_bytes=(pair_buffer_bytes(full, 100, 1000) - base) // 3, **kw)
    assert 1000 < limited < full
    assert pair_buffer_bytes(limited, 100, 1000) - base <= (pair_buffer_bytes(full, 100, 1000) - base) // 3
    assert next_sort_pairs(2000, 1000, headroom_bytes=0, **kw) == 1000


def _pipeline(gpu_device, max_sort_pairs: int):
    from _gpu_testkit import exact_sums
    from _pipeline_testkit import TestPipeline
    from engine.config.config import LossConfig

    p = TestPipeline(device=gpu_device, width=64, height=48, max_splats=512, max_sort_pairs=max_sort_pairs,
                     loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
                     slang_session=exact_sums(gpu_device))
    rng = np.random.default_rng(3)
    n = 400
    p.set_primitive_from_numpy(
        means=(rng.uniform(-1.0, 1.0, (n, 3)) * [1.0, 0.8, 0.5] + [0.0, 0.0, 4.0]).astype(np.float32),
        log_scales=np.log(rng.uniform(0.05, 0.3, (n, 3))).astype(np.float32),
        rot_quats=rng.normal(size=(n, 4)).astype(np.float32),
        opacities=rng.uniform(-1.0, 2.0, n).astype(np.float32),
        color_logits=rng.uniform(-1.5, 1.5, (n, 3)).astype(np.float32))
    p.targets.set_image(rng.uniform(0.0, 1.0, (48, 64, 3)).astype(np.float32))
    return p


def _camera(k: int):
    from engine.data.dataset import simple_camera

    return simple_camera(64, 48, eye=(0.3 * k - 0.4, -0.2, 0.0), target=(0.0, 0.0, 4.0), fovy_degrees=55.0)


@pytest.mark.gpu
def test_pair_buffer_bytes_match_the_allocation(gpu_device) -> None:
    from engine.backend.memory import buffers

    module = _pipeline(gpu_device, 4096).shared_data_module
    shape = {"max_splats": 5000, "width": 640, "height": 480}
    small = buffers.estimate_allocation_bytes(module, max_sort_pairs=40_000, **shape)
    large = buffers.estimate_allocation_bytes(module, max_sort_pairs=90_000, **shape)
    tiles = 40 * 30
    assert large - small == (buffers.pair_buffer_bytes(90_000, tiles, 5000)
                             - buffers.pair_buffer_bytes(40_000, tiles, 5000))


@pytest.mark.gpu
def test_grown_pipeline_trains_like_one_with_room(gpu_device) -> None:
    from engine.config.config import AdamLRs

    lrs = AdamLRs(mean=1e-3, scale=5e-3, rot=1e-3, opacity=2.5e-2, color=2.5e-3)
    roomy = _pipeline(gpu_device, 1 << 14)
    roomy.rasterize(_camera(0))
    roomy.device.wait_for_idle()
    needed, dropped = (int(v) for v in roomy.buffers.sort.stats.storage.to_numpy().view(np.uint32))
    assert dropped == 0 and needed > 300

    tight = _pipeline(gpu_device, needed // 2)
    tight.rasterize(_camera(0))
    tight.device.wait_for_idle()
    peak, dropped = (int(v) for v in tight.buffers.sort.stats.storage.to_numpy().view(np.uint32))
    assert peak == needed and dropped == 1           # the view needed twice the room it had

    grown = next_sort_pairs(peak, tight.max_sort_pairs, num_tiles=tight.buffers.num_tiles,
                            max_splats=tight.max_splats, headroom_bytes=None)
    assert grown >= needed
    tight.grow_sort_pairs(grown)
    assert tight.max_sort_pairs == grown == tight.buffers.sort.capacity

    for p in (roomy, tight):
        for k in range(4):
            p.train_step(_camera(k), lrs=lrs)
        p.device.wait_for_idle()
    assert np.array_equal(tight.primitives.read(), roomy.primitives.read())
    _, dropped = (int(v) for v in tight.buffers.sort.stats.storage.to_numpy().view(np.uint32))
    assert dropped == 1                              # no step after the growth dropped a pair


@pytest.mark.gpu
def test_each_step_leaves_its_sort_statistics_readable(gpu_device) -> None:
    from engine.config.config import AdamLRs

    p = _pipeline(gpu_device, 1 << 14)
    assert p.sort_stats_of_step(0) is None
    for k in range(3):
        p.train_step(_camera(k), lrs=AdamLRs())
    p.device.wait_for_idle()
    now = tuple(int(v) for v in p.buffers.sort.stats.storage.to_numpy().view(np.uint32))
    assert p.sort_stats_of_step(0) == now          # the last step's copy: the statistics as they are
    assert p.sort_stats_of_step(2)[0] <= now[0]    # the first step's: the peak can only have grown since
    assert p.sort_stats_of_step(3) is None         # no step before the first
