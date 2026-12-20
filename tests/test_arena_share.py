# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The densification scratch arena lives in the raster checkpoints' buffer (#121). That is safe because every
step's forward pass writes each checkpoint its backward pass reads: whatever densification, a Morton reorder or a
compaction left there between steps never reaches training."""

from __future__ import annotations

import numpy as np
import pytest
from test_pair_growth import _camera, _pipeline


@pytest.mark.gpu
def test_scratch_arena_lives_in_the_raster_checkpoints(gpu_device) -> None:
    b = _pipeline(gpu_device, 1 << 14).buffers
    arena = b.densification.scratch_arena
    assert arena.buffer is b.raster.raster_checkpoints
    assert b.raster.raster_checkpoints.storage.size >= arena.capacity_bytes


@pytest.mark.gpu
def test_a_step_reads_no_checkpoint_it_did_not_write(gpu_device) -> None:
    from engine.config.config import AdamLRs

    lrs = AdamLRs(mean=1e-3, scale=5e-3, rot=1e-3, opacity=2.5e-2, color=2.5e-3)
    clean, poisoned = _pipeline(gpu_device, 1 << 14), _pipeline(gpu_device, 1 << 14)
    checkpoints = poisoned.buffers.raster.raster_checkpoints.storage
    for k in range(4):
        poisoned.device.wait_for_idle()
        checkpoints.copy_from_numpy(np.full(checkpoints.size // 4, 0xFFFFFFFF, np.uint32))  # what the arena leaves
        for p in (clean, poisoned):
            p.train_step(_camera(k), lrs=lrs)
    for p in (clean, poisoned):
        p.device.wait_for_idle()
    assert np.array_equal(poisoned.primitives.read(), clean.primitives.read())


@pytest.mark.gpu
def test_the_arena_follows_the_checkpoints_when_pairs_grow(gpu_device) -> None:
    p = _pipeline(gpu_device, 1 << 12)
    p.grow_sort_pairs(1 << 15)
    b = p.buffers
    assert b.densification.scratch_arena.buffer is b.raster.raster_checkpoints
    assert b.raster.raster_checkpoints.storage.size >= b.densification.scratch_arena.capacity_bytes
