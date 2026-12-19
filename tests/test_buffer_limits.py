# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Size limits of one buffer and of one sort (#99), and the pair sort's high key words (#100)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import slangpy as spy
from _pipeline_testkit import TestPipeline

from engine.backend.compute import execution
from engine.common import limits
from engine.backend.memory import budget, buffers
from engine.backend.render.pipeline import default_sort_pairs, estimate_pipeline_largest_buffer
from engine.config import validation
from engine.frontend.app import TrainingApplication

GIB = budget.GIB


def test_default_sort_pairs_stay_within_one_dispatch() -> None:
    assert limits.MAX_SORT_PAIRS == limits.MAX_DISPATCH_GROUPS * execution.RADIX_PART_SIZE == 134_215_680
    assert default_sort_pairs(40_000_000) == limits.MAX_SORT_PAIRS
    assert default_sort_pairs(20_000_000) == 120_000_000
    assert validation.MAX_SORT_PAIRS is limits.MAX_SORT_PAIRS


def _planner(device_type: spy.DeviceType) -> SimpleNamespace:
    return SimpleNamespace(device=SimpleNamespace(info=SimpleNamespace(type=device_type)))


def _adam_rest_fp32(capacity: int) -> tuple[str, int]:
    return ("sh.adam_rest", 360 * capacity)     # SH3, fp32 moments: 45 floats x (m, v)


def test_capacity_stays_within_what_one_buffer_may_hold(capsys) -> None:
    fit = TrainingApplication._fit_buffer_limit
    vulkan, d3d12 = _planner(spy.DeviceType.vulkan), _planner(spy.DeviceType.d3d12)
    assert fit(vulkan, 30_000_000, _adam_rest_fp32, 1000) == (4 * GIB - 1) // 360 == 11_930_464
    said = capsys.readouterr().out
    assert "sh.adam_rest would be 10.1 GiB, above the 4 GiB one buffer may have on Vulkan" in said
    assert fit(d3d12, 30_000_000, _adam_rest_fp32, 1000) == (2 * GIB - 1) // 360
    assert "2 GiB one buffer may have on Direct3D 12" in capsys.readouterr().out
    assert fit(_planner(spy.DeviceType.metal), 30_000_000, _adam_rest_fp32, 1000) == 11_930_464
    assert "on Metal" in capsys.readouterr().out
    assert fit(vulkan, 10_000_000, _adam_rest_fp32, 1000) == 10_000_000 and not capsys.readouterr().out
    with pytest.raises(RuntimeError, match="too many for one graphics buffer"):
        fit(vulkan, 30_000_000, _adam_rest_fp32, 12_000_000)


class _Labels(buffers._AllocationCounter):
    """The allocation recipe's buffers by label, without allocating."""

    def __init__(self, width: int, height: int) -> None:
        super().__init__(width, height)
        self.sizes: dict[str, int] = {}

    def typed_buffer(self, label, dtype, *shape):
        made = super().typed_buffer(label, dtype, *shape)
        self.sizes[label] = made.storage.size
        return made


def test_pair_sort_high_words_are_one_per_splat(gpu_device) -> None:
    """The tile pairs sort on 32-bit keys; only the Morton reorder's 64-bit keys, one per splat, need keys_hi."""
    module = TestPipeline(device=gpu_device, width=16, height=16, max_splats=8).shared_data_module
    shape = {"width": 64, "height": 64, "max_splats": 1000, "max_sort_pairs": 6000, "sh_rest_floats": 0}
    training, viewer = _Labels(64, 64), _Labels(64, 64)
    buffers.allocate(device=None, shared_data_module=module, _allocator=training, **shape)
    buffers.allocate_viewer(device=None, shared_data_module=module, _allocator=viewer, **shape)
    for name in ("sort_keys_hi_a", "sort_keys_hi_b"):
        assert training.sizes[name] == 4 * 1000 and viewer.sizes[name] == 4
        assert training.sizes["depth_sort_keys_hi_a"] == 4
    assert training.sizes["sort_keys_lo_a"] == viewer.sizes["sort_keys_lo_a"] == 4 * 6000


def test_largest_buffer_is_named(gpu_device) -> None:
    module = TestPipeline(device=gpu_device, width=16, height=16, max_splats=8).shared_data_module
    label, size = estimate_pipeline_largest_buffer(module, max_splats=12_000_000, width=1600, height=1200,
                                                   sh_degree=3)
    assert label == "sh.adam_rest" and size in (180 * 12_000_000, 360 * 12_000_000)


def test_wide_sort_never_passes_its_high_words(gpu_device) -> None:
    """Asked for more 64-bit keys than keys_hi holds, the sort drops and counts them instead of writing past it."""
    pipeline = TestPipeline(device=gpu_device, width=16, height=16, max_splats=64, max_sort_pairs=4096)
    sort = pipeline.buffers.sort
    assert sort.capacity == 4096 and sort.wide_capacity == 64
    rng = np.random.default_rng(7)
    hi = rng.integers(0, 2**31, 4096, dtype=np.uint32)
    lo = rng.integers(0, 2**32, 4096, dtype=np.uint32)
    hi_buffer = np.zeros(64, np.uint32)
    hi_buffer[:] = hi[:64]
    sort.keys_lo.storage.copy_from_numpy(lo)
    sort.keys_hi.storage.copy_from_numpy(hi_buffer)
    sort.values.storage.copy_from_numpy(np.arange(4096, dtype=np.uint32))
    sort.stats.storage.copy_from_numpy(np.zeros(2, np.uint32))
    count = spy.Tensor.from_numpy(gpu_device, np.array([100], np.uint32))
    _, _, values = pipeline.sort.sort(count, key_bits=64)
    pipeline.runtime.wait_for_idle()
    assert count.storage.to_numpy().view(np.uint32)[0] == 64
    assert list(sort.stats.storage.to_numpy().view(np.uint32)) == [100, 1]
    keys = (hi[:64].astype(np.uint64) << np.uint64(32)) | lo[:64]
    order = values.storage.to_numpy().view(np.uint32)[:64]
    np.testing.assert_array_equal(order, np.argsort(keys, kind="stable"))


def test_depth_and_viewer_sorts_refuse_wide_keys(gpu_device) -> None:
    pipeline = TestPipeline(device=gpu_device, width=16, height=16, max_splats=64, max_sort_pairs=4096)
    viewer_sort = type(pipeline.sort)(pipeline.commands, pipeline.kernels, pipeline.buffers.raster.depth_sort)
    count = spy.Tensor.from_numpy(gpu_device, np.array([10], np.uint32))
    with pytest.raises(ValueError, match="wider than 32 bits"):
        viewer_sort.sort(count, key_bits=64)


@pytest.mark.parametrize("free", [48 * GIB, None])
def test_planning_applies_the_buffer_limit(monkeypatch, capsys, free) -> None:
    """SH3 with fp32 moments and 30M splats asked for on a 48 GB card: 11.93M, whatever the memory."""
    from engine.frontend.cli import build_parser

    monkeypatch.setattr("engine.frontend.app.available_bytes", lambda *_: free)
    monkeypatch.setattr("engine.frontend.app._module_for_reflection", lambda *_: None)
    monkeypatch.setattr("engine.frontend.app.query_video_memory", lambda *_: None)
    monkeypatch.setattr("engine.frontend.app.estimate_pipeline_bytes", lambda *_, max_splats, **__: 1000 * max_splats)
    monkeypatch.setattr("engine.frontend.app.estimate_pipeline_largest_buffer",
                        lambda *_, max_splats, **__: _adam_rest_fp32(max_splats))
    app = TrainingApplication(build_parser().parse_args(["--no-viewer", "--max-splats", "30000000"]))
    app.device = SimpleNamespace(info=SimpleNamespace(adapter_name="", type=spy.DeviceType.vulkan))
    app.config = SimpleNamespace(ppisp=False, densify_mode=None, view_size=SimpleNamespace(tracked=False))
    scene = SimpleNamespace(train_indices=range(2), width=1600, height=1200, initial_gaussian_count=10,
                            pixels=lambda indices: len(indices) * 1600 * 1200)
    assert app._plan_memory(scene, None) == 11_930_464
    assert "capacity limited to 11,930,464 splats: sh.adam_rest" in capsys.readouterr().out
