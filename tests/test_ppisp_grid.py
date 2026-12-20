# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The per-photo bilateral grid on top of the ISP (#76): forward, backward and the in-photo gauge."""

from __future__ import annotations

import numpy as np
import pytest
from _gpu_testkit import get_slang_session

from engine.backend.compute.fixed_point import FIXED_POINT_INT32, INT32_DEFINE, fixed_point_format
from engine.backend.memory.buffers import PPISP_GRID_CELLS, PPISP_GRID_CHANNELS, PPISP_GRID_SUMS, PPISP_PARAMS
from engine.backend.render.pipeline import TrainingPipeline, estimate_pipeline_bytes
from engine.common import isp as isp_numpy
from engine.config.config import IspConfig

GRID_SHAPE = (8, 16, 16, PPISP_GRID_CHANNELS)
START = IspConfig().grid_start


def _pipeline(device, width, height, views, config, session=None):
    return TrainingPipeline(device, width, height, max_splats=1, max_sort_pairs=128, ppisp_views=views,
                            slang_session=session, ppisp_config=config)


def _set_grid(pipeline, slot, grid):
    r = pipeline.buffers.ppisp
    cells = r.grid_cells.storage.to_numpy().view(np.float32).copy().reshape(-1, *GRID_SHAPE)
    cells[slot] = grid
    r.grid_cells.storage.copy_from_numpy(cells.ravel())


def _grid_sums(pipeline):
    """The backward's sums per cell, over the shards: (cells, 10)."""
    fmt = fixed_point_format(pipeline.kernels.session)
    raw = pipeline.buffers.ppisp.grid_gradients.storage.to_numpy().view(fmt.dtype)
    values = raw.view(np.float32) if fmt is FIXED_POINT_INT32 else raw / fmt.scale
    return values.reshape(-1, PPISP_GRID_CELLS, PPISP_GRID_SUMS).sum(axis=0).astype(np.float64)


def _render(rng, width, height):
    rgba = rng.uniform(0.05, 0.95, (height, width, 4)).astype(np.float32)
    rgba[..., 3] = 1.0
    return rgba


def test_grid_buffers_are_planned_and_off_by_default(gpu_device) -> None:
    assert IspConfig().grid is False
    width, height = 32, 24
    pipeline = _pipeline(gpu_device, width, height, (0, 1, 2), IspConfig(grid=True))
    r = pipeline.buffers.ppisp
    args = dict(max_splats=1, max_sort_pairs=128, width=width, height=height, sh_degree=0, ppisp_view_count=3)
    off = estimate_pipeline_bytes(pipeline.shared_data_module, **args)
    on = estimate_pipeline_bytes(pipeline.shared_data_module, tracking={"ppisp_grid": True}, **args)
    grid = sum(b.storage.size for b in (r.grid_cells, r.grid_accumulator, r.grid_gradients, r.grid_step))
    fmt = fixed_point_format(pipeline.kernels.session)
    placeholders = 3 * 4 + np.dtype(fmt.dtype).itemsize
    assert on - off == grid - placeholders
    assert r.grid_cells.storage.size == 3 * PPISP_GRID_CELLS * PPISP_GRID_CHANNELS * 4


# 29 x 23: each pixel adds its cells directly; 200 x 150: a group's pixels sum in group-shared memory first.
@pytest.mark.parametrize("size", [(29, 23), (200, 150)], ids=["small", "shared"])
@pytest.mark.parametrize("force_int32", [False, True], ids=["native", "cas"])
def test_grid_forward_and_backward_match_the_numpy_port(gpu_device, force_int32, size) -> None:
    width, height = size
    session = get_slang_session(gpu_device, {INT32_DEFINE: "1"} if force_int32 else None)
    pipeline = _pipeline(gpu_device, width, height, (1, 3), IspConfig(grid=True), session)
    r = pipeline.buffers.ppisp
    output = pipeline.buffers.raster.output_image
    gradient = pipeline.buffers.loss.image_gradient
    isp = pipeline.ppisp
    rng = np.random.default_rng(7)
    rgba = _render(rng, width, height)
    params = np.zeros((4, PPISP_PARAMS), np.float32)
    params[1] = [0.3, 0.1, -0.2, 0.3, 0.0, -0.1, 0.2, 0.1, -0.3, 0.05, -0.04, 0.02]
    params[2, 0] = 1.0
    grid = rng.normal(0.0, 0.3, GRID_SHAPE).astype(np.float32)
    slot = 1
    r.params.storage.copy_from_numpy(params.ravel())
    output.copy_from_numpy(rgba)

    # Before its start the grid takes no part; from it, each pixel takes its cells.
    _set_grid(pipeline, slot, grid)
    used = params[slot] - params[2] + params[3]
    used[0] = params[slot, 0] - np.log2(params[2, 0]) + params[3, 0]
    before = isp.record_forward(output, slot, START - 1).to_numpy()
    np.testing.assert_allclose(before[..., :3], isp_numpy.apply_isp(rgba[..., :3], used), atol=2e-5)
    shown = isp.record_forward(output, slot, START).to_numpy()
    expected = isp_numpy.apply_isp(rgba[..., :3], used, grid=grid)
    np.testing.assert_allclose(shown[..., :3], expected, atol=3e-5)
    assert np.abs(shown - before).max() > 0.05
    # A zero grid is the identity.
    _set_grid(pipeline, slot, np.zeros(GRID_SHAPE, np.float32))
    np.testing.assert_allclose(isp.record_forward(output, slot, START).to_numpy(), before, atol=3e-7)
    _set_grid(pipeline, slot, grid)

    seed = rng.uniform(-1.0, 1.0, rgba.shape).astype(np.float32)
    seed[rng.random((height, width)) < 0.3] = 0.0
    gradient.copy_from_numpy(seed)
    isp.record_backward(output, gradient, slot, START)
    sums = _grid_sums(pipeline)

    supervised = np.any(seed[..., :3] != 0.0, axis=-1)
    # Every supervised pixel's trilinear weights sum to one, whichever cells and groups they fall in (the
    # 64-bit sums cut each group's addition to 1/65536: about a thousand additions on the small frame).
    assert sums[:, PPISP_GRID_CHANNELS].sum() == pytest.approx(supervised.sum(), rel=1e-5, abs=0.02)
    rgb64 = rgba[..., :3].astype(np.float64)
    for cell in np.flatnonzero(sums[:, PPISP_GRID_CHANNELS] > 0.5)[:4]:
        level, row, col = np.unravel_index(cell, GRID_SHAPE[:3])
        one = np.zeros(GRID_SHAPE)
        one[level, row, col] = 1.0
        weight = np.sum(isp_numpy.slice_grid(one, rgb64)[..., 0][supervised])
        assert sums[cell, PPISP_GRID_CHANNELS] == pytest.approx(weight, rel=1e-4, abs=1e-3)
        for channel in (0, 2, 7):
            step = np.zeros(GRID_SHAPE)
            step[level, row, col, channel] = 1e-5

            def loss(g):
                return np.sum(isp_numpy.apply_isp(rgb64, used, grid=g) * seed[..., :3])
            numeric = (loss(grid + step) - loss(grid - step)) / 2e-5
            assert sums[cell, channel] == pytest.approx(numeric, abs=2e-3, rel=3e-3)


def test_the_gauge_moves_the_grid_mean_into_the_photo_exposure(gpu_device) -> None:
    """With no rate the step changes only the gauge: the weighted mean of every channel leaves the grid, the
    exposure's goes to the view's global exposure, and the photo shows the same to first order."""
    width, height = 40, 30
    views = tuple(range(40))
    config = IspConfig(grid=True, grid_lr=0.0, grid_tv=0.0, gauge="stops")
    pipeline = _pipeline(gpu_device, width, height, views, config)
    r = pipeline.buffers.ppisp
    output = pipeline.buffers.raster.output_image
    gradient = pipeline.buffers.loss.image_gradient
    isp = pipeline.ppisp
    rng = np.random.default_rng(3)
    rgba = _render(rng, width, height)
    output.copy_from_numpy(rgba)
    slot = 5
    grid = np.zeros(GRID_SHAPE, np.float32)
    grid[..., 0] = rng.normal(0.4, 0.2, GRID_SHAPE[:3])
    grid[..., 1:] = rng.normal(0.02, 0.02, (*GRID_SHAPE[:3], PPISP_GRID_CHANNELS - 1))
    _set_grid(pipeline, slot, grid)
    before = isp.record_forward(output, slot, START).to_numpy()
    gradient.copy_from_numpy(np.ones_like(rgba))
    isp.record_backward(output, gradient, slot, START)
    weights = _grid_sums(pipeline)[:, PPISP_GRID_CHANNELS].reshape(GRID_SHAPE[:3])
    mean = np.tensordot(weights, grid.astype(np.float64), axes=3) / weights.sum()
    # The ISP's own gradients are those of a zero-parameter view: AdaGrad moves nothing there.
    r.gradients.storage.copy_from_numpy(np.zeros(tuple(r.gradients.shape), fixed_point_format(
        pipeline.kernels.session).dtype))
    isp.record_step(slot, START, update=True)

    after_grid = isp.read_grid()[slot].astype(np.float64)
    np.testing.assert_allclose(np.tensordot(weights, after_grid, axes=3) / weights.sum(), 0.0, atol=2e-6)
    np.testing.assert_allclose(after_grid, grid - mean, atol=2e-6)
    rows = isp.read_params()
    np.testing.assert_allclose(rows[slot, :PPISP_GRID_CHANNELS], mean, atol=2e-6)
    np.testing.assert_allclose(rows[len(views), :PPISP_GRID_CHANNELS], mean / len(views), atol=2e-7)
    after = isp.record_forward(output, slot, START).to_numpy()
    # The population gauge takes 1/40 of the moved exposure from this photo (and adds it to the model).
    np.testing.assert_allclose(after, before, atol=0.02)
    centred = rows[slot] - rows[len(views)]
    np.testing.assert_allclose(after[..., :3], isp_numpy.apply_isp(rgba[..., :3], centred, grid=after_grid),
                               atol=3e-5)


def test_grid_fits_a_graduated_exposure(gpu_device) -> None:
    """A photo darker at the top than the render: the grid learns the gradient across the image, the gauge
    keeps its mean in the global exposure, and two runs give the same cells."""
    width, height = 48, 32

    def run():
        pipeline = _pipeline(gpu_device, width, height, (0, 1), IspConfig(grid=True, grid_start=0, response=False))
        isp = pipeline.ppisp
        output = pipeline.buffers.raster.output_image
        gradient = pipeline.buffers.loss.image_gradient
        rgba = np.full((height, width, 4), 0.5, np.float32)
        rgba[..., 3] = 1.0
        output.copy_from_numpy(rgba)
        stops = np.linspace(-0.6, 0.2, height)[:, None, None]
        target = isp_numpy.encode_srgb(isp_numpy.decode_srgb(0.5) * np.exp2(stops)) * np.ones((1, width, 3))
        for step in range(100, 700):
            shown = isp.record_forward(output, 0, step).to_numpy()
            seed = np.zeros_like(rgba)
            seed[..., :3] = np.sign(shown[..., :3] - target)
            gradient.copy_from_numpy(seed)
            isp.record_backward(output, gradient, 0, step)
            isp.record_step(0, step, update=True)
        shown = isp.record_forward(output, 0, 700).to_numpy()
        return shown, isp.read_grid()[0]

    shown, cells = run()
    error = np.abs(shown[..., 0] - isp_numpy.encode_srgb(isp_numpy.decode_srgb(0.5)
                                                       * np.exp2(np.linspace(-0.6, 0.2, height)))[:, None])
    assert np.median(error) < 0.01
    exposure = cells[3:5, ..., 0]                                       # the luma bins of a grey render
    assert exposure[:, -1].mean() - exposure[:, 0].mean() > 0.4         # brighter at the bottom row
    again_shown, again_cells = run()
    np.testing.assert_array_equal(again_cells, cells)
    np.testing.assert_array_equal(again_shown, shown)
