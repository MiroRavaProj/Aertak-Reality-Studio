# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Each training view at its own camera's size (#53).

The pipeline is allocated at the largest view and every step renders, compares and steps the part
of the frame that its camera covers. A step on a smaller view must then give the same splats and
the same densification statistics as a pipeline allocated at exactly that view's size.
"""
from __future__ import annotations

import numpy as np
import pytest

from _gpu_testkit import exact_sums
from _pipeline_testkit import TestPipeline
from engine.data.dataset import simple_camera

pytestmark = pytest.mark.gpu

LARGEST = (64, 48)


def _splats() -> dict:
    rng = np.random.default_rng(11)
    n = 96
    return dict(
        means=rng.uniform(-0.8, 0.8, (n, 3)).astype(np.float32),
        log_scales=np.log(rng.uniform(0.04, 0.2, (n, 3))).astype(np.float32),
        rot_quats=np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), (n, 1)),
        opacities=rng.uniform(0.3, 0.95, n).astype(np.float32),
        color_logits=rng.normal(0.0, 1.0, (n, 3)).astype(np.float32),
    )


def _target(width: int, height: int) -> np.ndarray:
    return np.random.default_rng(width * 1000 + height).uniform(0, 1, (height, width, 3)).astype(np.float32)


def _trained(device, allocation, camera, target: np.ndarray, resident: bool, steps: int = 3):
    pipeline = TestPipeline(device=device, width=allocation[0], height=allocation[1], max_splats=256,
                            slang_session=exact_sums(device))
    pipeline.set_gaussians(**_splats())
    texture = pipeline.targets.create(target) if resident else None
    for _ in range(steps):
        if resident:
            pipeline.targets.select(texture)
        else:
            pipeline.targets.set_image(target)
        pipeline.train_step(camera)
    pipeline.runtime.wait_for_idle()
    d = pipeline.buffers.densification
    statistics = (d.visibility_count.storage.to_numpy().tobytes(),
                  d.grad_mean_2d_mag.storage.to_numpy().tobytes())
    return pipeline, pipeline.primitives.read(), statistics


@pytest.mark.parametrize("resident", [False, True], ids=["streamed", "resident"])
@pytest.mark.parametrize("size", [(37, 29), (64, 30), (20, 48)])
def test_a_smaller_view_trains_as_in_its_own_allocation(gpu_device, size, resident) -> None:
    width, height = size
    camera = simple_camera(width, height, eye=(0.0, 0.0, -3.0), target=(0.0, 0.0, 0.0))
    target = _target(width, height)

    exact, expected, expected_stats = _trained(gpu_device, size, camera, target, resident)
    big, got, got_stats = _trained(gpu_device, LARGEST, camera, target, resident)

    assert big.frame == size
    assert exact.read_output_image().shape == big.read_output_image().shape == (height, width, 4)
    assert expected.tobytes() != _splats_after_no_step(gpu_device).tobytes(), "the steps must change the splats"
    assert got.tobytes() == expected.tobytes()
    assert got_stats == expected_stats


def _splats_after_no_step(device) -> np.ndarray:
    pipeline = TestPipeline(device=device, width=LARGEST[0], height=LARGEST[1], max_splats=256)
    pipeline.set_gaussians(**_splats())
    return pipeline.primitives.read()


def test_views_of_several_sizes_take_turns(gpu_device) -> None:
    """The frame follows each camera; after a smaller view the largest is rendered whole again."""
    pipeline = TestPipeline(device=gpu_device, width=LARGEST[0], height=LARGEST[1], max_splats=256)
    pipeline.set_gaussians(**_splats())
    for size in [(37, 29), LARGEST, (20, 48), (64, 30), LARGEST]:
        camera = simple_camera(*size, eye=(0.0, 0.0, -3.0), target=(0.0, 0.0, 0.0))
        pipeline.targets.set_image(_target(*size))
        pipeline.train_step(camera)
        assert pipeline.frame == size
    pipeline.runtime.wait_for_idle()
    records = pipeline.primitives.read()
    assert all(np.isfinite(records[name]).all() for name in records.dtype.names)
    image = pipeline.read_output_image()
    assert image.shape == (LARGEST[1], LARGEST[0], 4)
    assert image[..., 3].max() > 0
