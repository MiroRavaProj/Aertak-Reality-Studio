"""The feature budget (exactly K, by scale, or SiftGPU's whole levels) and the Alignment quality setting."""
from __future__ import annotations

import numpy as np
import pytest

from engine.sfm.correspondences import DEFAULT_QUALITY, HARD_MAX_FEATURES, MAX_FEATURES, QUALITY
from engine.sfm.features import HISTOGRAM, Sift, SiftOptions


@pytest.fixture
def gpu(gpu_device):
    from engine.backend.compute.gpu import CommandRecorder, GpuRuntime
    from engine.backend.compute.kernels import KernelLibrary
    from engine.sfm.gpu import Gpu
    return Gpu(gpu_device, CommandRecorder(GpuRuntime(gpu_device)), KernelLibrary(gpu_device))


def _image(seed: int = 3) -> np.ndarray:
    from test_sfm_correspondences import texture
    return texture(seed, (900, 1200)).astype(np.float32) / 255


def _rows(features) -> set[bytes]:
    return {row.tobytes() for row in features.keypoints}


def _sigma(features) -> np.ndarray:
    return np.hypot(features.keypoints[:, 2], features.keypoints[:, 4])


def test_exactly_the_largest_are_kept(gpu):
    image = _image()
    every = Sift(gpu.commands, gpu.kernels, SiftOptions(10 ** 6, 10 ** 6, exact=True)).extract(image)
    kept = Sift(gpu.commands, gpu.kernels, SiftOptions(500, 500, exact=True)).extract(image)
    assert len(every.keypoints) > 1000 and len(kept.keypoints) == 500
    assert _rows(kept) <= _rows(every)
    left = np.array([row.tobytes() not in _rows(kept) for row in every.keypoints])
    assert _sigma(kept).min() >= _sigma(every)[left].max() * (1 - 1e-6)
    # The same keypoint has the same descriptor, whichever others are kept.
    at = {row.tobytes(): k for k, row in enumerate(every.keypoints)}
    rows = [at[row.tobytes()] for row in kept.keypoints]
    assert np.array_equal(kept.read_descriptors(), every.read_descriptors()[rows])
    # Rows in the usual order: the coarsest level first.
    assert _sigma(kept)[0] > _sigma(kept)[-1]


def test_the_exact_budget_repeats_exactly(gpu):
    image = _image(5)
    sift = Sift(gpu.commands, gpu.kernels, SiftOptions(700, 700, exact=True))
    first = sift.extract(image)
    for _ in range(3):
        again = sift.extract(image)
        assert np.array_equal(again.keypoints, first.keypoints)
        assert np.array_equal(again.read_descriptors(), first.read_descriptors())


def test_the_sky_is_left_out_before_the_count(gpu):
    from engine.data.sky import at_points
    image = _image(7)
    sky = np.zeros((30, 40), np.uint8)
    sky[:12] = 1  # The top 40 %.
    kept = Sift(gpu.commands, gpu.kernels, SiftOptions(400, 400, exact=True)).extract(image, sky)
    height, width = image.shape
    assert len(kept.keypoints) == 400
    assert not at_points(sky, kept.keypoints[:, 0], kept.keypoints[:, 1], width, height).any()


def _whole_levels(histogram: np.ndarray, wanted: int) -> tuple[int, int]:
    """SiftGPU's rule as the host applied it before the GPU did: whole levels from the coarsest down
    until ``wanted`` keypoints, the finest level kept and how many."""
    keys = np.flatnonzero(histogram)[::-1]
    if not len(keys):
        return HISTOGRAM, 0
    total = np.cumsum(histogram[keys])
    last = min(int(np.searchsorted(total, wanted)), len(keys) - 1)
    return int(keys[last]), int(total[last])


@pytest.mark.parametrize("wanted", [1, 300, 1000, 10 ** 6])
def test_the_gpu_cuts_whole_levels_as_the_host_did(gpu, wanted):
    sift = Sift(gpu.commands, gpu.kernels, SiftOptions(wanted, 10 ** 6))
    found = sift.extract(_image(11))
    histogram = sift.b["histogram"].read(np.uint32, HISTOGRAM)
    level, count = _whole_levels(histogram, wanted)
    assert tuple(sift.b["cuts"].read(np.uint32, 2)) == (level, count)
    assert len(found.keypoints) == count


def test_qualities():
    assert DEFAULT_QUALITY == "balanced"
    balanced = QUALITY["balanced"]
    # Balanced is the search as it was: 2,000 px, whole levels to 6,000, at most 9,000.
    assert (balanced.size, balanced.sift().max_features, balanced.sift().hard_max, balanced.sift().exact) == \
        (2000, MAX_FEATURES, HARD_MAX_FEATURES, False)
    assert (balanced.sift(faces=True).max_features, balanced.sift(faces=True).hard_max) == (2000, 3000)
    fast, high = QUALITY["fast"], QUALITY["high"]
    assert (fast.size, fast.sift().max_features, fast.sift().exact) == (1600, 4096, True)
    assert (high.size, high.sift().max_features, high.sift().exact) == (2400, 8192, True)
    assert fast.sift(faces=True).max_features == 4096 // 3


def test_each_quality_keeps_its_own_features(tmp_path):
    from engine.survey.engine import SurveyEngine, SurveyOptions

    def engine(**options):
        return SurveyEngine([tmp_path], tmp_path / "out", SurveyOptions(**options), lambda _m: None)
    assert engine().database.name == "database.db"  # An old project's, found again.
    assert engine(align_quality="fast").database.name == "database-fast.db"
    assert engine(align_quality="high", sky="sky.onnx").database.name == "database-high-sky.db"
    # Working copies are not made again: High, which needs them larger, has its own.
    assert engine(align_quality="fast").images.name == "images"
    assert engine(align_quality="high").images.name == "images-2400"
    assert engine(align_quality="high", image_size=3000).images.name == "images"
    with pytest.raises(ValueError):
        engine(align_quality="best")


def test_the_setting_reads_old_projects_as_balanced():
    from aertak.tools.aligners import SETTINGS
    setting = next(s for s in SETTINGS if s.key == "align_quality")
    assert setting.default == "balanced" and setting.choices == ("fast", "balanced", "high")
    assert setting.clean("fast") == "fast"
    with pytest.raises(ValueError):
        setting.clean("best")
