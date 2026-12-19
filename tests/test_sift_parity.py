"""The descriptors the extraction makes, 16 threads a keypoint (describeCooperative), are those of the
one-thread reference (describe) for the same keypoints: byte for byte on Vulkan. On Direct3D 12 the
compiler rounds a few of the samples' sums in one kernel differently from the other, and a few bytes in a
million move by one."""
from __future__ import annotations

import cv2
import numpy as np
import pytest
import slangpy as spy

import engine.sfm.features as features
from engine.backend.compute.passes import ComputePass
from engine.sfm.features import Sift, SiftOptions
from engine.sfm.state import _USAGE


class _Reference(ComputePass):
    KERNELS = {"describe": (features._SHADER, "describe")}


@pytest.fixture
def gpu(gpu_device):
    from engine.backend.compute.gpu import CommandRecorder, GpuRuntime
    from engine.backend.compute.kernels import KernelLibrary
    from engine.sfm.gpu import Gpu
    return Gpu(gpu_device, CommandRecorder(GpuRuntime(gpu_device)), KernelLibrary(gpu_device))


def _image(seed: int) -> np.ndarray:
    """Shapes at many scales over fine grain: many keypoints, of every size and gradient."""
    from test_sfm_correspondences import texture
    rng = np.random.default_rng(seed)
    grain = cv2.GaussianBlur(rng.normal(0, 40, (1100, 1500)), (0, 0), 1.5)
    return np.clip(texture(seed, (1100, 1500)) + grain, 0, 255).astype(np.float32) / 255


def _reference(gpu, sift: Sift) -> np.ndarray:
    """describe's bytes for the keypoints the last extraction described, in the same slots."""
    count = int(sift.b["counters"].read(np.uint32, 4)[2])
    out = gpu.device.create_buffer(size=128 * count, usage=_USAGE)
    describe = _Reference(gpu.commands, gpu.kernels)._k.describe
    with gpu.commands.recording("sfm_sift"):
        gpu.commands.dispatch(describe, "sfm_sift", thread_count=[count, 1, 1],
                              **dict(sift._describing(sift.b["pyramid"].storage, count), descriptors=out))
    gpu.commands.runtime.wait_for_submit(gpu.commands.last_submit_id)
    return out.to_numpy().view(np.uint8).reshape(count, 128)


def _extracted(sift: Sift) -> np.ndarray:
    count = int(sift.b["counters"].read(np.uint32, 4)[2])
    return sift.b["raw"].buffer.to_numpy().view(np.uint8)[:128 * count].reshape(count, 128)


def test_descriptors_are_the_references_to_the_byte(gpu):
    sift = Sift(gpu.commands, gpu.kernels, SiftOptions(10 ** 6, 10 ** 6, exact=True))
    described = 0
    for seed in range(4):
        sift.extract(_image(seed))
        ours, theirs = _extracted(sift), _reference(gpu, sift)
        assert len(ours) > 5000
        moved = np.abs(ours.astype(np.int16) - theirs)
        if gpu.device.info.type == spy.DeviceType.vulkan:
            assert not moved.any(), f"{np.count_nonzero(moved)} bytes differ"
        assert moved.max() <= 1 and np.count_nonzero(moved) <= 1e-5 * moved.size
        described += len(ours)
    assert described > 30000


def test_a_photo_with_more_than_there_is_room_for_gets_the_same_features(gpu, monkeypatch):
    image = _image(7)
    usual = Sift(gpu.commands, gpu.kernels).extract(image)
    keypoints, descriptors = usual.keypoints, usual.read_descriptors()
    monkeypatch.setattr(features, "RAW", 64)  # Room for 64: described again, all of them, after the count.
    tight = Sift(gpu.commands, gpu.kernels).extract(image)
    assert len(keypoints) > 1000
    assert np.array_equal(tight.keypoints, keypoints)
    assert np.array_equal(tight.read_descriptors(), descriptors)



def test_the_bytes_read_back_are_those_kept_on_the_gpu(gpu, monkeypatch):
    """The host-readable copy gives the database the bytes the GPU keeps for matching."""
    image = _image(9)
    for raw in (features.RAW, 64):  # As usual, and with too little room: described again and read apart.
        monkeypatch.setattr(features, "RAW", raw)
        found = Sift(gpu.commands, gpu.kernels).extract(image)
        assert found.pending is not None
        host = found.read_descriptors()
        assert len(host) == len(found.keypoints) > 1000
        on_gpu = found.descriptors.to_numpy().view(np.uint8)[:128 * len(found.keypoints)].reshape(-1, 128)
        assert np.array_equal(host, on_gpu)


@pytest.mark.parametrize("raw", [None, 64], ids=["room", "described-again"])
def test_the_next_pyramid_queued_ahead_changes_nothing(gpu, monkeypatch, raw):
    """Photos one after another, each with the next queued behind it (sizes differ), give the features
    each gives alone; also when a photo must be described again after the next one's pyramid started."""
    if raw is not None:
        monkeypatch.setattr(features, "RAW", raw)
    images = [_image(21), _image(22)[:900, :1300], _image(23)]
    alone = [Sift(gpu.commands, gpu.kernels).extract(image) for image in images]
    sift = Sift(gpu.commands, gpu.kernels)
    for k, image in enumerate(images):
        found = sift.extract(image, None, images[k + 1] if k + 1 < len(images) else None)
        assert np.array_equal(found.keypoints, alone[k].keypoints)
        assert np.array_equal(found.read_descriptors(), alone[k].read_descriptors())
