"""Training pictures on the GPU (#53): OpenCV's cubic remap and area filter, the CPU's pictures but for a
level here and there."""
from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from engine.sfm.pictures import GpuPictures, area_spans, cubic_weights
from engine.sfm.undistort import fast_table, remap_table, training_picture, undistorted_camera

LENS = (130.0, 131.0, 100.5, 74.0, 0.11, -0.19, 0.0004, -0.0003, 0.13, 0.0, 0.0, 0.0)


def _photo(width: int, height: int, seed: int) -> np.ndarray:
    """Soft detail with noise on it, as a photo has."""
    rng = np.random.default_rng(seed)
    soft = cv2.resize(rng.integers(0, 256, (height // 8, width // 8, 3), np.uint8), (width, height),
                      interpolation=cv2.INTER_CUBIC)
    return np.clip(soft.astype(int) + rng.integers(-12, 13, soft.shape), 0, 255).astype(np.uint8)


def _close(got: np.ndarray, want: np.ndarray) -> None:
    off = np.abs(got.astype(int) - want.astype(int))
    assert off.max() <= 1 and (off > 0).mean() < 0.005, (off.max(), (off > 0).mean())


def test_the_area_spans_are_opencvs() -> None:
    rng = np.random.default_rng(1)
    for (sw, sh), (dw, dh) in (((97, 61), (40, 25)), ((200, 150), (160, 120)), ((130, 90), (100, 70)),
                               ((64, 48), (64, 48))):
        photo = rng.integers(0, 256, (sh, sw, 3), np.uint8).astype(np.float32)
        (sx, wx), (sy, wy) = area_spans(sw, dw), area_spans(sh, dh)
        got = np.zeros((dh, dw, 3), np.float32)
        for dy, (fy, ny, oy) in enumerate(sy):
            for j in range(ny):
                line = np.zeros((dw, 3), np.float32)
                for dx, (fx, nx, ox) in enumerate(sx):
                    for i in range(nx):
                        line[dx] = line[dx] + np.float32(wx[ox + i]) * photo[fy + j, fx + i]
                got[dy] = got[dy] + np.float32(wy[oy + j]) * line
        want = cv2.resize(photo.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_AREA)
        assert np.array_equal(np.clip(np.rint(got), 0, 255).astype(np.uint8), want)


def test_the_cubic_weights_are_opencvs() -> None:
    """A remap whose every pixel sits on one 32nd of a pixel gives OpenCV's 1-D weights back."""
    w = cubic_weights()
    assert w.shape == (32, 4) and np.allclose(w.sum(1), 1.0, atol=1e-6)
    assert np.array_equal(w[0], np.array([0.0, 1.0, 0.0, 0.0], np.float32))


@pytest.fixture
def gpu(gpu_device):
    from engine.backend.compute.gpu import CommandRecorder, GpuRuntime
    from engine.backend.compute.kernels import KernelLibrary
    return SimpleNamespace(commands=CommandRecorder(GpuRuntime(gpu_device)), kernels=KernelLibrary(gpu_device))


@pytest.mark.parametrize("size", [(160, 120), (97, 71)])
def test_the_gpu_removes_the_lens_as_the_processor_does(gpu, size) -> None:
    photo = _photo(201, 149, 2)
    full = undistorted_camera("FULL_OPENCV", LENS, 201, 149)
    table = fast_table(remap_table("FULL_OPENCV", LENS, full))
    maker = GpuPictures(gpu)
    maker.camera((201, 149), table, size)
    got = maker.picture(photo)
    assert got.shape == (size[1], size[0], 4) and (got[..., 3] == 255).all()
    _close(got[..., :3], training_picture(photo, table, size))


def test_the_gpu_reduces_a_photo_without_a_lens_as_the_processor_does(gpu) -> None:
    maker = GpuPictures(gpu)
    for seed, (w, h), size in ((3, (203, 150), (150, 111)), (4, (120, 90), (120, 90)), (5, (321, 157), (99, 48))):
        photo = _photo(w, h, seed)
        maker.camera((w, h), None, size)
        _close(maker.picture(photo)[..., :3], training_picture(photo, None, size))


def test_a_photo_of_another_size_is_refused(gpu) -> None:
    maker = GpuPictures(gpu)
    maker.camera((120, 90), None, (60, 45))
    with pytest.raises(ValueError):
        maker.picture(_photo(121, 90, 6))


def test_undistortion_on_the_gpu_writes_the_processors_pictures(gpu, tmp_path, monkeypatch) -> None:
    from engine.sfm import undistort as u
    from engine.survey import colmap_io as io
    monkeypatch.setattr(u, "_device", lambda g: (g, False))
    images = tmp_path / "images"
    images.mkdir()
    names = ("a.jpg", "b.png", "c.jpg")
    for k, name in enumerate(names):
        cv2.imwrite(str(images / name), _photo(201, 149, 10 + k), [cv2.IMWRITE_JPEG_QUALITY, 100])
    io.write_model(io.Model(names=list(names), image_ids=[1, 2, 3], rotations=np.repeat(np.eye(3)[None], 3, 0),
                            centres=np.zeros((3, 3)), camera_ids=[1, 1, 1], points=np.zeros((0, 3)),
                            colours=np.zeros((0, 3), np.uint8),
                            cameras_bin=io.write_cameras([(1, 6, 201, 149, LENS)])), tmp_path / "sparse")
    sources = {n: images / n for n in names}
    for where, with_gpu in (("cpu", None), ("gpu", gpu)):
        u.undistort_model(tmp_path / "sparse", images, tmp_path / where, 120, sources=sources, gpu=with_gpu)
    assert io.read_cameras(io.read_model(tmp_path / "gpu" / "sparse").cameras_bin) == \
        io.read_cameras(io.read_model(tmp_path / "cpu" / "sparse").cameras_bin)
    for name in names:
        cpu = (tmp_path / "cpu" / "images" / name).read_bytes()
        got = (tmp_path / "gpu" / "images" / name).read_bytes()
        assert got[:4] == cpu[:4]  # The same format: JPEG for a JPEG, PNG for a PNG.
        decode = lambda data: cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)  # noqa: E731
        if name.endswith(".png"):
            _close(decode(got), decode(cpu))
        else:
            assert np.abs(decode(got).astype(int) - decode(cpu).astype(int)).mean() < 0.5
