"""Alignment tolerances count pixels of the image the features were found in, not of the stored photo:
the same photos kept at another size (Training photo size) align the same."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from engine.sfm import reference as ref
from engine.sfm.database import Database, pair_id
from engine.sfm.features import Features

W, H, FOCAL = 1200, 900, 1000.0
UNCALIBRATED = 3


def _scene(n=12, points=1500, seed=0):
    """Photos of uneven ground from above: true poses and, per photo, the points it sees and where."""
    rng = np.random.default_rng(seed)
    side = 4
    centres = np.array([(8.0 * (k % side), 8.0 * (k // side), 30.0) for k in range(n)]) + rng.normal(0, 1.0, (n, 3))
    zero = np.zeros(n)
    R = (ref.so3_exp(np.c_[rng.normal(0, 0.08, n), zero, zero]) @ np.diag([1.0, -1.0, -1.0])
         @ ref.so3_exp(np.c_[zero, zero, rng.uniform(-0.3, 0.3, n)]))
    X = np.c_[rng.uniform(-12, 8 * side + 4, (points, 2)), rng.uniform(0, 5, points)]
    seen, pixels = [], []
    for k in range(n):
        v = (X - centres[k]) @ R[k].T
        uv = FOCAL * v[:, :2] / v[:, 2:] + [W / 2, H / 2]
        inside = np.flatnonzero((uv[:, 0] > 2) & (uv[:, 0] < W - 2) & (uv[:, 1] > 2) & (uv[:, 1] < H - 2))
        noisy = uv[inside] + rng.normal(0, 0.4, (len(inside), 2))
        wrong = rng.random(len(inside)) < 0.04  # Matches that are false: a few pixels to many off.
        noisy[wrong] += rng.uniform(-15, 15, (int(wrong.sum()), 2))
        seen.append(inside)
        pixels.append(noisy)
    return R, centres, seen, pixels, rng


def _survey(folder: Path, scale: float, recorded: bool) -> dict:
    """The scene's database with the photos stored ``scale`` times the size their features were found
    at, with that scale recorded or not (as before it was), and the start of the adjustment."""
    R, centres, seen, pixels, rng = _scene()
    folder.mkdir()
    (folder / "images").mkdir()
    n = len(R)
    names = [f"{k:02d}.jpg" for k in range(n)]
    with Database(folder / "database.db") as db:
        lens = np.array([FOCAL * scale, FOCAL * scale, W / 2 * scale, H / 2 * scale, 0, 0, 0, 0])
        camera = db.add_camera(round(W * scale), round(H * scale), lens, True)
        if recorded:
            db.set_pixel_scale(camera, scale)
        ids = [db.add_image(name, camera) for name in names]
        for k in range(n):
            kp = np.zeros((len(seen[k]), 6), np.float32)
            kp[:, :2] = pixels[k] * scale
            db.write_features(ids[k], kp, np.zeros((len(kp), 128), np.uint8))
        for i in range(n):
            for j in range(i + 1, n):
                _, a, b = np.intersect1d(seen[i], seen[j], return_indices=True)
                if len(a) >= 30:
                    m = np.stack([a, b], 1)
                    db.write_pair(ids[i], ids[j], m, np.arange(len(m)), UNCALIBRATED, np.eye(3), np.eye(3))
    for name in names:
        Image.new("L", (32, 24), 128).save(folder / "images" / name)
    turned = ref.so3_exp(rng.normal(0, np.radians(1.0), (n, 3))) @ R
    np.savez(folder / "start.npz", names=np.array(names), rotations=turned,
             centres=centres + rng.normal(0, 0.5, (n, 3)), looks=centres[:, :2])
    return {"start": str(folder / "start.npz"), "database": str(folder / "database.db"),
            "images": str(folder / "images"), "out": str(folder / "out"), "chunk_photos": 1000,
            "memory_gb": 0.0, "cg_precision": 1}


@pytest.fixture
def gpu(gpu_device):
    from engine.backend.compute.gpu import CommandRecorder, GpuRuntime
    from engine.backend.compute.kernels import KernelLibrary
    from engine.sfm.gpu import Gpu
    return Gpu(gpu_device, CommandRecorder(GpuRuntime(gpu_device)), KernelLibrary(gpu_device))


def _turn(a: np.ndarray, b: np.ndarray) -> float:
    """The largest angle, in degrees, between rotations a and b."""
    cos = (np.einsum("nij,nij->n", a, b) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).max())


def test_photos_kept_larger_align_the_same(gpu, tmp_path):
    from engine.sfm import align
    say = lambda _line: None  # noqa: E731
    (small,) = align.run(_survey(tmp_path / "small", 1.0, True), gpu, say)
    (large,) = align.run(_survey(tmp_path / "large", 3.0, True), gpu, say)
    (before,) = align.run(_survey(tmp_path / "before", 3.0, False), gpu, say)

    # Before, the tolerances and the error counted stored pixels: a third of the angle each, so the error
    # read twice as high and other points were kept.
    assert float(before["error"]) > 1.8 * float(small["error"])
    assert len(before["points"]) != len(small["points"])
    # Now the error counts the pixels the features were found in, and nothing else changes.
    assert float(large["error"]) == pytest.approx(float(small["error"]), rel=0.01)
    assert list(large["names"]) == list(small["names"])
    assert _turn(large["rotations"], small["rotations"]) < 0.01
    assert np.abs(large["centres"] - small["centres"]).max() < 1e-3
    assert np.allclose(large["params"][:, :4], 3.0 * small["params"][:, :4], rtol=1e-4)  # 0.3 px of 3,000
    assert np.allclose(large["params"][:, 4:], small["params"][:, 4:], atol=5e-5)  # 0.01 px in the corners
    assert (large["sizes"] == [[3 * W, 3 * H]]).all() and (small["sizes"] == [[W, H]]).all()
    assert len(large["points"]) == len(small["points"])


def test_verification_counts_pixels_of_the_features(gpu):
    """A pair whose photos are stored twice as large keeps the same inliers when told so."""
    from test_sfm_correspondences import pair_of_views
    from engine.sfm.features import Sift
    from engine.sfm.matching import Matcher
    a, b = pair_of_views()
    sift = Sift(gpu.commands, gpu.kernels)
    found = [sift.extract(x.astype(np.float32) / 255) for x in (a, b)]
    rng = np.random.default_rng(0)  # Keypoints a pixel or two off, as in photos less perfect than these.
    found = [Features(f.keypoints + np.c_[rng.normal(0, 1.5, (len(f.keypoints), 2)), np.zeros((len(f.keypoints), 4))]
                      .astype(np.float32), f.descriptors) for f in found]
    matcher = Matcher(gpu.commands, gpu.kernels)
    size = np.array([[a.shape[1], a.shape[0]]] * 2, float)
    (same,) = matcher.match(found, size, [(0, 1)])
    larger = [Features(f.keypoints * np.float32(2.0), f.descriptors) for f in found]
    (told,) = matcher.match(larger, 2 * size, [(0, 1)], pixels=np.array([2.0, 2.0]))
    (untold,) = matcher.match(larger, 2 * size, [(0, 1)])
    assert len(same.inliers) > 100
    assert np.array_equal(told.matches, same.matches) and told.config == same.config
    assert np.array_equal(told.inliers, same.inliers)
    assert len(untold.inliers) < 0.9 * len(same.inliers)  # Half the angle: matches that fit are refused.


def _old_database(path: Path) -> dict[str, int]:
    """A database written before pixel scales were: one camera stored at 4000 px, one at 1600."""
    with Database(path) as db:
        big = db.add_camera(4000, 3000, np.array([3000.0, 3000, 2000, 1500, 0, 0, 0, 0]), True)
        small = db.add_camera(1600, 1200, np.array([1200.0, 1200, 800, 600, 0, 0, 0, 0]), True)
        ids = {name: db.add_image(name, camera) for name, camera in
               (("a.jpg", big), ("b.jpg", big), ("c.jpg", small), ("d.jpg", small))}
        for image in ids.values():
            db.write_features(image, np.ones((20, 6), np.float32), np.zeros((20, 128), np.uint8))
        for x, y in (("a.jpg", "b.jpg"), ("b.jpg", "c.jpg"), ("c.jpg", "d.jpg")):
            m = np.stack([np.arange(20)] * 2, 1)
            db.write_pair(ids[x], ids[y], m, np.arange(20), UNCALIBRATED, np.eye(3), np.eye(3))
        db.db.execute("drop table aertak_extraction")
    return ids


def test_an_old_database_gets_the_scales_of_then_and_verifies_its_pairs_again(tmp_path):
    ids = _old_database(tmp_path / "database.db")
    with Database(tmp_path / "database.db") as db:  # Opening it makes the table, empty.
        assert db.pixel_scales() == {1: 1.0, 2: 1.0}
        assert db.settle_scales() == 2  # The pairs with a photo of the camera stored at 4000 px.
        assert db.pixel_scales() == {1: 2.0, 2: 1.0}
        assert db.verified_pairs() == {pair_id(ids["c.jpg"], ids["d.jpg"])}
        assert db.settle_scales() == 0  # Once only: pairs verified from now on are kept.


def test_the_survey_reads_an_old_database_as_stored(tmp_path):
    """Without the table (a database still open in an older version), every scale is 1."""
    from engine.sfm import survey as S
    _old_database(tmp_path / "database.db")
    np.savez(tmp_path / "start.npz", names=np.array(["a.jpg", "b.jpg", "c.jpg", "d.jpg"]),
             rotations=np.tile(np.eye(3), (4, 1, 1)), centres=np.zeros((4, 3)), looks=np.zeros((4, 2)))
    with sqlite3.connect(tmp_path / "database.db") as db:
        assert db.execute("select count(*) from sqlite_master where name = 'aertak_extraction'").fetchone() == (0,)
    sv = S.Survey({"start": str(tmp_path / "start.npz"), "database": str(tmp_path / "database.db")})
    assert (sv.pixel == 1.0).all() and sv.params[0, 0] == 3000.0
