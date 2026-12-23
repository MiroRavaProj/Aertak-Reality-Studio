"""SIFT, matching and the COLMAP database of ``engine.sfm`` on synthetic photos."""
from __future__ import annotations

import sqlite3

import cv2
import numpy as np
import pytest
from PIL import Image

from engine.backend.compute.gpu import CommandRecorder, GpuRuntime
from engine.backend.compute.kernels import KernelLibrary
from engine.data.colmap import ColmapImageEntry, read_colmap_image
from engine.sfm.correspondences import Correspondences, camera_prior
from engine.sfm.database import Database, pair_id
from engine.sfm.features import Features, Sift
from engine.sfm.gpu import Gpu
from engine.sfm import matching
from engine.sfm.matching import Matcher
from engine.sfm.undistort import read_photo
from engine.survey.appearance import read_picture

W, H = 640, 480
WARP = np.array([[0.97, 0.06, 18.0], [-0.05, 0.98, -11.0], [2e-5, -1e-5, 1.0]])


def texture(seed: int = 0, size=(H + 200, W + 200)) -> np.ndarray:
    """Blobs and lines at many scales: plenty of corners for SIFT."""
    rng = np.random.default_rng(seed)
    image = np.full(size, 120, np.uint8)
    for _ in range(400):
        centre = (int(rng.integers(0, size[1])), int(rng.integers(0, size[0])))
        colour = int(rng.integers(0, 256))
        if rng.random() < 0.5:
            cv2.circle(image, centre, int(rng.integers(2, 25)), colour, -1)
        else:
            cv2.rectangle(image, centre, (centre[0] + int(rng.integers(3, 40)), centre[1] + int(rng.integers(3, 40))),
                          colour, -1)
    return cv2.GaussianBlur(image, (0, 0), 1.0)


def pair_of_views() -> tuple[np.ndarray, np.ndarray]:
    scene = texture()
    a = scene[100:100 + H, 100:100 + W]
    shift = np.array([[1, 0, -100], [0, 1, -100], [0, 0, 1.0]])
    b = cv2.warpPerspective(scene, WARP @ shift, (W, H))
    return a, b


@pytest.fixture
def gpu(gpu_device):
    return Gpu(gpu_device, CommandRecorder(GpuRuntime(gpu_device)), KernelLibrary(gpu_device))


def test_sift_finds_described_features_inside_the_image(gpu):
    a, _ = pair_of_views()
    features = Sift(gpu.commands, gpu.kernels).extract(a.astype(np.float32) / 255)
    kp, desc = features.keypoints, features.read_descriptors()
    assert 300 < len(kp) <= 6000 and desc.shape == (len(kp), 128)
    assert (kp[:, 0] >= 0).all() and (kp[:, 0] < W).all() and (kp[:, 1] >= 0).all() and (kp[:, 1] < H).all()
    scale = np.hypot(kp[:, 2], kp[:, 4])
    assert np.allclose(kp[:, 2] * kp[:, 5] - kp[:, 3] * kp[:, 4], scale ** 2, rtol=1e-4)
    norm = np.linalg.norm(desc / 512, axis=1)  # L1-root: unit length before quantising.
    assert np.abs(np.median(norm) - 1) < 0.02


def test_matching_recovers_the_homography(gpu):
    a, b = pair_of_views()
    sift = Sift(gpu.commands, gpu.kernels)
    features = [sift.extract(x.astype(np.float32) / 255) for x in (a, b)]
    matcher = Matcher(gpu.commands, gpu.kernels)
    (result,) = matcher.match(features, np.array([[W, H], [W, H]], float), np.array([[0, 1]]))
    assert len(result.inliers) >= 100 and result.config in (3, 6)
    xy_a = features[0].keypoints[result.matches[result.inliers, 0], :2]
    xy_b = features[1].keypoints[result.matches[result.inliers, 1], :2]
    moved = cv2.perspectiveTransform(xy_a[None].astype(np.float64), WARP)[0]
    assert np.median(np.linalg.norm(moved - xy_b, axis=1)) < 1.0
    probe = np.array([[[100.0, 100.0], [500.0, 380.0]]])
    assert np.abs(cv2.perspectiveTransform(probe, result.H) - cv2.perspectiveTransform(probe, WARP)).max() < 2.0
    (again,) = matcher.match(features, np.array([[W, H], [W, H]], float), np.array([[0, 1]]))
    assert np.array_equal(again.matches, result.matches) and np.array_equal(again.inliers, result.inliers)


@pytest.mark.parametrize("route", [matching.BYTES, matching.CPU])
def test_every_route_gives_the_same_matches(gpu, monkeypatch, route):
    a, b = pair_of_views()
    sift = Sift(gpu.commands, gpu.kernels)
    features = [sift.extract(x.astype(np.float32) / 255) for x in (a, b)]
    sizes, pairs = np.array([[W, H], [W, H]], float), np.array([[0, 1], [1, 0]])
    key = (gpu.device.info.adapter_name, str(gpu.device.info.type))
    monkeypatch.setitem(matching._ROUTE, key, matching.DP4A)
    expected = Matcher(gpu.commands, gpu.kernels).match(features, sizes, pairs)
    monkeypatch.setitem(matching._ROUTE, key, route)
    got = Matcher(gpu.commands, gpu.kernels).match(features, sizes, pairs)
    for e, g in zip(expected, got):
        assert len(e.inliers) >= 100
        assert np.array_equal(e.matches, g.matches) and np.array_equal(e.inliers, g.inliers)


def test_a_near_tie_keeps_dp4a():
    """#135: the old probe saw bytes by hand at 0.63-0.77 of DP4A's time on an RTX 4090 where DP4A is
    faster, and picked it in 3 of 30 runs. Another route needs a clear margin."""
    assert matching.choose_route(1.0, 0.7, 30.0) == matching.DP4A
    assert matching.choose_route(1.0, 0.1, 30.0) == matching.BYTES  # Emulated DP4A: ten times slower.
    assert matching.choose_route(1.0, 1.5, 0.9) == matching.DP4A
    assert matching.choose_route(1.0, 1.5, 0.7) == matching.CPU
    assert matching.choose_route(1.0, 0.1, 0.07) == matching.CPU


def test_the_probe_picks_the_same_route_every_time(gpu):
    defines = matching.real64_defines(gpu.device)
    kernels = [KernelLibrary(gpu.device, matching.create_slang_session(gpu.device, {**defines, **way}))
               .kernel(matching._SHADER, "nearest") for way in ({}, {"SFM_BYTE_DOT": "1"})] + [None]
    assert len({matching.choose_route(*matching._seconds(gpu.commands, kernels)) for _ in range(3)}) == 1


def test_the_size_of_the_submissions_changes_nothing(gpu, monkeypatch):
    """Macs get smaller ones."""
    sift = Sift(gpu.commands, gpu.kernels)
    features = [sift.extract(x.astype(np.float32) / 255) for x in pair_of_views()]
    sizes, pairs = np.array([[W, H], [W, H]], float), np.array([[0, 1], [1, 0]] * 3)
    found = []
    for size in (1024, 1):
        monkeypatch.setattr(matching, "BLOCK", size)
        monkeypatch.setattr(matching, "METAL_BLOCK", size)
        found.append(Matcher(gpu.commands, gpu.kernels).match(features, sizes, pairs))
    for e, g in zip(*found):
        assert len(e.inliers) >= 100
        assert np.array_equal(e.matches, g.matches) and np.array_equal(e.inliers, g.inliers)
        assert np.array_equal(e.F, g.F) and np.array_equal(e.H, g.H)


def test_unrelated_photos_do_not_match(gpu):
    sift = Sift(gpu.commands, gpu.kernels)
    features = [sift.extract(texture(seed)[:H, :W].astype(np.float32) / 255) for seed in (1, 2)]
    (result,) = Matcher(gpu.commands, gpu.kernels).match(features, np.array([[W, H], [W, H]], float),
                                                         np.array([[0, 1]]))
    assert result.config == 1 and len(result.inliers) == 0


def test_a_photo_without_features_gets_no_matches(gpu):
    """#111: the pair's nearest is not run, so the cross-check must not read what an earlier pair
    left in its place: there it found matches into a photo without keypoints."""
    a, b = pair_of_views()
    sift = Sift(gpu.commands, gpu.kernels)
    features = [sift.extract(x.astype(np.float32) / 255) for x in (a, b)]
    features.append(Features(np.zeros((0, 6), np.float32), None))
    sizes = np.array([[W, H]] * 3, float)
    matcher = Matcher(gpu.commands, gpu.kernels)
    # The same pair twice leaves, where (0, 2) is placed next, 0's nearest in 1 and 1's in 0.
    matcher.match(features, sizes, np.array([[0, 1], [0, 1]]))
    first, empty, back = matcher.match(features, sizes, np.array([[0, 1], [0, 2], [2, 1]]))
    assert len(first.inliers) >= 100
    assert len(empty.matches) == 0 and len(empty.inliers) == 0 and empty.config == matching.DEGENERATE
    assert len(back.matches) == 0 and len(back.inliers) == 0


def test_photos_are_read_from_a_folder_of_any_name(tmp_path):
    """On Windows ``cv2.imread`` opens no path with letters outside the system's code page (#159)."""
    folder = tmp_path / "m\u00e5rtenstorp \u0444\u043e\u0442\u043e \u5199\u771f"
    folder.mkdir()
    grey = np.tile(np.arange(0, 256, 4, np.uint8), (48, 1))
    Image.fromarray(np.dstack([grey] * 3)).save(folder / "\u00f6.png")
    found = object.__new__(Correspondences)
    found.images, found.feature_size, found.sky = folder, 2000, lambda name: None
    found.panoramas = found.fisheyes = frozenset()
    picture, size, _, _ = found._load_image("\u00f6.png")
    assert size == (64, 48) and np.array_equal(np.rint(picture * 255), grey)
    entry = ColmapImageEntry(1, "\u00f6.png", None)
    for photo in (read_photo(folder / "\u00f6.png"), read_picture(folder / "\u00f6.png", 64) * 255,
                  read_colmap_image(entry, folder, 64, 48)):
        assert np.array_equal(np.rint(photo[..., 0]), grey)


def test_camera_prior_from_the_35mm_focal_length(tmp_path):
    exif = Image.Exif()
    exif.get_ifd(0x8769)[41989] = 24
    Image.new("L", (2000, 1500)).save(tmp_path / "a.jpg", exif=exif)
    Image.new("L", (2000, 1500)).save(tmp_path / "b.jpg")
    params, prior = camera_prior(tmp_path / "a.jpg", 2000, 1500)
    assert prior and params[0] == pytest.approx(1386.64201525) and params[2:4].tolist() == [1000, 750]
    params, prior = camera_prior(tmp_path / "b.jpg", 2000, 1500)
    assert not prior and params[0] == 2400


def test_pairs_are_stored_smaller_image_first(tmp_path):
    with Database(tmp_path / "database.db") as db:
        camera = db.add_camera(W, H, np.zeros(8), False)
        one, two = db.add_image("one.jpg", camera), db.add_image("two.jpg", camera, np.array([44.0, 10.0, 90.0]))
        F, Hm = np.arange(9.0).reshape(3, 3), np.diag([2.0, 2.0, 1.0])
        db.write_pair(two, one, np.array([[5, 7], [6, 8]]), np.array([1]), 3, F, Hm)
        db.commit()
    db = sqlite3.connect(tmp_path / "database.db")
    rows, data, F_out, H_out = db.execute("select rows, data, F, H from two_view_geometries where pair_id = ?",
                                          (pair_id(one, two),)).fetchone()
    assert rows == 1 and np.frombuffer(data, np.uint32).tolist() == [8, 6]
    assert np.array_equal(np.frombuffer(F_out).reshape(3, 3), F.T)
    assert np.allclose(np.frombuffer(H_out).reshape(3, 3), np.diag([0.5, 0.5, 1.0]))
    assert db.execute("select sensor_type from frame_data").fetchall() == [(0,), (0,)]
    assert db.execute("select count(*) from pose_priors").fetchone()[0] == 1
    assert db.execute("pragma user_version").fetchone()[0] == 4020100
    db.close()


def test_the_database_grows_with_new_photos(gpu, tmp_path):
    a, b = pair_of_views()
    images = tmp_path / "images"
    images.mkdir()
    for name, image in (("a.png", a), ("b.png", b), ("c.png", a[:, ::-1])):
        cv2.imwrite(str(images / name), image)
    database = tmp_path / "database.db"
    first = Correspondences(gpu, database, images)
    first.extract({"a.png": "cam", "b.png": "cam"})
    first.match([("a.png", "b.png")])
    later = Correspondences(gpu, database, images)
    assert later.missing(["a.png", "b.png", "c.png"]) == ["c.png"]
    later.extract({"a.png": "cam", "b.png": "cam", "c.png": "cam"})
    later.match([("a.png", "b.png"), ("b.png", "a.png"), ("a.png", "c.png")])
    assert "b.png" not in later.features  # Its stored features were not needed.
    db = sqlite3.connect(database)
    assert db.execute("select count(*) from cameras").fetchone()[0] == 1
    assert db.execute("select count(*) from two_view_geometries").fetchone()[0] == 2
    verified = dict(db.execute("select pair_id, rows from two_view_geometries"))
    db.close()
    assert verified[pair_id(1, 2)] >= 100


def test_a_small_descriptor_budget_matches_the_same(gpu, tmp_path):
    a, b = pair_of_views()
    images = tmp_path / "images"
    images.mkdir()
    cameras = {}  # One per size, as the survey's camera keys.
    for k, image in enumerate((a, b, a[:, ::-1], b[::-1], a[40:, 30:])):
        cameras[f"{k}.png"] = f"{image.shape}"
        cv2.imwrite(str(images / f"{k}.png"), image)
    names = list(cameras)
    pairs = [(x, y) for i, x in enumerate(names) for y in names[i + 1:]]
    tables = []
    for budget in (1 << 30, 1):
        found = Correspondences(gpu, tmp_path / f"{budget}.db", images)
        found.resident = budget
        found.extract(cameras)
        assert len(found.features) == (len(names) if budget > 1 else 0)
        found.match(pairs)
        db = sqlite3.connect(tmp_path / f"{budget}.db")
        tables.append(db.execute("select pair_id, data, config, F, H from two_view_geometries order by pair_id")
                      .fetchall())
        db.close()
    assert len(tables[0]) == 10 and tables[0] == tables[1]
