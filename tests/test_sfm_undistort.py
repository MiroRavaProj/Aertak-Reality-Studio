# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Undistortion without COLMAP: the same pinhole camera COLMAP's image_undistorter picks, and a
warp that samples each pixel where the lens put it."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from engine.sfm import reference as ref
from engine.sfm.undistort import (
    PINHOLE,
    Pinhole,
    has_lens,
    remap_table,
    scaled_params,
    training_picture,
    undistort_model,
    undistorted_camera,
    write_training_picture,
)
from engine.survey import colmap_io as io

# A Charlie lens (FULL_OPENCV, 2000 x 1500) and the camera COLMAP 4 undistorts it to at 1600 px.
LENS = (1390.9083057160935, 1392.8995686636463, 1007.0500641795204, 748.550730105943,
        0.1130078064193955, -0.19693739440205169, 1.2961564680561973e-06, 0.0004302266506475139,
        0.13412780446668277, 0.0, 0.0, 0.0)
LENS_SMALL = tuple(p * 0.1 if i < 4 else p for i, p in enumerate(LENS))
COLMAP = (1600, 1200, 1148.324710601522, 1150.364406329233, 805.6400513436163, 598.8405840847544)


def test_the_camera_is_the_one_colmap_picks() -> None:
    cam = undistorted_camera("FULL_OPENCV", LENS, 2000, 1500, 1600)
    assert (cam.width, cam.height) == COLMAP[:2]
    assert np.allclose((cam.fx, cam.fy, cam.cx, cam.cy), COLMAP[2:], rtol=0, atol=1e-6)


def test_a_pinhole_camera_is_only_resized() -> None:
    cam = undistorted_camera("PINHOLE", (1000.0, 1000.0, 1000.0, 750.0), 2000, 1500, 1000)
    assert cam == Pinhole(2000, 1500, 1000.0, 1000.0, 1000.0, 750.0).rescale(1000, 750)
    assert undistorted_camera("PINHOLE", (1000.0, 1000.0, 1000.0, 750.0), 2000, 1500, 0).width == 2000


def test_every_pixel_samples_the_photo_where_the_lens_put_it() -> None:
    target = undistorted_camera("FULL_OPENCV", LENS, 2000, 1500, 1600)
    map_x, map_y = remap_table("FULL_OPENCV", LENS, target)
    rows, cols = np.meshgrid(np.arange(0, target.height, 97), np.arange(0, target.width, 89), indexing="ij")
    sampled = np.column_stack([map_x[rows, cols].ravel(), map_y[rows, cols].ravel()]) + 0.5
    normalised, ok = ref.undistort("FULL_OPENCV", np.repeat(np.array(LENS)[None], len(sampled), 0), sampled)
    expected = (np.column_stack([cols.ravel(), rows.ravel()]) + 0.5 - [target.cx, target.cy]) / [target.fx, target.fy]
    assert ok.all()
    assert np.abs(normalised - expected).max() < 1e-4
    # No blank pixels: every sample falls inside the photo.
    assert map_x.min() >= -0.5 and map_x.max() <= 2000 - 0.5
    assert map_y.min() >= -0.5 and map_y.max() <= 1500 - 0.5


def test_a_model_is_written_with_pinhole_cameras_and_its_photos(tmp_path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    rng = np.random.default_rng(0)
    cv2.imwrite(str(images / "a.jpg"), rng.integers(0, 255, (150, 200, 3), dtype=np.uint8))
    small = tuple(p * 0.1 if i < 4 else p for i, p in enumerate(LENS))
    model = io.Model(names=["a.jpg"], image_ids=[1], rotations=np.eye(3)[None], centres=np.zeros((1, 3)),
                     camera_ids=[1], points=np.zeros((0, 3)), colours=np.zeros((0, 3), np.uint8),
                     cameras_bin=io.write_cameras([(1, 6, 200, 150, small)]))
    io.write_model(model, tmp_path / "sparse")
    seen = []
    undistort_model(tmp_path / "sparse", images, tmp_path / "out", 160, lambda k, n: seen.append((k, n)))
    out = io.read_model(tmp_path / "out" / "sparse")
    (_, kind, w, h, _), = io.read_cameras(out.cameras_bin)
    cam = undistorted_camera("FULL_OPENCV", small, 200, 150, 160)
    assert kind == PINHOLE and (w, h) == (cam.width, cam.height) and w == 160
    assert cv2.imread(str(tmp_path / "out" / "images" / "a.jpg")).shape == (h, w, 3)
    assert seen == [(1, 1)]


def _model(tmp_path, size, params, model_id=6, names=("a.jpg",)) -> None:
    io.write_model(io.Model(names=list(names), image_ids=list(range(1, len(names) + 1)),
                            rotations=np.repeat(np.eye(3)[None], len(names), 0),
                            centres=np.zeros((len(names), 3)), camera_ids=[1] * len(names),
                            points=np.zeros((0, 3)), colours=np.zeros((0, 3), np.uint8),
                            cameras_bin=io.write_cameras([(1, model_id, *size, params)])),
                   tmp_path / "sparse")


def test_a_camera_without_a_lens_is_only_area_filtered() -> None:
    rng = np.random.default_rng(1)
    photo = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
    assert np.array_equal(training_picture(photo, None, (160, 120)),
                          cv2.resize(photo, (160, 120), interpolation=cv2.INTER_AREA))
    assert not has_lens("OPENCV", (100.0, 100.0, 50.0, 40.0, 0.0, 0.0, 0.0, 0.0))
    assert has_lens("FULL_OPENCV", LENS)


def test_the_area_filter_aliases_less_than_the_old_bilinear_reduction() -> None:
    # Stripes finer than the 1600 px grid can hold, at 2000 px: whatever reaches 1600 px is aliasing.
    width, height = 2000, 8
    x = np.arange(width) + 0.5
    lens = (1000.0, 1000.0, 1000.0, 4.0)
    cam = Pinhole(width, height, *lens).rescale(1600, height)
    map_x, map_y = remap_table("PINHOLE", lens, cam)
    new = old = 0.0
    for period in np.linspace(2.05, 2.45, 9):
        row = (0.5 + 0.5 * np.cos(2 * np.pi * x / period)).astype(np.float32)
        photo = np.dstack([np.repeat(row[None], height, 0)] * 3)
        new += np.var(training_picture(photo, None, (1600, height))[..., 0].mean(0))
        old += np.var(cv2.remap(photo, map_x, map_y, cv2.INTER_LINEAR)[..., 0].mean(0))
    assert new < 0.75 * old


def test_pictures_are_stored_once_with_full_colour_resolution(tmp_path) -> None:
    from PIL import Image, JpegImagePlugin
    rng = np.random.default_rng(2)
    write_training_picture(tmp_path / "a.jpg", rng.integers(0, 255, (64, 96, 3), dtype=np.uint8))
    with Image.open(tmp_path / "a.jpg") as im:
        assert JpegImagePlugin.get_sampling(im) == 0  # 4:4:4


def test_without_the_originals_the_pictures_are_those_before_53(tmp_path) -> None:
    """Training pictures from the copies (the default): the copies remapped bilinearly straight to the
    training size and written at JPEG quality 98, PNG for a PNG, byte for byte as before #53."""
    images = tmp_path / "images"
    images.mkdir()
    rng = np.random.default_rng(7)
    names = ("a.jpg", "b.png")
    for name in names:
        cv2.imwrite(str(images / name), cv2.GaussianBlur(rng.integers(0, 255, (150, 200, 3), dtype=np.uint8), (0, 0), 1.5))
    _model(tmp_path, (200, 150), LENS_SMALL, names=names)
    undistort_model(tmp_path / "sparse", images, tmp_path / "out", 120)
    target = undistorted_camera("FULL_OPENCV", LENS_SMALL, 200, 150, 120)
    (_, kind, w, h, params), = io.read_cameras(io.read_model(tmp_path / "out" / "sparse").cameras_bin)
    assert (kind, w, h, params) == (PINHOLE, target.width, target.height, (target.fx, target.fy, target.cx, target.cy))
    table = remap_table("FULL_OPENCV", LENS_SMALL, target)
    for name in names:
        before = cv2.remap(cv2.imread(str(images / name)), *table, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        cv2.imwrite(str(tmp_path / ("want" + Path(name).suffix)), before, [cv2.IMWRITE_JPEG_QUALITY, 98])
        assert (tmp_path / "out" / "images" / name).read_bytes() == (tmp_path / ("want" + Path(name).suffix)).read_bytes()


def test_a_lossless_photo_keeps_a_lossless_picture(tmp_path) -> None:
    """A PNG photo (e.g. a frame of a video) gives a PNG picture with exactly the reduced pixels, not a
    JPEG under the PNG's name."""
    images = tmp_path / "images"
    images.mkdir()
    rng = np.random.default_rng(5)
    photo = rng.integers(0, 255, (150, 200, 3), dtype=np.uint8)
    cv2.imwrite(str(images / "a.png"), photo)
    _model(tmp_path, (200, 150), (100.0, 100.0, 100.0, 75.0), model_id=1, names=("a.png",))
    undistort_model(tmp_path / "sparse", images, tmp_path / "out", 100, sources={"a.png": images / "a.png"})
    data = (tmp_path / "out" / "images" / "a.png").read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(picture, cv2.resize(photo, (100, 75), interpolation=cv2.INTER_AREA))


def test_the_table_in_bands_is_the_table_in_one_piece() -> None:
    target = Pinhole(301, 97, 120.0, 118.0, 150.0, 48.0)
    f, c, k = (a[0] for a in ref.full_params("FULL_OPENCV", np.asarray(LENS, float)[None]))
    u = ((np.arange(target.width) + 0.5 - target.cx) / target.fx)[None, :]
    v = ((np.arange(target.height) + 0.5 - target.cy) / target.fy)[:, None]
    k1, k2, p1, p2, k3, k4, k5, k6 = k
    r2 = u * u + v * v
    radial = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
    x = u * radial + 2 * p1 * u * v + p2 * (r2 + 2 * u * u)
    y = v * radial + 2 * p2 * u * v + p1 * (r2 + 2 * v * v)
    map_x, map_y = remap_table("FULL_OPENCV", LENS, target)
    assert np.array_equal(map_x, (f[0] * x + c[0] - 0.5).astype(np.float32))
    assert np.array_equal(map_y, (f[1] * y + c[1] - 0.5).astype(np.float32))


def test_the_originals_are_used_at_their_own_resolution(tmp_path) -> None:
    """The model's lens is for reduced copies (200 x 150); the originals are twice that size, and the
    picture is the full-resolution remap of the original reduced once."""
    images, originals = tmp_path / "images", tmp_path / "originals"
    images.mkdir()
    originals.mkdir()
    rng = np.random.default_rng(3)
    big = cv2.GaussianBlur(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8), (0, 0), 2.0)
    cv2.imwrite(str(originals / "a.png"), big)
    cv2.imwrite(str(images / "a.jpg"), cv2.resize(big, (200, 150), interpolation=cv2.INTER_AREA))
    small = tuple(p * 0.1 if i < 4 else p for i, p in enumerate(LENS))
    _model(tmp_path, (200, 150), small)
    undistort_model(tmp_path / "sparse", images, tmp_path / "out", 160, sources={"a.jpg": originals / "a.png"})
    (_, kind, w, h, (fx, fy, cx, cy)), = io.read_cameras(io.read_model(tmp_path / "out" / "sparse").cameras_bin)
    lens = scaled_params("FULL_OPENCV", small, 2.0, 2.0)
    full = undistorted_camera("FULL_OPENCV", lens, 400, 300)
    expected = full.rescale(w, h)
    assert kind == PINHOLE and w == 160
    assert np.allclose((fx, fy, cx, cy), (expected.fx, expected.fy, expected.cx, expected.cy))
    want = training_picture(big, cv2.convertMaps(*remap_table("FULL_OPENCV", lens, full), cv2.CV_16SC2), (w, h))
    write_training_picture(tmp_path / "want.jpg", want)
    assert (tmp_path / "out" / "images" / "a.jpg").read_bytes() == (tmp_path / "want.jpg").read_bytes()


def test_a_camera_falls_back_to_the_copies_when_an_original_is_missing(tmp_path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    for name in ("a.jpg", "b.jpg"):
        cv2.imwrite(str(images / name), np.full((150, 200, 3), 128, np.uint8))
    _model(tmp_path, (200, 150), (100.0, 100.0, 100.0, 75.0), model_id=1, names=("a.jpg", "b.jpg"))
    undistort_model(tmp_path / "sparse", images, tmp_path / "out", 0, sources={"a.jpg": tmp_path / "nope.jpg"})
    (_, _, w, h, params), = io.read_cameras(io.read_model(tmp_path / "out" / "sparse").cameras_bin)
    assert (w, h, params) == (200, 150, (100.0, 100.0, 100.0, 75.0))


def test_a_kept_lens_is_written_with_the_photo_only_reduced(tmp_path) -> None:
    """With keep_lens the camera keeps its distortion at the picture's size and the picture is the
    original reduced with an area filter, no remap, no crop (#54)."""
    images, originals = tmp_path / "images", tmp_path / "originals"
    images.mkdir()
    originals.mkdir()
    rng = np.random.default_rng(4)
    big = cv2.GaussianBlur(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8), (0, 0), 2.0)
    cv2.imwrite(str(originals / "a.png"), big)
    small = tuple(p * 0.1 if i < 4 else p for i, p in enumerate(LENS))
    _model(tmp_path, (200, 150), small)
    undistort_model(tmp_path / "sparse", images, tmp_path / "out", 160, sources={"a.jpg": originals / "a.png"},
                    keep_lens=True)
    (_, kind, w, h, params), = io.read_cameras(io.read_model(tmp_path / "out" / "sparse").cameras_bin)
    assert (kind, w, h) == (6, 160, 120)
    np.testing.assert_allclose(params, scaled_params("FULL_OPENCV", small, 0.8, 0.8), rtol=1e-12)
    expected = tmp_path / "expected.jpg"
    write_training_picture(expected, cv2.resize(big, (160, 120), interpolation=cv2.INTER_AREA))
    assert (tmp_path / "out" / "images" / "a.jpg").read_bytes() == expected.read_bytes()
