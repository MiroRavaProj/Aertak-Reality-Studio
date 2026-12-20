# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Rig frames (#56): a two-lens 360° camera's frame kept as its two lens pictures, with the rig beside it. The survey
takes it as a panorama; the scene for training has each lens as a Mei camera at the lens's own place."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from engine.data.colmap import load_colmap
from engine.frontend.scene import holdout_split
from engine.sfm import cube
from engine.sfm.undistort import MEI, undistort_model
from engine.survey import colmap_io as io
from engine.survey import insta360
from engine.survey.photos import read_photo

SIDE = 200


def rig() -> insta360.Rig:
    """Lenses with the shape of a level camera's factory calibration (looking down and up), 7 cm apart."""
    def lens(turn):
        return insta360.Lens((3750.5, 3750.4), (2624.2, 2612.2), 5248.0, turn, 1.504, (-0.0531, 0.1899, -0.529),
                             (-1.67e-4, 5.34e-4, 0.0, 0.0))
    half = cv2.Rodrigues(np.array([0.01, np.pi, 0.02]))[0]
    return insta360.Rig((lens(np.eye(3)), lens(half)), 0.0711, swapped=True, level=True)


def frames(folder, count=2):
    folder.mkdir(parents=True, exist_ok=True)
    insta360.save_rig(rig(), folder)
    paths = []
    for n in range(count):
        picture = np.random.default_rng(n).integers(0, 256, (SIDE, 2 * SIDE, 3), np.uint8)
        picture[:, SIDE:] //= 2  # The second picture (the first lens's: swapped) darker.
        paths.append(folder / f"frame_{n:06d}.jpg")
        cv2.imwrite(str(paths[-1]), picture, [cv2.IMWRITE_JPEG_QUALITY, 100])
    return paths


def test_the_rig_is_kept_as_it_was_fitted(tmp_path):
    insta360.save_rig(rig(), tmp_path)
    back = insta360.rig_of(tmp_path / "any.jpg")
    assert insta360.rig_record(back) == insta360.rig_record(rig())
    assert insta360.natively(back) and insta360.rig_of(tmp_path.parent / "any.jpg") is None


def test_a_rig_frame_is_a_panorama_to_the_survey(tmp_path):
    path = frames(tmp_path / "photos", 1)[0]
    assert read_photo(path, path.parent, need_gps=False).panorama


@pytest.mark.parametrize("metre", [0.0, 2.0])
def test_a_rig_frame_becomes_two_mei_cameras_at_the_lenses_places(tmp_path, metre):
    paths = frames(tmp_path / "photos")
    names = [cube.photo_name(p.name) for p in paths]
    tile, _ = cube.sheet_tile(2 * SIDE)
    turns = np.stack([cv2.Rodrigues(np.array(r))[0] for r in ([0.1, 0.2, 0.3], [-0.2, 0.5, 0.1])])
    model = io.Model(names=names, image_ids=[1, 2], rotations=turns, centres=np.array([[1.0, 2, 3], [4, 5, 6]]),
                     camera_ids=[1, 1], points=np.random.default_rng(0).normal(size=(20, 3)),
                     colours=np.zeros((20, 3), np.uint8),
                     cameras_bin=io.write_cameras([(1, cube.CUBE, tile, tile, tuple(cube.camera_params(tile)))]))
    io.write_model(model, tmp_path / "sparse")
    images = tmp_path / "images"
    images.mkdir()
    seen = []
    undistort_model(tmp_path / "sparse", images, tmp_path / "out", 100, lambda k, n: seen.append((k, n)),
                    originals=dict(zip(names, paths)), metre=metre)
    assert seen[-1] == (2, 2)
    out = io.read_model(tmp_path / "out" / "sparse")
    lenses = [cube.lens_name(n, k) for n in names for k in range(2)]
    assert out.names == lenses
    cameras = {c[0]: c for c in io.read_cameras(out.cameras_bin)}
    # As sharp in the middle as faces of 100 pixels (a focal length of 50): 3750.5 * 200 / 5248 / 2.504 = 57 pixels
    # a radian at 200 pixels, so 175.
    size = insta360.lens_side(rig(), SIDE, 50.0)
    assert size == 175 == round(SIDE * 50 / (3750.5 * SIDE / 5248 / 2.504))
    assert {c[1] for c in cameras.values()} == {MEI} and all(c[2:4] == (size, size) for c in cameras.values())
    for k in range(2):
        cid = out.camera_ids[k]
        assert cameras[cid][4] == pytest.approx(insta360.lens_params(rig(), k, size))
        assert out.camera_ids[2 + k] == cid  # One camera for each lens, for every frame.
    for f in range(2):
        for k in range(2):
            turn, centre = insta360.lens_place(rig(), k, metre)
            row = 2 * f + k
            assert np.allclose(out.rotations[row], turn @ turns[f])
            assert np.allclose(out.centres[row], model.centres[f] + turns[f].T @ centre)
        apart = np.linalg.norm(out.centres[2 * f] - out.centres[2 * f + 1])
        assert apart == pytest.approx(0.0711 * metre)
        # The lenses look down and up: along the panorama's y.
        assert abs((out.rotations[2 * f][2] @ turns[f].T)[1]) == pytest.approx(1, abs=0.03)
    # Each picture is its own lens's: the first lens's is the darker, second half of the frame (swapped).
    first, second = (cv2.imread(str(tmp_path / "out" / "images" / n)) for n in lenses[:2])
    assert first.shape == (size, size, 3) and first.mean() < 0.7 * second.mean()

    (tmp_path / "out" / "sparse").rename(tmp_path / "out" / "sparse0")
    (tmp_path / "out" / "sparse").mkdir()
    (tmp_path / "out" / "sparse0").rename(tmp_path / "out" / "sparse" / "0")
    scene = load_colmap(tmp_path / "out")
    assert [im.camera.lens.model for im in scene.images] == ["mei"] * 4
    assert scene.images[0].camera.lens.xi == pytest.approx(1.504)
    test, train = holdout_split(4, 2, True, [im.image_name for im in scene.images])
    assert test == [0, 1] and train == [2, 3]  # A frame is held out whole.


def test_hide_below_leaves_out_what_is_under_the_camera_in_each_lens():
    """A level camera's first lens looks straight down: the middle of its picture is hidden, nothing of the other's."""
    from engine.data.colmap import _projection_matrix
    from engine.data.dataset import Camera, simple_camera
    from engine.data.distortion import lens_below, lens_of
    down = insta360.lens_down(rig())
    assert np.allclose(down[0], [0, 0, 1]) and down[1][2] < -0.99
    said = {"hide_below": 30.0, "lens_down": {"f.360.jpg": down}}
    side = 120
    hidden = []
    for k in range(2):
        params = insta360.lens_params(rig(), k, side)
        base = simple_camera(side, side, eye=(0.0, 0.0, -3.0), target=(0.0, 0.0, 0.0))
        camera = Camera(base.view_matrix, _projection_matrix(*params[:4], side, side, 0.01, 100.0), (side, side),
                        lens=lens_of("MEI", params, side, side))
        hidden.append(lens_below(camera, side, side, said, "f.360.jpg", k))
        assert lens_below(camera, side, side, said, "g.360.jpg", k) is None
    assert hidden[0][side // 2, side // 2] and not hidden[0][0, 0] and not hidden[1].any()
    # 30 degrees from the axis: about 0.27 of the way to the circle's edge at 100 degrees, more (the lens squeezes
    # the rim).
    radius = np.sqrt(hidden[0].sum() / np.pi) / (side / 2)
    assert 0.25 < radius < 0.45
