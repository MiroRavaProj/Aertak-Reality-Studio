# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Panorama faces cut from the original when training reads them, and the second, turned set of faces (#57)."""
from __future__ import annotations

import os

import cv2
import numpy as np

from engine.data import panoramas as P
from engine.data.colmap import ColmapImageEntry, load_colmap, read_colmap_image
from engine.frontend.scene import holdout_split
from engine.sfm import cube
from engine.survey import colmap_io as io
from tests.test_panorama_photos import sphere

SIZE = 96


def scene(tmp_path, panoramas=("a", "b")):
    """A scene of panoramas whose faces are listed, not written, and one ordinary photo."""
    images = tmp_path / "scene" / "images"
    images.mkdir(parents=True)
    cv2.imwrite(str(images / "z.jpg"), sphere(200)[:80, :100])
    rng = np.random.default_rng(0)
    names, rotations, centres, cams = [], [], [], []
    for k, p in enumerate(panoramas):
        original = tmp_path / f"{p}.png"
        cv2.imwrite(str(original), sphere(768, seed=k))
        P.write(images, add={f"{p}.360.png": P.Source(original, SIZE)})
        turn = cv2.Rodrigues(rng.normal(0, 1, 3))[0]
        for f in range(6):
            names.append(cube.face_name(f"{p}.360.png", f))
            rotations.append(cube.ROTATIONS[f] @ turn)
            centres.append([k, 2.0 * k, 1.0])
            cams.append(1)
    names.append("z.jpg")
    rotations.append(np.eye(3))
    centres.append([5.0, 5, 5])
    cams.append(2)
    model = io.Model(names=names, image_ids=list(range(1, len(names) + 1)), rotations=np.array(rotations),
                     centres=np.array(centres), camera_ids=cams, points=np.zeros((0, 3)),
                     colours=np.zeros((0, 3), np.uint8), cameras_bin=io.write_cameras([
                         (1, 1, SIZE, SIZE, (SIZE / 2, SIZE / 2, SIZE / 2, SIZE / 2)),
                         (2, 1, 100, 80, (90.0, 90, 50, 40))]))
    io.write_model(model, tmp_path / "scene" / "sparse" / "0")
    return tmp_path / "scene"


def entry(name):
    return ColmapImageEntry(image_id=1, image_name=name, camera=None)


def test_a_face_is_cut_from_the_original_when_it_has_no_file(tmp_path, monkeypatch):
    folder = scene(tmp_path) / "images"
    decoded = []
    read = cube.read
    monkeypatch.setattr(cube, "read", lambda path, *a: decoded.append(path) or read(path, *a))
    want = cube.cut(read(tmp_path / "a.png"), SIZE, SIZE / 2, sets=2)
    P.cutter(folder, 2)
    for k in [*range(12)]:
        got = read_colmap_image(entry(cube.face_name("a.360.png", k)), folder, SIZE, SIZE)
        np.testing.assert_array_equal(got, cv2.cvtColor(want[k], cv2.COLOR_BGR2RGB))
    assert decoded == [tmp_path / "a.png"]  # One decode for all twelve, then forgotten.
    assert not P.cutter(folder)._cuts
    half = read_colmap_image(entry(cube.face_name("b.360.png", 2)), folder, SIZE // 2, SIZE // 2)
    assert half.shape == (SIZE // 2, SIZE // 2, 3)
    assert read_colmap_image(entry("z.jpg"), folder, 100, 80).shape == (80, 100, 3)


def test_a_new_alignment_is_read_again(tmp_path):
    folder = scene(tmp_path, ("a",)) / "images"
    assert set(P.cutter(folder).found) == {"a.360.png"}
    P.write(folder, add={"c.360.png": P.Source(tmp_path / "a.png", SIZE)})
    os.utime(folder / cube.BELOW_FILE, ns=(1, 10**18))
    assert set(P.cutter(folder).found) == {"a.360.png", "c.360.png"}


def test_the_turned_set_is_added_after_every_other_picture(tmp_path):
    root = scene(tmp_path)
    one = load_colmap(root, downsample=1, face_sets=1)
    two = load_colmap(root, downsample=1, face_sets=2)
    assert [e.image_name for e in two.images[:13]] == [e.image_name for e in one.images]
    for a, b in zip(one.images, two.images):
        np.testing.assert_array_equal(a.camera.view_matrix, b.camera.view_matrix)
    added = two.images[13:]
    assert [e.image_name for e in added] == [cube.face_name(f"{p}.360.png", k) for p in "ab" for k in range(6, 12)]
    assert len({e.image_id for e in two.images}) == len(two.images)
    turns = cube.turns(2)
    for e in added:
        photo, k = cube.split_name(e.image_name)
        front = next(x for x in one.images if x.image_name == cube.face_name(photo, 0))
        view, ref = e.camera.view_matrix.astype(np.float64), front.camera.view_matrix.astype(np.float64)
        np.testing.assert_allclose(view[:3, :3], turns[k] @ ref[:3, :3], atol=1e-6)
        centre = lambda v: -v[:3, :3].T @ v[:3, 3]  # noqa: E731
        np.testing.assert_allclose(centre(view), centre(ref), atol=1e-5)
        np.testing.assert_array_equal(e.camera.proj_matrix, front.camera.proj_matrix)
    assert one.scene_extent == two.scene_extent


def test_scenes_with_face_files_train_on_one_set(tmp_path):
    root = scene(tmp_path)
    (root / "images" / cube.BELOW_FILE).unlink()
    assert len(load_colmap(root, downsample=1, face_sets=2).images) == 13


def test_a_held_out_panorama_is_scored_on_its_first_set_and_not_trained():
    names = [cube.face_name(f"{p}.360.jpg", k) for p in "abc" for k in range(6)] + ["d.jpg"]
    names += [cube.face_name(f"{p}.360.jpg", k) for p in "abc" for k in range(6, 12)]
    test, train = holdout_split(len(names), 2, True, names)
    assert test == [*range(6), *range(12, 18)]
    assert train == [*range(6, 12), 18, *range(25, 31)]
    everything = holdout_split(len(names), 2, False, names)
    assert everything == (list(range(len(names))), list(range(len(names))))
