# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Panorama faces cut from the original when training reads them, and the second, turned set of faces (#57)."""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from engine.common import ram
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
    monkeypatch.setattr(cube, "read", lambda path, *a: (decoded.append(path) if not a else None) or read(path, *a))
    want = cube.cut(read(tmp_path / "a.png"), SIZE, SIZE / 2, sets=2)
    P.cutter(folder, 2)
    for k in [*range(12)]:
        got = read_colmap_image(entry(cube.face_name("a.360.png", k)), folder, SIZE, SIZE)
        np.testing.assert_array_equal(got, cv2.cvtColor(want[k], cv2.COLOR_BGR2RGB))
    assert decoded == [tmp_path / "a.png"]  # One whole decode for all twelve, then forgotten.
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


def test_the_turned_set_is_left_out_when_the_pictures_would_not_fit_in_memory(tmp_path, monkeypatch, capsys):
    root = scene(tmp_path)
    pictures = 25 * SIZE * SIZE * 3  # 13 pictures, with the turned ones 25.
    monkeypatch.setattr(ram, "free_ram_bytes", lambda: int(2.1 * pictures))
    assert len(load_colmap(root, downsample=1, face_sets=2).images) == 25
    monkeypatch.setattr(ram, "free_ram_bytes", lambda: int(1.9 * pictures))
    assert len(load_colmap(root, downsample=1, face_sets=2).images) == 13
    assert "train on one set of faces, not 2" in capsys.readouterr().out
    monkeypatch.setattr(ram, "free_ram_bytes", lambda: None)  # Not known: as asked.
    assert len(load_colmap(root, downsample=1, face_sets=2).images) == 25


def cuts_at_once(tmp_path, monkeypatch, free):
    """How many panoramas are cut at the same time by eight threads, with ``free`` bytes of RAM free."""
    folder = scene(tmp_path, tuple("abcdef")) / "images"
    monkeypatch.setattr(P, "_cutting", None)
    monkeypatch.setattr(ram, "free_ram_bytes", lambda: free)
    busy, most, lock, cut = [0], [0], threading.Lock(), cube.cut

    def slow(*a, **k):
        with lock:
            busy[0] += 1
            most[0] = max(most[0], busy[0])
        time.sleep(0.05)
        try:
            return cut(*a, **k)
        finally:
            with lock:
                busy[0] -= 1
    monkeypatch.setattr(cube, "cut", slow)
    names = [cube.face_name(f"{p}.360.png", 0) for p in "abcdef"]
    with ThreadPoolExecutor(8) as pool:
        assert all(f is not None for f in pool.map(lambda n: P.face(folder, n), names))
    return most[0]


def test_two_panoramas_are_cut_at_a_time(tmp_path, monkeypatch):
    assert cuts_at_once(tmp_path, monkeypatch, 1 << 40) == P.MOST_CUTTING == 2


def test_one_panorama_is_cut_at_a_time_when_memory_is_short(tmp_path, monkeypatch):
    sphere_pixels = 768 * 384
    assert cuts_at_once(tmp_path, monkeypatch, 4 * P.CUT_BYTES_PER_PIXEL * sphere_pixels) == 1


def test_panoramas_asked_for_one_face_are_not_all_kept(tmp_path, monkeypatch):
    folder = scene(tmp_path, tuple("abcdef")) / "images"
    cutter = P.cutter(folder)
    cuts, cut = [], cube.cut
    monkeypatch.setattr(cube, "cut", lambda *a, **k: cuts.append(1) or cut(*a, **k))
    for p in "abcdef":
        P.face(folder, cube.face_name(f"{p}.360.png", 0))
    assert list(cutter._cuts) == [f"{p}.360.png" for p in "cdef"]
    P.face(folder, cube.face_name("f.360.png", 1))  # Still kept: not cut again.
    P.face(folder, cube.face_name("a.360.png", 1))  # Dropped: cut again.
    assert len(cuts) == 7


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
    one = holdout_split(len(names), 2, True, names, train_sets=1)
    assert one == ([*range(6), *range(12, 18)], [*range(6, 12), 18])
    turned = holdout_split(len(names), 2, True, names, train_sets=1, test_set=1)
    assert turned == ([*range(19, 25), *range(31, 37)], [*range(6, 12), 18])
    assert holdout_split(len(names), 2, False, names, train_sets=1)[0] == list(range(19))


# --- panoramas that show a part of the sphere -------------------------------------------------------


def band_picture(tmp_path, gpano: bool, top: int = 96, bottom: int = 288):
    """Rows ``top`` to ``bottom`` of a sphere 384 rows high (by default its middle half): in a file of its own
    that says where it lies, or with black above and below."""
    full = sphere(768)
    if gpano:
        from tests.test_panorama_photos import save
        return save(tmp_path / "band.jpg", full[top:bottom], {
            "ProjectionType": "equirectangular", "FullPanoWidthPixels": 768, "FullPanoHeightPixels": 384,
            "CroppedAreaImageWidthPixels": 768, "CroppedAreaImageHeightPixels": bottom - top,
            "CroppedAreaTopPixels": top})
    framed = full.copy()
    framed[:top] = framed[bottom:] = 0
    cv2.imwrite(str(tmp_path / "band.png"), framed)
    return tmp_path / "band.png"


def test_a_part_sphere_panorama_is_put_in_its_place(tmp_path):
    for gpano in (True, False):
        path = band_picture(tmp_path, gpano)
        where = cube.place(path)
        assert (where.wide, where.high) == (768, 384) and where.box == (0, 96, 768, 288), gpano
        assert not where.whole and where.share == 0.5
        whole = cube.read_sphere(path)
        assert whole.shape == (384, 768, 3) and not whole[:96].any() and not whole[288:].any()
        assert cube.width_of(path) == 768


def test_only_what_a_part_sphere_panorama_shows_is_used(tmp_path):
    where = cube.place(band_picture(tmp_path, True))
    shown = cube.covered(where, 64, 32.0, cube.turns(2))
    share = shown.reshape(12, -1).mean(1)
    assert (share[:4] > 0.98).all() and (0.1 < share[4:]).all() and (share[4:] < 0.95).all()
    narrow = cube.Place(768, 384, (0, 140, 768, 244))  # Within 24 degrees of the horizon: up and down see nothing.
    assert not cube.covered(narrow, 64, 32.0, cube.turns(1))[4:].any()
    d = np.random.default_rng(2).normal(size=(4000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    latitude = np.degrees(np.arcsin(d[:, 1]))
    keep = cube.covered_ways(where, d)
    assert keep[np.abs(latitude) < 40].all() and not keep[np.abs(latitude) > 46].any()
    assert cube.covered(cube.Place(8, 4, (0, 0, 8, 4)), 16, 8.0, cube.turns(1)).all()


def test_a_part_sphere_panorama_leaves_out_its_empty_faces_and_says_where_it_lies(tmp_path):
    from engine.sfm.undistort import undistort_model
    original = band_picture(tmp_path, True, 140, 244)
    images = tmp_path / "images"
    images.mkdir()
    tile, _ = cube.sheet_tile(768)
    model = io.Model(names=["band.360.jpg"], image_ids=[1], rotations=np.eye(3)[None], centres=np.zeros((1, 3)),
                     camera_ids=[1], points=np.zeros((0, 3)), colours=np.zeros((0, 3), np.uint8),
                     cameras_bin=io.write_cameras([(1, cube.CUBE, tile, tile, tuple(cube.camera_params(tile)))]))
    io.write_model(model, tmp_path / "sparse")
    undistort_model(tmp_path / "sparse", images, tmp_path / "out", 200, originals={"band.360.jpg": original})
    out = io.read_model(tmp_path / "out" / "sparse")
    assert sorted(out.names) == sorted(cube.face_name("band.360.jpg", k) for k in range(4))
    assert P.parts(tmp_path / "out" / "images") == {"band.360.jpg": cube.place(original)}
    face = cube.face_name("band.360.jpg", 0)
    shown = P.shown_in(tmp_path / "out" / "images", "band.360.jpg", 64, 0)
    assert 0.4 < shown.mean() < 0.6  # Within 24 degrees of the horizon.
    got = read_colmap_image(entry(face), tmp_path / "out" / "images", 64, 64)
    assert got.shape == (64, 64, 3)


def test_the_turned_set_of_a_part_sphere_panorama_keeps_the_faces_that_show_it(tmp_path):
    root = scene(tmp_path, ("a",))
    narrow = cube.Place(768, 384, (0, 176, 768, 208))  # Within 7.5 degrees of the horizon.
    P.write(root / "images", places={"a.360.png": narrow})
    added = load_colmap(root, downsample=1, face_sets=2).images[7:]
    shares = cube.covered(narrow, 64, 32.0, cube.turns(2)).reshape(12, -1).mean(1)
    want = [cube.face_name("a.360.png", k) for k in range(6, 12) if shares[k] >= 0.05]
    assert [e.image_name for e in added] == want and 0 < len(want) < 6
