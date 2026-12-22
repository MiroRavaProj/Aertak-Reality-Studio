"""Triangulation and track maintenance of ``engine.sfm.tracks`` against the float64 reference of
Keystone's in ``engine.sfm.reference``."""
from __future__ import annotations

import re

import numpy as np
import pytest

from engine.backend.compute.device import SHADERS_DIR
from engine.sfm import reference as ref
from engine.sfm import tracks as tracks_module
from engine.sfm.state import SceneState
from engine.sfm.tracks import Tracks
from test_sfm_camera import HEIGHT, WIDTH, make_params


def make_track_scene(name: str, seed: int, n_images: int = 24, n_points: int = 300, offset=(30.0, -20.0, 5.0)):
    """Downward-looking cameras over a rough ground; keypoints are the visible projections plus
    noise and clutter, matched along the true tracks, with some tracks cut and some false matches."""
    rng = np.random.default_rng(seed)
    params = make_params(name, rng)
    offset = np.asarray(offset)
    down = np.diag([1.0, -1.0, -1.0])
    rotations = ref.so3_exp(rng.normal(0, 0.06, (n_images, 3))) @ down
    centres = offset + np.column_stack([rng.uniform(-25, 25, (n_images, 2)), rng.uniform(35, 50, n_images)])
    translations = -np.einsum("nij,nj->ni", rotations, centres)
    points = offset + np.column_stack([rng.uniform(-35, 35, (n_points, 2)), rng.normal(0, 3, n_points)])
    image_camera = rng.integers(0, 2, n_images)
    keypoints, owner = [], []
    for i in range(n_images):
        cam = np.einsum("ij,nj->ni", rotations[i], points) + translations[i]
        pixels, valid = ref.project(name, np.repeat(params[image_camera[i]][None], n_points, 0), cam)[:2]
        radius = np.linalg.norm(cam[:, :2] / cam[:, 2:], axis=1)
        seen = valid & (radius < 0.7) & (pixels[:, 0] > 0) & (pixels[:, 0] < WIDTH) & (pixels[:, 1] > 0) \
            & (pixels[:, 1] < HEIGHT) & (rng.random(n_points) < 0.85)
        ids = np.flatnonzero(seen)
        xy = pixels[ids] + rng.normal(0, 0.6, (len(ids), 2))
        wrong = rng.random(len(ids)) < 0.03  # gross outliers
        xy[wrong] += rng.uniform(-80, 80, (wrong.sum(), 2))
        clutter = rng.uniform([0, 0], [WIDTH, HEIGHT], (20, 2))
        keypoints.append(np.concatenate([xy, clutter]).astype(np.float32).astype(np.float64))
        owner.append(np.concatenate([ids, np.full(20, -1)]))
    offsets = np.concatenate([[0], np.cumsum([len(k) for k in keypoints])])
    cut = rng.random(n_points) < 0.15  # tracks split in two halves of the images
    pair_images, matches, match_pair = [], [], []
    for i in range(n_images):
        for j in range(i + 1, n_images):
            a = {p: k for k, p in enumerate(owner[i]) if p >= 0}
            m = [(a[p], k) for k, p in enumerate(owner[j]) if p >= 0 and p in a
                 and not (cut[p] and (i < n_images // 2) != (j < n_images // 2))]
            m = np.asarray(m, np.int64).reshape(-1, 2)
            if len(m) < 5:
                continue
            m = m[rng.random(len(m)) < 0.8]
            false = rng.integers(0, [len(owner[i]), len(owner[j])], (max(1, len(m) // 40), 2))
            m = np.concatenate([m, false])
            pair_images.append((i, j))
            matches.append(m + [offsets[i], offsets[j]])
            match_pair.append(np.full(len(m), len(pair_images) - 1))
    sizes = np.tile([HEIGHT, WIDTH], (n_images, 1))
    return dict(name=name, params=params, image_camera=image_camera, rotations=rotations,
                translations=translations, points=points, keypoints=keypoints, sizes=sizes,
                pair_images=np.asarray(pair_images), matches=np.concatenate(matches),
                match_pair=np.concatenate(match_pair), owner=np.concatenate(owner))


def gpu_tracks(device, scene, **kw) -> Tracks:
    state = SceneState(device, scene["name"], scene["params"], scene["image_camera"], scene["rotations"],
                       scene["translations"], np.zeros((0, 3)), np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)))
    return Tracks(state, scene["keypoints"], scene["matches"], scene["match_pair"], scene["pair_images"],
                  scene["sizes"], **kw)


def reference_tracks(scene, **kw) -> ref.TrackState:
    return ref.TrackState(scene["name"], scene["params"], scene["image_camera"], scene["rotations"],
                          scene["translations"], scene["keypoints"], scene["matches"], scene["match_pair"],
                          scene["pair_images"], scene["sizes"], **kw)


def assert_same(gpu: Tracks, cpu: ref.TrackState, tol=1e-6):
    """Same point of every keypoint and same points (live ones, in id order)."""
    point_of, xyz, alive = gpu.read()
    np.testing.assert_array_equal(point_of, cpu.point_of)
    np.testing.assert_array_equal(alive, cpu.alive)
    np.testing.assert_allclose(xyz[alive], cpu.xyz[cpu.alive], rtol=0, atol=tol)


@pytest.mark.parametrize("name", ["PINHOLE", "OPENCV", "FULL_OPENCV"])
def test_alignment_steps_match_the_reference(gpu_device, name):
    """Keystone's round: triangulate, complete and merge, retriangulate, then filters, on both."""
    scene = make_track_scene(name, 5)
    gpu, cpu = gpu_tracks(gpu_device, scene), reference_tracks(scene)
    images = np.ones(len(scene["rotations"]), bool)
    images[3] = False
    for step in ("triangulate_images", "complete_tracks", "merge_tracks", "retriangulate",
                 "filter_negative_depth", "complete_tracks", "merge_tracks", "filter_points"):
        args = (images,) if step == "triangulate_images" else ()
        changed = getattr(gpu, step)(*args), getattr(cpu, step)(*args)
        assert changed[0] == changed[1], step
        assert gpu.num_points == len(cpu.xyz), step
        assert_same(gpu, cpu)
    assert cpu.num_points > 150 and changed[0] > 0
    gpu.remove_dead(), cpu.remove_dead()
    gpu.compact(), cpu.compact()
    assert_same(gpu, cpu)


def test_the_same_photos_give_the_same_points_every_time(gpu_device):
    """The same photos triangulated 40 times: every run gives the reference's points. On an M5 Max many
    runs had a few wrong ones while the lanes of a group exchanged their error sums as pairs (#151)."""
    scene = make_track_scene("PINHOLE", 5)
    gpu, cpu = gpu_tracks(gpu_device, scene), reference_tracks(scene)
    images = np.ones(len(scene["rotations"]), bool)
    images[3] = False
    cpu.triangulate_images(images)
    wrong = {}
    for run in range(40):
        gpu.num_points = gpu.stream = 0
        gpu.point_of.write(np.full(gpu.num_keypoints, -1, np.int32))
        gpu.triangulate_images(images)
        point_of, xyz, _ = gpu.read()
        if not np.array_equal(point_of, cpu.point_of):
            wrong[run] = f"{len(xyz)} points, the reference has {len(cpu.xyz)}"
        elif (off := ~(np.abs(xyz - cpu.xyz).max(1) < 1e-6)).any():
            wrong[run] = np.flatnonzero(off).tolist()
    assert not wrong


def test_shared_reals_are_never_pairs():
    """Reals that lanes exchange go through SHARED_REAL, which keeps the high and low parts apart (#151)."""
    for path in (SHADERS_DIR / "sfm").glob("*.slang"):
        assert not re.search(r"groupshared\s+(real|df64)", path.read_text(encoding="utf-8")), path.name


def test_points_are_the_true_ones(gpu_device):
    scene = make_track_scene("OPENCV", 6)
    gpu = gpu_tracks(gpu_device, scene)
    gpu.triangulate_images(np.ones(len(scene["rotations"]), bool))
    gpu.filter_points()
    _, xyz, alive = gpu.read()
    assert alive.sum() > 150
    # Every live point lies near one of the scene's points.
    distance = np.linalg.norm(xyz[alive][:, None] - scene["points"][None], axis=2).min(1)
    assert np.median(distance) < 0.05 and np.percentile(distance, 95) < 0.3


def split_tracks(scene, cpu: ref.TrackState, seed=0):
    """Points triangulated by the reference, then a third of them split in two halves with
    slightly different positions, and a few with an observation moved far away."""
    rng = np.random.default_rng(seed)
    point_of, xyz = cpu.point_of.copy(), cpu.xyz.copy()
    extra = []
    for p in np.flatnonzero(cpu.alive):
        obs = np.flatnonzero(point_of == p)
        if len(obs) >= 4 and rng.random() < 0.33:
            half = obs[: len(obs) // 2]
            point_of[half] = len(xyz) + len(extra)
            extra.append(xyz[p] + rng.normal(0, 0.01, 3))
    xyz = np.concatenate([xyz, np.asarray(extra).reshape(-1, 3)])
    return point_of, xyz


def test_merge_and_complete_split_tracks(gpu_device):
    scene = make_track_scene("FULL_OPENCV", 7)
    cpu = reference_tracks(scene)
    cpu.triangulate_images(np.ones(len(scene["rotations"]), bool))
    point_of, xyz = split_tracks(scene, cpu)
    gpu = gpu_tracks(gpu_device, scene)
    for tracks in (gpu, cpu):
        if tracks is cpu:
            tracks.point_of, tracks.xyz, tracks.alive = point_of.copy(), xyz.copy(), np.ones(len(xyz), bool)
        else:
            tracks.load(point_of, xyz)
    assert gpu.merge_tracks() == cpu.merge_tracks() > 100
    assert_same(gpu, cpu)
    assert gpu.complete_tracks() == cpu.complete_tracks()
    assert_same(gpu, cpu)


def test_filters_on_moved_points(gpu_device):
    scene = make_track_scene("OPENCV", 8)
    cpu = reference_tracks(scene)
    cpu.triangulate_images(np.ones(len(scene["rotations"]), bool))
    rng = np.random.default_rng(3)
    xyz = cpu.xyz.copy()
    moved = rng.random(len(xyz)) < 0.2
    xyz[moved] += rng.normal(0, 0.3, (moved.sum(), 3))
    centres = cpu.centres(np.arange(len(scene["rotations"])))
    behind = np.flatnonzero(rng.random(len(xyz)) < 0.05)
    xyz[behind] = centres[rng.integers(0, len(centres), len(behind))] + [0, 0, 3.0]
    far = rng.random(len(xyz)) < 0.05
    xyz[far] = xyz[far] + 2000.0 * (xyz[far] - centres.mean(0))  # small triangulation angle
    gpu = gpu_tracks(gpu_device, scene)
    gpu.load(cpu.point_of, xyz)
    cpu.xyz = xyz
    assert gpu.filter_negative_depth() == cpu.filter_negative_depth() > 0
    assert_same(gpu, cpu)
    np.testing.assert_allclose(gpu.max_track_angle()[cpu.alive], cpu.max_track_angle()[cpu.alive], atol=2e-6)
    assert gpu.filter_points() == cpu.filter_points() > 0
    assert_same(gpu, cpu)


def test_create_points_with_sampled_pairs(gpu_device):
    """Sets above 15 members take random pairs (the same on both), and outliers go again."""
    scene = make_track_scene("PINHOLE", 9, n_images=40)
    cpu = reference_tracks(scene)
    # Sets: two true tracks each, so the second is triangulated from the first's outliers.
    labels, counts = np.unique(scene["owner"][scene["owner"] >= 0], return_counts=True)
    big = labels[counts >= 8]
    assert (counts >= 16).sum() > 10
    set_of_point = {p: i // 2 for i, p in enumerate(big)}
    members = np.flatnonzero(np.isin(scene["owner"], big))
    set_ids = np.array([set_of_point[p] for p in scene["owner"][members]])
    gpu = gpu_tracks(gpu_device, scene)
    assert gpu.create_points(set_ids, members) == cpu.create_points(set_ids, members) > 0
    assert_same(gpu, cpu)
    assert gpu.stream == cpu.stream > 1


def test_grids_split_below_the_group_limit(gpu_device, monkeypatch):
    """Dispatches of more groups than one dimension takes (D3D12: 65,535), forced small."""
    monkeypatch.setattr(tracks_module, "MAX_GROUPS", 2)
    scene = make_track_scene("OPENCV", 5)
    gpu, cpu = gpu_tracks(gpu_device, scene), reference_tracks(scene)
    images = np.ones(len(scene["rotations"]), bool)
    for step in ("triangulate_images", "complete_tracks", "merge_tracks", "retriangulate", "filter_points"):
        args = (images,) if step == "triangulate_images" else ()
        assert getattr(gpu, step)(*args) == getattr(cpu, step)(*args), step
    assert_same(gpu, cpu)
