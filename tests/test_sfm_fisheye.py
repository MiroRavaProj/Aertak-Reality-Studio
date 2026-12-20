"""Fisheye cameras (#55): OPENCV_FISHEYE in the float64 reference against OpenCV and finite differences,
the shaders against the reference, the faces a fisheye's features are found on, and fisheye photos
rendered from panoramas with known poses aligned end to end."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from engine.sfm import cube
from engine.sfm import fisheye as fe
from engine.sfm import reference as ref

sys.path.insert(0, str(Path(__file__).parent))
import fisheye_synth as synth  # noqa: E402

NAME = ref.FISHEYE
LENS = np.array([620.0, 618.0, 803.0, 597.0, -0.035, 0.004, -6e-4, 5e-5])  # 1600 x 1200, near equisolid
SIZE = (1600, 1200)


def points_at(theta: np.ndarray, rng, depth=(2.0, 30.0)) -> np.ndarray:
    """Camera-frame points at these angles from the axis, all around it."""
    phi = rng.uniform(0, 2 * np.pi, len(theta))
    ways = np.column_stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    return ways * rng.uniform(*depth, (len(theta), 1))


# --- the reference -----------------------------------------------------------------------------------


def test_reference_matches_opencv_fisheye():
    rng = np.random.default_rng(0)
    x = points_at(rng.uniform(0, np.radians(84), 3000), rng)
    pixels, valid = ref.project(NAME, np.repeat(LENS[None], len(x), 0), x)[:2]
    K = np.array([[LENS[0], 0, LENS[2]], [0, LENS[1], LENS[3]], [0, 0, 1]])
    expected = cv2.fisheye.projectPoints(x[:, None], np.zeros(3), np.zeros(3), K, LENS[4:8])[0].reshape(-1, 2)
    assert valid.all()
    assert np.abs(pixels - expected).max() < 1e-8
    # OpenCV's undistortion clamps the distorted angle at 90 degrees: compared below it.
    below = ref.theta_d(np.repeat(LENS[None, 4:8], len(x), 0), np.arctan2(np.hypot(x[:, 0], x[:, 1]), x[:, 2]))[0] \
        < 0.95 * np.pi / 2
    back, ok = ref.undistort(NAME, np.repeat(LENS[None], below.sum(), 0), pixels[below])
    opencv = cv2.fisheye.undistortPoints(pixels[below][:, None], K, LENS[4:8],
                                         criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-14))
    assert ok.all()
    assert np.abs(back - opencv.reshape(-1, 2)).max() < 1e-7
    assert np.abs(back - x[below, :2] / x[below, 2:]).max() < 1e-9


def test_reference_sees_past_ninety_degrees_and_no_further_than_its_limit():
    rng = np.random.default_rng(1)
    theta = rng.uniform(0, np.radians(170), 4000)
    x = points_at(theta, rng)
    params = np.repeat(LENS[None], len(x), 0)
    pixels, valid = ref.project(NAME, params, x)[:2]
    assert valid.all()
    rays, ok = ref.fisheye_rays(params, pixels)
    assert ok.all()
    assert np.abs(rays - x / np.linalg.norm(x, axis=1, keepdims=True)).max() < 1e-10
    beyond = points_at(np.full(50, ref.THETA_LIMIT + 0.01), rng)
    assert not ref.project(NAME, np.repeat(LENS[None], 50, 0), beyond)[1].any()
    folded = LENS.copy()  # A lens that stops widening outward is not trusted past its fold.
    folded[4] = -0.5
    assert not ref.project(NAME, np.repeat(folded[None], 1, 0), points_at(np.array([1.4]), rng))[1].any()


def test_reference_jacobians_at_wide_angles_match_finite_differences():
    rng = np.random.default_rng(2)
    x = points_at(np.r_[0.0, rng.uniform(0, np.radians(165), 300)], rng, depth=(1.0, 5.0))
    params = np.repeat(LENS[None], len(x), 0)
    _, valid, d_point, d_params = ref.project(NAME, params, x)
    assert valid.all()
    h = 1e-6
    numeric = np.zeros_like(d_point)
    for k in range(3):
        step = np.zeros(3)
        step[k] = h
        numeric[:, :, k] = (ref.project(NAME, params, x + step)[0] - ref.project(NAME, params, x - step)[0]) / (2 * h)
    numeric_params = np.zeros_like(d_params)
    for k in range(8):
        p = params.copy()
        step = h * max(1.0, abs(LENS[k]))
        p[:, k] += step
        plus = ref.project(NAME, p, x)[0]
        p[:, k] -= 2 * step
        numeric_params[:, :, k] = (plus - ref.project(NAME, p, x)[0]) / (2 * step)
    scale = np.abs(d_point).max(axis=(1, 2))[:, None, None]
    assert (np.abs(numeric - d_point) / scale).max() < 1e-5
    scale = np.abs(d_params).max(axis=(1, 2))[:, None, None]
    assert (np.abs(numeric_params - d_params) / scale).max() < 1e-5


def test_a_fisheyes_faces_only_say_where_its_points_must_lie():
    """With faces, a fisheye's residual is its own projection, valid while the point is in front of
    the observation's face."""
    rng = np.random.default_rng(3)
    n = 400
    x = points_at(rng.uniform(0, np.radians(150), n), rng)
    face = cube.face_of(x)
    face[:20] = np.array([2, 3, 0, 1, 5, 4])[face[:20]]  # The opposite face: those points are behind it.
    args = (NAME, LENS[None], np.eye(3)[None], np.zeros((1, 3)), x, np.zeros(1, int), np.zeros(n, int), np.arange(n),
            np.zeros((n, 2)))
    plain, plain_valid = ref.residuals(*args)
    faced, faced_valid = ref.residuals(*args, obs_face=face)
    ahead = np.einsum("nj,nj->n", cube.ROTATIONS[face][:, 2], x) > 0
    assert (faced_valid == (plain_valid & ahead)).all() and not ahead[:20].any() and ahead[20:].all()
    assert np.array_equal(faced[faced_valid], plain[faced_valid])


# --- the shaders ---------------------------------------------------------------------------------


def fisheye_state(device, lenses=None):
    from engine.sfm.state import SceneState
    lenses = np.stack([LENS, LENS * [1.02, 1.02, 1, 1, 0.8, 1.2, 1, 1]]) if lenses is None else lenses
    return SceneState(device, NAME, lenses, np.zeros(1, int), np.eye(3)[None], np.zeros((1, 3)), np.zeros((0, 3)),
                      np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)))


def test_the_shader_projects_and_unprojects_wide_angles(gpu_device):
    rng = np.random.default_rng(4)
    state = fisheye_state(gpu_device)
    n = 4000
    x = points_at(np.r_[0.0, rng.uniform(0, np.radians(170), n - 1)], rng)
    cameras = rng.integers(0, 2, n)
    lenses = np.stack([LENS, LENS * [1.02, 1.02, 1, 1, 0.8, 1.2, 1, 1]])
    pixels, valid, d_point, d_params = state.project(x, cameras)
    e_pixels, e_valid, e_point, e_params = ref.project(NAME, lenses[cameras], x)
    assert valid.all() and e_valid.all()
    assert np.abs(pixels - e_pixels).max() < 2e-3
    scale = np.abs(e_point).max(axis=(1, 2))[:, None, None]
    assert (np.abs(d_point - e_point) / scale).max() < 1e-4
    scale = np.abs(e_params).max(axis=(1, 2))[:, None, None]
    assert (np.abs(d_params - e_params) / scale).max() < 1e-4
    rays, ok = state.rays(e_pixels, cameras)
    assert ok.all()
    assert np.abs(rays - x / np.linalg.norm(x, axis=1, keepdims=True)).max() < 2e-5
    beyond = points_at(np.full(64, ref.THETA_LIMIT + 0.02), rng)
    assert not state.project(beyond, np.zeros(64, int))[1].any()


def test_the_shader_residuals_with_faces_match_the_reference(gpu_device):
    from engine.sfm.state import SceneState
    rng = np.random.default_rng(5)
    n_images, n_points = 6, 600
    rotations = ref.so3_exp(rng.normal(0, 1.0, (n_images, 3)))
    centres = rng.normal(0, 0.5, (n_images, 3))
    translations = -np.einsum("nij,nj->ni", rotations, centres)
    points = rng.normal(0, 1, (n_points, 3))
    points = 8 * points / np.linalg.norm(points, axis=1, keepdims=True)
    obs_image, obs_point = (a.ravel() for a in np.meshgrid(np.arange(n_images), np.arange(n_points), indexing="ij"))
    camera = np.einsum("nij,nj->ni", rotations[obs_image], points[obs_point]) + translations[obs_image]
    face = cube.face_of(camera)
    seen = face != 2
    obs_image, obs_point, face, camera = obs_image[seen], obs_point[seen], face[seen], camera[seen]
    flip = rng.random(len(face)) < 0.02  # Some on the wrong face: behind it.
    face[flip] = (face[flip] + 1) % 6
    lenses = np.stack([LENS])
    pixels = ref.project(NAME, lenses[np.zeros(len(camera), int)], camera)[0]
    obs_xy = pixels + rng.normal(0, 0.5, pixels.shape)
    state = SceneState(gpu_device, NAME, lenses, np.zeros(n_images, int), rotations, translations, points,
                       obs_image, obs_point, obs_xy)
    state.set_observations(obs_image, obs_point, obs_xy, face)
    residuals, valid, j_camera, j_point = state.jacobians()
    expected, e_valid = ref.residuals(NAME, lenses, rotations, translations, points, np.zeros(n_images, int),
                                      obs_image, obs_point, obs_xy, obs_face=face)
    assert (valid == e_valid).all() and (~valid).sum() > 0
    assert not residuals[~valid].any() and not j_camera[~valid].any() and not j_point[~valid].any()
    assert np.abs(residuals[valid] - expected[valid]).max() < 1e-3


def test_tracks_of_fisheye_views_match_the_reference(gpu_device):
    from engine.sfm.state import SceneState
    from engine.sfm.tracks import Tracks
    rng = np.random.default_rng(6)
    n, n_points = 8, 600
    rotations = ref.so3_exp(rng.normal(0, 0.6, (n, 3)))
    centres = rng.uniform(-1.5, 1.5, (n, 3))
    translations = -np.einsum("nij,nj->ni", rotations, centres)
    ways = rng.normal(size=(n_points, 3))
    points = ways / np.linalg.norm(ways, axis=1, keepdims=True) * rng.uniform(6, 14, (n_points, 1))
    lenses = LENS[None]
    keypoints, faces, owner = [], [], []
    for i in range(n):
        x = points @ rotations[i].T + translations[i]
        xy, valid = ref.project(NAME, np.repeat(LENS[None], n_points, 0), x)[:2]
        valid &= np.arctan2(np.hypot(x[:, 0], x[:, 1]), x[:, 2]) < np.radians(95)
        valid &= (xy > 0).all(1) & (xy < SIZE).all(1)
        ids = np.flatnonzero(valid & (rng.random(n_points) < 0.8))
        xy = xy[ids] + rng.normal(0, 0.4, (len(ids), 2))
        wrong = rng.random(len(ids)) < 0.03
        xy[wrong] += rng.uniform(-60, 60, (wrong.sum(), 2))
        face = cube.face_of(x[ids])
        order = np.argsort(face, kind="stable")
        keypoints.append(xy[order])
        faces.append(face[order])
        owner.append(ids[order])
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            _, a, b = np.intersect1d(owner[i], owner[j], return_indices=True)
            if len(a) >= 15:
                pairs.append((i, j, np.stack([a, b], 1)))
    offsets = np.cumsum([0] + [len(k) for k in keypoints])
    matches = np.concatenate([m + offsets[[i, j]] for i, j, m in pairs])
    which = np.repeat(np.arange(len(pairs)), [len(m) for *_, m in pairs])
    sizes = np.array([SIZE[::-1]] * n)
    state = SceneState(gpu_device, NAME, lenses, np.zeros(n, int), rotations, translations, np.zeros((0, 3)),
                       np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)))
    gpu = Tracks(state, keypoints, matches, which, [(i, j) for i, j, _ in pairs], sizes, faces=faces)
    turns, shifts = gpu.view_poses()
    views, flat = gpu.view_image, np.concatenate(keypoints)
    first = np.array([np.flatnonzero(views == i)[0] for i in range(n)])
    cpu = ref.TrackState(NAME, lenses, np.zeros(len(views), int), turns, shifts,
                         [flat[gpu.view_of == v] for v in range(len(views))], matches, which,
                         [(first[i], first[j]) for i, j, _ in pairs], sizes[views], view_face=gpu.view_face)
    everything = np.ones(n, bool)
    gpu.triangulate_images(everything)
    cpu.triangulate_images(everything[views])
    for step in ("complete_tracks", "merge_tracks", "retriangulate", "filter_points", "filter_negative_depth"):
        assert getattr(gpu, step)() == getattr(cpu, step)(), step
    point_of, xyz, alive = gpu.read()
    np.testing.assert_array_equal(point_of, cpu.point_of)
    np.testing.assert_allclose(xyz[alive], cpu.xyz[cpu.alive], rtol=0, atol=1e-6)
    good = point_of >= 0
    assert good.mean() > 0.8
    assert np.median(np.linalg.norm(xyz[point_of[good]] - points[np.concatenate(owner)[good]], axis=1)) < 0.03


# --- features on faces ----------------------------------------------------------------------------


def test_the_image_circle_and_the_start_lens():
    disc = np.zeros((900, 1200), np.uint8)
    cv2.circle(disc, (610, 445), 430, 180, -1)
    disc = cv2.add(disc, np.random.default_rng(7).integers(0, 8, disc.shape, dtype=np.uint8))
    circle = fe.circle_of(disc)
    assert circle is not None
    assert abs(circle.cx - 610.5) < 2 and abs(circle.cy - 445.5) < 2 and abs(circle.radius - 430.5) < 2
    assert abs(fe.guess_focal(1200, 900, circle) - circle.radius / (np.pi / 2)) < 1e-9
    assert fe.circle_of(np.full((900, 1200), 120, np.uint8)) is None
    assert abs(fe.guess_focal(1200, 900, None) - 1500 / np.pi) < 1e-9
    equidistant = fe.start_params(1200, 900, 430 / np.radians(95), circle)
    assert abs(math.degrees(fe.theta_max(equidistant, 1200, 900, circle)) - 95) < 0.5
    assert abs(math.degrees(fe.theta_max(np.array([500.0, 500, 600, 450, 0, 0, 0, 0]), 1200, 900))
               - math.degrees(750 / 500)) < 1e-6


def test_keypoints_of_the_faces_go_back_to_where_the_lens_shows_them():
    lens = synth.LENSES["kb150"]
    params = np.asarray(lens.params)
    cuts = fe.face_cuts(params, lens.width, lens.height)
    assert {c.face for c in cuts} == {0, 1, 3, 4, 5}
    rng = np.random.default_rng(8)
    for c in cuts:
        rows, cols = np.nonzero(c.seen)
        pick = rng.choice(len(rows), 300)
        local = np.column_stack([cols[pick], rows[pick]]) + rng.uniform(0, 1, (300, 2))
        keypoints = np.column_stack([local, np.tile([2.0, 0.5, -0.3, 1.5], (300, 1))])
        back, keep = fe.to_fisheye(keypoints, params, c)
        # Where the cut took the face's pixel from (its tables, interpolated).
        at = [np.ascontiguousarray(v.reshape(-1, 1), np.float32) for v in (local - 0.5).T]
        taken = np.column_stack([cv2.remap(m, *at, cv2.INTER_LINEAR).ravel() for m in (c.map_x, c.map_y)])
        assert np.median(np.abs(back[:, :2] - (taken + 0.5))) < 0.01
        assert np.abs(back[:, :2] - (taken + 0.5)).max() < 0.1
        ways = ref.fisheye_rays(np.repeat(params[None], 300, 0), back[:, :2].astype(np.float64))[0]
        direct = cube.rays(local + c.box[:2], np.full(300, c.face), c.tile, c.focal)
        assert np.abs(ways - direct).max() < 1e-5
        assert np.array_equal(keep, cube.face_of(direct) == c.face)  # Each kept on the face it falls on.


def test_the_lens_record_beside_a_model(tmp_path):
    from engine.survey.aligner import LENSES_FILE, OPENCV_FISHEYE, write_lenses
    cams = [(1, OPENCV_FISHEYE, 1200, 1200, tuple(LENS)), (2, 4, 800, 600, (500.0, 500, 400, 300, 0, 0, 0, 0))]
    write_lenses(tmp_path, cams, np.array([1.6, np.nan]))
    record = json.loads((tmp_path / LENSES_FILE).read_text(encoding="utf-8"))
    assert record == {"cameras": {"1": {"theta_max": 1.6, "degrees": 91.67}}}


# --- end to end ------------------------------------------------------------------------------------


def similarity_errors(truth: dict, model) -> tuple[float, float, float]:
    """Median rotation error (degrees) and position error (in the scene's units and as a share of its
    size) of an aligned model against the truth. The world's turn is fitted to the orientations (the
    centres of a trajectory leave its roll about the path loose), then scale and shift to the centres."""
    by_name = {p["name"]: p for p in truth["photos"]}
    names = [n for n in model.names if n in by_name]
    found = np.array([model.centre(n) for n in names])
    real = np.array([by_name[n]["centre"] for n in names])
    rotations = np.array([model.rotations[model.names.index(n)] for n in names])
    real_rotations = np.array([by_name[n]["rotation"] for n in names])
    u, _, vt = np.linalg.svd(np.einsum("nji,njk->ik", real_rotations, rotations))
    turn = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt  # found world -> real world
    a, b = found @ turn.T, real
    a0, b0 = a - a.mean(0), b - b.mean(0)
    scale = float((a0 * b0).sum() / (a0 * a0).sum())
    placed = scale * a0 + b.mean(0)
    off = np.einsum("nij,kj,nlk->nil", rotations, turn, real_rotations)
    angle = np.degrees(np.arccos(np.clip((np.trace(off, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    error = np.linalg.norm(placed - real, axis=1)
    size = np.linalg.norm(real - real.mean(0), axis=1).max()
    return float(np.median(angle)), float(np.median(error)), float(np.median(error) / size)


class Aligned(Exception):
    """Raised where the survey would undistort: the training's half of fisheye support is apart."""


def align_set(images: Path, out: Path, monkeypatch) -> tuple[list[str], Path]:
    from engine.survey.engine import SurveyEngine, SurveyOptions

    def stop(*_args):
        raise Aligned
    monkeypatch.setattr(SurveyEngine, "_undistort", stop)
    lines: list[str] = []
    engine = SurveyEngine([images], out, SurveyOptions(aligner="global", lens="fisheye", sky="",
                                                       backend=os.environ.get("AERTAK_TEST_BACKEND", "vulkan")),
                          lambda line: lines.append(str(line)))
    engine.run()
    assert isinstance(engine.error, Aligned), "\n".join(lines[-40:])
    return lines, out / "_survey" / "sparse" / "0"


@pytest.mark.skipif(not synth.TARTANAIR.exists(), reason="the TartanAir panoramas are not on this computer")
@pytest.mark.parametrize("lens", ["fisheye190", "kb150"])
def test_fisheye_photos_rendered_from_panoramas_align(gpu_device, tmp_path, monkeypatch, lens):
    """Fisheye photos of a TartanAir trajectory (exact poses) align with the fisheye lens: nearly every
    photo placed, near its true pose, and the lens found."""
    from engine.survey import colmap_io as io
    truth = synth.render_set(tmp_path / "set", "tartanair", lens, every=2, count=24,
                             scene="infrastructure/Sewerage-easy-P008", looks=("front",))
    lines, sparse = align_set(tmp_path / "set" / "images", tmp_path / "out", monkeypatch)
    model = io.read_model(sparse)
    assert len(model.names) == len(truth["photos"]), "\n".join(lines[-40:])
    cameras = io.read_cameras(model.cameras_bin)
    assert all(c[1] == ref.MODELS[NAME].id for c in cameras)
    rotation, position, share = similarity_errors(truth, model)
    focal = cameras[0][4][0] / truth["params"][0] - 1
    # 50 photos of each lens (scratch runs): 0.10 degrees, 0.3 % of the scene and 1 to 2 % of the focal length.
    assert rotation < 0.3 and share < 0.01 and abs(focal) < 0.04, (rotation, position, share, focal, lines[-40:])
    record = json.loads((sparse / "fisheye.json").read_text(encoding="utf-8"))
    assert abs(record["cameras"]["1"]["theta_max"] - truth["theta_max"]) < math.radians(2)


def test_the_lens_hint_reads_a_png_without_decoding_it(tmp_path, monkeypatch) -> None:
    """The hint reads the EXIF that comes before a PNG's pixels and never decodes the picture: on 4K video
    frames that cost 2.6 s of every alignment. A PNG whose EXIF names a fisheye still says so."""
    from PIL import Image, ImageFile
    plain, named = tmp_path / "plain.png", tmp_path / "named.png"
    Image.new("RGB", (64, 48)).save(plain)
    exif = Image.Exif()
    exif[0x010F] = "Maker"
    exif.get_ifd(0x8769)[0xA434] = "Fisheye 8mm"
    Image.new("RGB", (64, 48)).save(named, exif=exif.tobytes())   # Pillow writes it after the pixels

    def decoded(self):
        raise AssertionError("the picture was decoded")
    monkeypatch.setattr(ImageFile.ImageFile, "load", decoded)
    assert not fe.says_fisheye(plain)
    assert fe.says_fisheye(named)
