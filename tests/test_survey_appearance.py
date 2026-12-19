# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The survey-wide appearance prior (#78): the solve on known gains, its gauge, the file, and the EXIF
exposure start (#75)."""
from __future__ import annotations

import json
import math
import struct

import cv2
import numpy as np
import pytest

from engine.common.color import srgb_to_linear
from engine.survey import appearance as A
from engine.survey import colmap_io as io


def _gauged(gains: np.ndarray) -> np.ndarray:
    return gains - np.log2(np.mean(np.exp2(gains), axis=0))


def _survey(nx=20, ny=15, noise=0.03, outliers=0.2, seed=0, lens=None):
    """Photos on a grid over a field of points, each seeing the points within 2 photo spacings (at most
    300, the same ones wherever they overlap); log2 values with known gains and reflectances, noise and
    outliers of 0.5 to 3 stops."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    photos = nx * ny
    gains = rng.normal(0.0, 0.4, (photos, 3))
    points = rng.uniform([-2, -2], [nx + 2, ny + 2], (int(60 * (nx + 4) * (ny + 4)), 2))
    reflectance = rng.normal(-2.5, 1.0, (len(points), 3))
    at = np.stack(np.meshgrid(np.arange(nx), np.arange(ny)), -1).reshape(-1, 2)
    tree = cKDTree(points)
    photo, point = [], []
    for k, c in enumerate(at):
        seen = np.sort(tree.query_ball_point(c, 2.0))[:A.MOST_POINTS]
        photo.append(np.full(len(seen), k))
        point.append(seen)
    photo, point = np.concatenate(photo), np.concatenate(point)
    x = -2.0 * np.log2(1.0 + rng.uniform(0.0, 0.5, len(photo)))
    values = gains[photo] + reflectance[point] + (lens or 0.0) * x[:, None] + rng.normal(0.0, noise, (len(photo), 3))
    bad = rng.random(len(photo)) < outliers
    values[bad] += rng.uniform(0.5, 3.0, (bad.sum(), 1)) * rng.choice([-1.0, 1.0], (bad.sum(), 1))
    return photo, point, values, x, gains


def test_gains_are_found_to_two_hundredths_of_a_stop_with_a_fifth_outliers():
    photo, point, values, _, gains = _survey()
    found = A.fit(photo, point, values, len(gains))
    assert found.solved.all()
    assert np.abs(found.gains - _gauged(gains)).max() < 0.02
    assert found.residual < 0.05


def test_the_lens_strength_is_found_with_the_gains():
    photo, point, values, x, gains = _survey(lens=0.7)
    found = A.fit(photo, point, values, len(gains), x)
    assert found.strength == pytest.approx(0.7, abs=0.02)
    assert np.abs(found.gains - _gauged(gains)).max() < 0.02
    held = A.fit(photo, point, values, len(gains), x, strength=0.7)
    assert held.strength == 0.7
    assert np.abs(held.gains - _gauged(gains)).max() < 0.02


def test_the_mean_gain_is_one_in_every_channel():
    photo, point, values, _, gains = _survey(nx=8, ny=6, seed=3)
    found = A.fit(photo, point, values, len(gains))
    assert np.abs(np.mean(np.exp2(found.gains), axis=0) - 1.0).max() < 1e-6
    prior = A.prior_from([f"{k}.jpg" for k in range(len(gains))], found)
    assert np.abs(np.mean(np.exp2(prior.gains(list(prior.photos))), axis=0) - 1.0).max() < 1e-6


def test_photos_with_too_few_samples_are_flagged_and_neutral():
    photo, point, values, _, gains = _survey(nx=8, ny=6, seed=4)
    few = np.flatnonzero(photo == 5)[A.LEAST_SAMPLES - 10:]  # Photo 5 keeps 40 samples.
    keep = np.ones(len(photo), bool)
    keep[few] = False
    found = A.fit(photo[keep], point[keep], values[keep], len(gains) + 1)  # And one photo without any.
    assert not found.solved[5] and not found.solved[-1]
    assert found.solved.sum() == len(gains) - 1
    assert (found.gains[5] == 0).all() and (found.gains[-1] == 0).all()
    assert found.samples[5] == A.LEAST_SAMPLES - 10 and found.samples[-1] == 0
    names = [f"{k}.jpg" for k in range(len(gains) + 1)]
    prior = A.prior_from(names, found)
    assert prior.photos["5.jpg"].flagged and prior.photos["5.jpg"].source == "neutral"
    assert prior.photos["5.jpg"].gain_stops == (0.0, 0.0, 0.0)
    assert prior.flagged == 2
    assert np.abs(np.mean(np.exp2(prior.gains(names)), axis=0) - 1.0).max() < 1e-6
    rest = np.array([k for k in range(len(gains)) if k != 5])
    truth = _gauged(gains[rest])
    assert np.abs(prior.gains([names[k] for k in rest]) - truth).max() < 0.03


def test_photos_the_tracks_miss_start_from_their_exif_exposure():
    photo, point, values, _, gains = _survey(nx=8, ny=6, seed=5)
    names = [f"{k}.jpg" for k in range(len(gains) + 3)]
    found = A.fit(photo, point, values, len(names))
    # The camera's own exposure, as the photos' mean gain plus a constant of the camera.
    exif = {name: float(np.mean(gains[k])) + 7.0 for k, name in enumerate(names[:len(gains)])}
    exif[names[-3]] = float(np.mean(gains[0])) + 7.0 + 0.3
    exif[names[-2]] = float(np.mean(gains[0])) + 7.0 + 9.0  # Far off: clamped to 2 stops around the median.
    prior = A.prior_from(names, found, exif)
    assert [prior.photos[n].source for n in names[-3:]] == ["exif", "exif", "neutral"]
    reference = prior.photos[names[0]].exposure
    assert prior.photos[names[-3]].exposure - reference == pytest.approx(0.3, abs=0.02)
    assert prior.photos[names[-3]].white_balance == pytest.approx((0.0, 0.0), abs=1e-9)
    median = np.median([prior.photos[n].exposure for n in names[:-1]])
    assert prior.photos[names[-2]].exposure == pytest.approx(median + A.EXIF_REACH, abs=0.01)
    assert np.abs(np.mean(np.exp2(prior.gains(names)), axis=0) - 1.0).max() < 1e-6
    # Without any photo solved, EXIF alone, centred.
    none = A.fit(np.zeros(0), np.zeros(0), np.zeros((0, 3)), 2)
    alone = A.prior_from(["a", "b"], none, {"a": 1.0, "b": 2.0})
    assert alone.photos["b"].exposure - alone.photos["a"].exposure == pytest.approx(1.0)
    assert not alone.usable


def test_an_exif_exposure_is_scaled_by_the_photos_taken_nearest_in_time():
    # Two flights, the second in light 2 stops brighter: the same EXIF exposure records 2 stops more.
    solved = np.zeros(12, bool)
    solved[[0, 1, 2, 3, 6, 7, 8, 9]] = True
    exposure = np.where(np.arange(12) < 6, 0.0, 2.0) + np.linspace(-0.1, 0.1, 12)
    exif = np.full(12, 5.0)
    taken = [("a", float(k)) for k in range(6)] + [("b", float(k)) for k in range(6)]
    offsets = A.exif_offsets(exposure - exif, solved, taken)
    assert offsets[4] == pytest.approx(-5.0, abs=0.1) and offsets[10] == pytest.approx(-3.0, abs=0.1)
    assert A.exif_offsets(exposure - exif, solved, [None] * 12)[10] == pytest.approx(-4.0, abs=0.1)
    found = A.Fit(np.repeat(exposure[:, None], 3, axis=1) * solved[:, None], np.full(12, 100), solved, 0.1, 0.0,
                  100)
    names = [f"{k}" for k in range(12)]
    prior = A.prior_from(names, found, dict(zip(names, exif)), dict(zip(names, taken)))
    assert prior.photos["10"].exposure - prior.photos["9"].exposure == pytest.approx(0.0, abs=0.1)
    assert prior.photos["4"].exposure - prior.photos["3"].exposure == pytest.approx(0.0, abs=0.1)


def test_large_residuals_make_the_prior_unusable():
    photo, point, values, _, gains = _survey(nx=8, ny=6, noise=0.6, seed=6)
    found = A.fit(photo, point, values, len(gains))
    assert found.residual > A.GOOD_RESIDUAL
    assert not A.prior_from([f"{k}" for k in range(len(gains))], found).usable
    photo, point, values, _, gains = _survey(nx=8, ny=6, seed=6)
    assert A.prior_from([f"{k}" for k in range(len(gains))], A.fit(photo, point, values, len(gains))).usable


def test_the_prior_file_reads_back(tmp_path):
    prior = A.Prior({"a.jpg": A.PhotoPrior((0.1, -0.2, 0.4), 120, "tracks"),
                     "b.jpg": A.PhotoPrior((0.0, 0.0, 0.0), 12, "neutral")},
                    residual_stops=0.07, usable=True, lens_strength=0.5, points=900)
    path = tmp_path / A.PRIOR_FILE
    prior.write(path)
    back = A.read(path)
    assert back == prior
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["version"] == A.VERSION and saved["units"] == "stops"
    assert saved["photos"]["a.jpg"]["exposure"] == pytest.approx(0.1)
    assert saved["photos"]["a.jpg"]["white_balance"] == pytest.approx([0.0, 0.3])
    assert A.read(tmp_path / "none.json") is None
    (tmp_path / "later.json").write_text(json.dumps({**saved, "version": A.VERSION + 1}))
    assert A.read(tmp_path / "later.json") is None
    (tmp_path / "broken.json").write_text("{")
    assert A.read(tmp_path / "broken.json") is None
    unsolved = A.Prior({}, math.nan, False)
    unsolved.write(path)
    assert math.isnan(A.read(path).residual_stops)


def test_a_tile_keeps_the_mean_gain_of_its_photos():
    prior = A.Prior({"a": A.PhotoPrior((1.0, 0.0, -1.0)), "b": A.PhotoPrior((-1.0, 0.0, 1.0))})
    assert A.anchor_for_tile(prior, ["a", "b"]) == pytest.approx(np.log2([1.25, 1.0, 1.25]))
    assert A.anchor_for_tile(prior, ["a", "unknown"]) == pytest.approx(np.log2([1.5, 1.0, 0.75]))
    assert A.anchor_for_tile(prior, []) == pytest.approx(np.zeros(3))
    assert A.anchor_for_tile(None, ["a"]) == pytest.approx(np.zeros(3))


def test_exif_exposure(tmp_path):
    from PIL import Image
    from PIL.TiffImagePlugin import IFDRational

    from engine.survey.photos import read_photo
    path = tmp_path / "photo.jpg"
    exif = Image.Exif()
    sub = exif.get_ifd(0x8769)
    sub[0x829A], sub[0x829D], sub[0x8827] = IFDRational(1, 500), IFDRational(28, 10), 400
    Image.new("RGB", (64, 48), (120, 120, 120)).save(path, exif=exif)
    expected = math.log2((1 / 500) * 400 / 2.8 ** 2)
    assert A.exif_exposure(path) == pytest.approx(expected)
    assert read_photo(path, need_gps=False).exposure == pytest.approx(expected)
    bare = tmp_path / "bare.jpg"
    Image.new("RGB", (64, 48)).save(bare)
    assert A.exif_exposure(bare) is None
    assert read_photo(bare, need_gps=False).exposure is None
    sub[0x829D] = IFDRational(0, 1)  # An f-number of 0: not a number to use.
    Image.new("RGB", (64, 48)).save(path, exif=exif)
    assert A.exif_exposure(path) is None
    assert A.exif_exposure(tmp_path / "missing.jpg") is None


# A small scene: photos straight down over a flat, smoothly coloured ground, rendered with known gains and a
# known lens falloff.
SIZE, FOCAL, HEIGHT = (320, 240), 280.0, 30.0
DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])


def _albedo(x, y):
    return np.stack([0.08 + 0.35 * (1 + np.sin(x / 7 + c) * np.cos(y / 9 - c)) / 2 for c in (0.0, 1.0, 2.0)], -1)


def _render(centre, gain, strength):
    w, h = SIZE
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    rx, ry = (u - w / 2) / FOCAL, (v - h / 2) / FOCAL
    ground_x, ground_y = centre[0] + rx * centre[2], centre[1] - ry * centre[2]
    linear = _albedo(ground_x, ground_y) * np.exp2(gain) * (1 + rx * rx + ry * ry)[..., None] ** (-2 * strength)
    encoded = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * np.power(linear, 1 / 2.4) - 0.055)
    return np.clip(np.round(encoded * 255), 0, 255).astype(np.uint8)


def _images_with_tracks(names, cameras, rotations, centres, points) -> bytes:
    """images.bin with every point that projects into a picture as an observation."""
    out = [struct.pack("<Q", len(names))]
    w, h = SIZE
    for k, (name, rot, c) in enumerate(zip(names, rotations, centres)):
        cam = (points - c) @ rot.T
        u, v = FOCAL * cam[:, 0] / cam[:, 2] + w / 2, FOCAL * cam[:, 1] / cam[:, 2] + h / 2
        seen = np.flatnonzero((cam[:, 2] > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h))
        q = io._rotmat_to_quat(rot)
        out.append(struct.pack("<i4d3di", k + 1, *q, *(-rot @ c), cameras[k]) + name.encode() + b"\x00"
                   + struct.pack("<Q", len(seen)))
        out.append(b"".join(struct.pack("<ddq", u[s], v[s], s + 1) for s in seen))
    return b"".join(out)


@pytest.mark.parametrize("tracks", [False, True])
def test_the_solve_finds_the_gains_rendered_into_a_scene(tmp_path, tracks):
    rng = np.random.default_rng(78)
    grid = np.stack(np.meshgrid(np.arange(4) * 8.0, np.arange(4) * 8.0), -1).reshape(-1, 2)
    centres = np.column_stack([grid, np.full(len(grid), HEIGHT)])
    centres = np.vstack([centres, [500.0, 500.0, HEIGHT]])  # A photo of ground without points: flagged.
    names = [f"photo_{k:02}.png" for k in range(len(centres))]
    gains = rng.normal(0.0, 0.3, (len(centres), 3))
    strength = 0.5
    gx, gy = np.meshgrid(np.arange(-20.0, 45.0), np.arange(-20.0, 45.0))
    points = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    scene = tmp_path / "scene"
    (scene / "images").mkdir(parents=True)
    for name, c, g in zip(names, centres, gains):
        cv2.imwrite(str(scene / "images" / name), _render(c, g, strength)[:, :, ::-1])
    rotations = np.repeat(DOWN[None], len(centres), axis=0)
    model = io.Model(names, list(range(1, len(names) + 1)), [1] * len(names), rotations, centres, points,
                     np.zeros((len(points), 3), np.uint8),
                     struct.pack("<QiiQQ4d", 1, 1, 1, *SIZE, FOCAL, FOCAL, SIZE[0] / 2, SIZE[1] / 2))
    io.write_model(model, scene / "sparse" / "0")
    if tracks:
        (scene / "sparse" / "0" / "images.bin").write_bytes(
            _images_with_tracks(names, [1] * len(names), rotations, centres, points))
    exif = {name: float(np.mean(g)) for name, g in zip(names, gains)}
    prior = A.solve(scene, exif, workers=2)
    assert prior.photos[names[-1]].source == "exif"
    solved = [n for n in names[:-1]]
    assert all(prior.photos[n].source == "tracks" and prior.photos[n].samples >= A.LEAST_SAMPLES for n in solved)
    assert prior.usable and prior.residual_stops < 0.05
    assert prior.lens_strength == pytest.approx(strength, abs=0.1)
    # The photo from its EXIF exposure has the survey's mean white balance: equal gains in the gauge.
    shift = np.log2(np.mean(np.exp2(gains[:-1]), axis=0))
    seen = gains - shift
    seen[-1] = np.mean(gains[-1]) - np.mean(shift)
    truth = _gauged(seen)
    assert np.abs(prior.gains(names) - truth).max() < 0.03
    assert np.abs(np.mean(np.exp2(prior.gains(names)), axis=0) - 1.0).max() < 1e-6
    # With the lens strength given.
    held = A.solve(scene, exif, strength=strength, workers=2)
    assert held.lens_strength == strength
    assert np.abs(held.gains(names) - truth).max() < 0.03


def test_points_hidden_under_a_roof_are_not_sampled():
    gx, gy = np.meshgrid(np.arange(-15.0, 15.01, 0.5), np.arange(-15.0, 15.01, 0.5))
    ground = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    rx, ry = np.meshgrid(np.arange(-3.0, 3.01, 0.25), np.arange(-3.0, 3.01, 0.25))
    roof = np.column_stack([rx.ravel(), ry.ravel(), np.full(rx.size, 10.0)])
    points = np.vstack([ground, roof])
    sight = A._Sight(points)
    camera = (1, 1, *SIZE, (FOCAL, FOCAL, SIZE[0] / 2, SIZE[1] / 2))
    index, u, v = sight(DOWN, np.array([0.0, 0.0, HEIGHT]), camera)
    shown = np.zeros(len(points), bool)
    shown[index] = True
    under = (np.abs(ground[:, :2]) < 4.0).all(axis=1)  # The roof hides up to 4.5 m around the middle.
    assert shown[len(ground):].all()
    assert not shown[:len(ground)][under].any()
    beside = (np.abs(ground[:, :2]) > 6.0).any(axis=1) & (np.abs(ground[:, 0]) < 16) & (np.abs(ground[:, 1]) < 12)
    assert shown[:len(ground)][beside].all()
    project = FOCAL * points[index, :2] * [1, -1] / (HEIGHT - points[index, 2:3]) + np.array(SIZE) / 2
    assert np.column_stack([u, v]) == pytest.approx(project)


def test_tiles_and_their_parts_carry_the_survey_prior(tmp_path):
    from engine.survey import tiles as T
    reach = 100.0
    x, y = np.meshgrid(np.linspace(-80, 80, 14), np.linspace(-80, 80, 14))
    centres = np.stack([x.ravel(), y.ravel(), np.full(x.size, 20.0)], 1)
    gx, gy = np.meshgrid(np.linspace(-reach, reach, 120), np.linspace(-reach, reach, 120))
    points = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], 1)
    n = len(centres)
    model = io.Model([f"{i:04}.jpg" for i in range(n)], list(range(1, n + 1)), [1] * n,
                     np.repeat(DOWN[None], n, axis=0), centres, points, np.zeros((len(points), 3), np.uint8),
                     struct.pack("<QiiQQ4d", 1, 1, 1, 800, 600, 700.0, 700.0, 400.0, 300.0))
    scene = tmp_path / "scene"
    io.write_model(model, scene / "sparse" / "0")
    (scene / "images").mkdir()
    prior = A.Prior({name: A.PhotoPrior((0.1, 0.0, -0.1)) for name in model.names}, 0.05, True)
    prior.write(scene / A.PRIOR_FILE)
    tiles, _ = T.plan(scene, tmp_path / "tiles", 60)
    assert len(tiles) > 1
    for tile in tiles:
        assert A.read(T.Path(tile.scene) / A.PRIOR_FILE) == prior
    (scene / A.PRIOR_FILE).unlink()
    A.share(scene, [tiles[0].scene])  # A scene without one leaves none behind.
    assert not (T.Path(tiles[0].scene) / A.PRIOR_FILE).exists()


def test_the_alignment_writes_the_prior_and_goes_on_without_it(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from engine.survey.engine import SurveyEngine
    said = []
    photo = SimpleNamespace(exposure=3.0, stream=".", order=1.0)
    engine = SimpleNamespace(scene=tmp_path, photos=SimpleNamespace(photos={"a.jpg": photo}), appearance={},
                             _log=said.append)
    got = {}

    def solve(scene, exif, taken=None):
        got.update(exif=exif, taken=taken)
        return A.Prior({"a.jpg": A.PhotoPrior((0.0, 0.0, 0.0))}, 0.1, True)
    monkeypatch.setattr(A, "solve", solve)
    SurveyEngine._appearance(engine)
    assert A.read(tmp_path / A.PRIOR_FILE) is not None
    assert got == {"exif": {"a.jpg": 3.0}, "taken": {"a.jpg": (".", 1.0)}}
    assert engine.appearance["residual_stops"] == 0.1 and engine.appearance["flagged"] == 0
    assert len(said) == 1 and said[0].startswith("[appearance] 1 of 1 photos")

    def fails(*_, **__):
        raise ValueError("no points")
    monkeypatch.setattr(A, "solve", fails)
    engine.appearance = {}
    SurveyEngine._appearance(engine)
    assert not (tmp_path / A.PRIOR_FILE).exists() and engine.appearance == {}
    assert said[-1] == "[appearance] not solved: no points"


def test_srgb_decoding_matches_the_renderer():
    # The solve decodes with the trainer's sRGB curve: the scene test above renders with its inverse.
    values = np.linspace(0.0, 1.0, 11)
    encoded = np.where(values <= 0.0031308, 12.92 * values, 1.055 * np.power(values, 1 / 2.4) - 0.055)
    assert srgb_to_linear(encoded) == pytest.approx(values, abs=1e-6)


def test_a_survey_in_one_piece_is_not_solved(tmp_path, monkeypatch):
    """One tile has no colours to share: the alignment does not wait for the solve (0.5 to 0.9 s on Papi and
    Paestum), and the training starts neutral."""
    from types import SimpleNamespace

    from engine.survey import tiles as T
    from engine.survey.engine import SurveyEngine, io
    monkeypatch.setattr(io, "read_model", lambda path: SimpleNamespace(names=[f"{k}.jpg" for k in range(10)]))
    solved = []
    engine = SimpleNamespace(scene=tmp_path, work=tmp_path, _appearance=lambda: solved.append(True))
    assert SurveyEngine._tile(engine) == ([], {})
    assert not solved

    monkeypatch.setattr(T, "TILE_PHOTOS", 4)
    monkeypatch.setattr(T, "plan", lambda scene, work: ([], {"margin": 0.0}))
    monkeypatch.setattr(A, "share", lambda scene, tiles: None)
    engine.log = lambda text: None
    SurveyEngine._tile(engine)
    assert solved == [True]
