"""Tiles of a survey: photos go where they look, and small graphics cards get smaller tiles."""
from __future__ import annotations

import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from aertak.work import gaussians as G
from engine.survey import colmap_io as io
from engine.survey import tiles as T


def _model(centres, forwards, reach=100.0):
    """Photos 60 degrees wide over flat ground of 2 x ``reach`` a side."""
    centres, forwards = np.asarray(centres, float), np.asarray(forwards, float)
    turns = []
    for f in forwards:
        f = f / np.linalg.norm(f)
        right = np.cross(f, (0.0, 0.0, 1.0)) if abs(f[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
        right /= np.linalg.norm(right)
        turns.append([right, np.cross(f, right), f])
    x, y = np.meshgrid(np.linspace(-reach, reach, 120), np.linspace(-reach, reach, 120))
    points = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1)
    n = len(centres)
    return io.Model([f"{i:04}.jpg" for i in range(n)], list(range(1, n + 1)), [1] * n, np.array(turns), centres,
                    points, np.zeros((len(points), 3), np.uint8),
                    struct.pack("<QiiQQ4d", 1, 1, 1, 800, 600, 700.0, 700.0, 400.0, 300.0))


def _grid(side, height=20.0, reach=80.0):
    x, y = np.meshgrid(np.linspace(-reach, reach, side), np.linspace(-reach, reach, side))
    return np.stack([x.ravel(), y.ravel(), np.full(x.size, height)], 1)


def _plan(tmp_path, model, cap=250, area=None):
    io.write_model(model, tmp_path / "scene" / "sparse" / "0")
    (tmp_path / "scene" / "images").mkdir(exist_ok=True)
    return T.plan(tmp_path / "scene", tmp_path / "tiles", cap, area)


def _names(tile):
    return set(io.read_model(T.Path(tile.scene) / "sparse" / "0").names)


def test_a_photo_counts_where_it_looks_not_where_it_was_taken():
    down, slanted, level = (0, 0, -1), (1, 0, -0.5), (1, 0, 0.6)
    model = _model([(-50, 0, 20)] * 3, [down, slanted, level])
    looks = T.looks_of(model, T.seen_ground(model))
    np.testing.assert_allclose(looks[0], (-50, 0), atol=2)
    assert looks[1][0] > -25 and np.isfinite(looks[2]).all()  # The last one shows only sky.


def test_tiles_are_geometric_and_never_too_small(tmp_path):
    model = _model(_grid(20), [(0, 0, -1)] * 400)
    tiles, _ = _plan(tmp_path, model, 60)
    assert sum(t.core for t in tiles) == 400 and len(tiles) == 8
    assert all(50 <= t.core <= t.photos <= 2 * t.core for t in tiles)
    spots = np.random.default_rng(0).uniform(-500, 500, (200, 2))
    assert sum(T.inside(spots, t.lo, t.hi).astype(int) for t in tiles).tolist() == [1] * 200
    assert all(t.core >= T.LEAST_PHOTOS for t in _plan(tmp_path, model, 1)[0])


def test_a_photo_from_elsewhere_that_shows_a_tile_trains_it(tmp_path):
    grid = _grid(18)
    model = _model(np.vstack([grid, [(-78, 0, 25)]]), [(0, 0, -1)] * 324 + [(1, 0, -0.2)])
    tiles, _ = _plan(tmp_path, model, 200)
    looking = [t for t in tiles if "0324.jpg" in _names(t)]
    assert any(t.hi[0] > 60 for t in looking) or len(looking) == len(tiles)


def test_the_air_above_a_tile_counts_up_to_what_hides_it():
    model = _model([(-50, 0, 5), (-50, 0, 5)], [(1, 0, 0), (-1, 0, 0)])
    seen, box = np.full((2, T.CELLS[0] * T.CELLS[1], 2), np.nan), ((0, -40, 0), (40, 40, 30))
    through = T.share_through(model, T.rays(model), seen, *box)
    assert through[0] > T.AIR and through[1] == 0.0
    seen[:] = (-30.0, 0.0)  # A wall before the tile.
    assert T.share_through(model, T.rays(model), seen, *box)[0] < 0.05


def test_only_photos_that_show_the_region_are_divided(tmp_path):
    model = _model(_grid(20), [(0, 0, -1)] * 400)
    tiles, _ = _plan(tmp_path, model, 250, lambda xy: (np.abs(xy - 40) < 20).all(axis=1))
    assert len(tiles) == 1 and tiles[0].photos < 150


@pytest.mark.parametrize("gib, most", [(24, 250), (7.2, 200), (3, 100)])
def test_tiles_shrink_with_the_video_memory(tmp_path, monkeypatch, gib, most):
    model = _model(_grid(24), [(0, 0, -1)] * 576)
    io.write_model(model, tmp_path / "scene" / "sparse" / "0")
    (tmp_path / "scene" / "images").mkdir()
    result = {"scene": str(tmp_path / "scene"), "registered": 576, "points": 14400, "tiles": [], "height": 20.0}
    calls, room = [], int(gib * 1024**3)
    trainer = SimpleNamespace(memory=lambda: (room, int(0.9 * room)), needs=lambda photos, points: photos * 18_000_000)
    job = SimpleNamespace(temp=tmp_path, region=None, get=lambda key: None, log=calls.append, progress=lambda *a: None)
    tiles, info = G._tiles(job, result, trainer)
    cores = [t.core for t in tiles]
    assert gib > 8 or max(t.photos for t in tiles) * 18_000_000 <= 0.81 * room  # The photos added count too.
    assert 50 <= min(cores) and 0.5 * most <= max(cores) <= most and info["by"] == T.BY
    again, _ = G._tiles(job, result, trainer)  # After a restart: the same, so finished tiles still count.
    assert again == tiles and len(calls) == 1
    result |= {"tiles": [t.to_json() for t in tiles], "tiling": info}
    assert (G._tiles(job, result, trainer)[0] == tiles) and json.dumps(info)


@pytest.mark.parametrize("before, after", [(24, 7.2), (7.2, 24), (7.2, 3)])
def test_finished_tiles_count_when_the_free_memory_changed(tmp_path, before, after):
    """On a Mac the other programs change what a training can use, also between stopping and continuing."""
    model = _model(_grid(24), [(0, 0, -1)] * 576)
    io.write_model(model, tmp_path / "scene" / "sparse" / "0")
    (tmp_path / "scene" / "images").mkdir()
    tiles, info = T.plan(tmp_path / "scene", tmp_path / "aligned", T.TILE_PHOTOS, None, T.MOST_AROUND)
    result = {"scene": str(tmp_path / "scene"), "registered": 576, "points": 14400, "height": 20.0,
              "tiles": [t.to_json() for t in tiles], "tiling": info}
    job = SimpleNamespace(temp=tmp_path, region=None, get=lambda key: None, log=lambda _m: None, progress=lambda *a: None)

    def planned(gib):
        room = int(gib * 1024**3)
        return G._tiles(job, result, SimpleNamespace(
            memory=lambda: (room, int(0.9 * room)), needs=lambda photos, points: photos * 18_000_000))[0]
    first = planned(before)
    assert len(first) > 1
    (tmp_path / "tile_1.ply").touch()
    assert planned(after) == first
    (tmp_path / "tile_1.ply").unlink()
    assert planned(after) != first


def test_a_region_cuts_the_model_but_training_sees_everything(tmp_path, monkeypatch):
    """Keeping training to the region left what the photos show around it to splats inside it: floaters.
    Every photo trains on all it shows; only the finished model is cut to the region."""
    from aertak.region import Region
    (tmp_path / "alignment").mkdir()
    (tmp_path / "alignment" / "survey.json").write_text(json.dumps(
        {"scene": str(tmp_path / "scene"), "registered": 30, "points": 900, "height": 20.0,
         "frame": {"origin": [0.0, 0.0, 0.0]}}), encoding="utf-8")
    calls, saved = [], []

    class Trainer:
        def __init__(self, job):
            self.link, self.run_dir = SimpleNamespace(), None

        def train(self, *args, **kwargs):
            calls.append((args, kwargs))
            return {"means": np.array([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]], np.float32),
                    "opacities": np.ones(2, np.float32)}

    monkeypatch.setattr(G, "Trainer", Trainer)
    monkeypatch.setattr(G, "_appearance", lambda job, tiles: (None, {}, None))
    monkeypatch.setattr(G, "_save", lambda job, data, *a, **k: saved.append(data))
    job = SimpleNamespace(temp=tmp_path, settings={}, folder=lambda name: tmp_path / name,
                          region=Region(np.zeros(3), np.array([10.0, 10.0, 10.0])), get=lambda key: None,
                          log=lambda _m: None, progress=lambda *a: None, check=lambda: None)
    monkeypatch.setattr(G, "_tiles", lambda job, result, trainer: (G.tiles_of(result), {}))
    G.train(job)
    assert calls == [((str(tmp_path / "scene"), 30, 900), {})]
    assert saved[0]["means"].tolist() == [[0.0, 0.0, 0.0]]
