# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Photos that give no features, in a set without GPS (#111): a video's dark or blurred frames.
They are left out, and the matches a version before the fix stored with them are not read."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from engine.sfm import survey as S
from engine.sfm.database import Database
from engine.survey import engine as E
from engine.survey.engine import SurveyEngine, SurveyOptions
from engine.survey.photos import Photo

W, H = 640, 480


def _database(tmp_path: Path, names: list[str], empty: set[str], points: int = 200) -> tuple[Path, dict[str, int]]:
    """Photos without GPS, each showing the same ``points`` keypoints (the others, none), and every pair
    matched; a pair with a photo without features as the matcher stored it before #111: its matches
    point at keypoints that photo does not have."""
    rng = np.random.default_rng(0)
    path = tmp_path / "database.db"
    with Database(path) as db:
        camera = db.add_camera(W, H, np.array([500.0, 500.0, W / 2, H / 2, 0, 0, 0, 0]), True)
        ids = {n: db.add_image(n, camera) for n in names}
        for n in names:
            kp = np.zeros((0 if n in empty else points, 6), np.float32)
            kp[:, :2] = rng.uniform([0, 0], [W, H], (len(kp), 2))
            kp[:, 2] = kp[:, 5] = 2.0
            db.write_features(ids[n], kp, np.zeros((len(kp), 128), np.uint8))
        for k, a in enumerate(names):
            for b in names[k + 1:]:
                matches = np.stack([np.arange(points), (np.arange(points) + 525) % 900], 1) \
                    if {a, b} & empty else np.stack([np.arange(points)] * 2, 1)
                db.write_pair(ids[a], ids[b], matches, np.arange(points), 2, np.eye(3), np.eye(3))
        db.commit()
    return path, ids


def _start(tmp_path: Path, names: list[str]) -> Path:
    n = len(names)
    path = tmp_path / "start.npz"
    np.savez(path, names=np.array(names), rotations=np.tile(np.eye(3), (n, 1, 1)), centres=np.zeros((n, 3)),
             looks=np.zeros((n, 2)))
    return path


def test_stored_matches_past_a_photo_without_features_are_not_read(tmp_path):
    names = [f"frame_{k:06d}.jpg" for k in range(6)]
    empty = {names[2], names[5]}
    database, _ = _database(tmp_path, names, empty)
    sv = S.Survey({"start": str(_start(tmp_path, names)), "database": str(database)})
    left = {names.index(n) for n in empty}
    assert sv.pairs and all(i not in left and j not in left for i, j, _ in sv.pairs)
    assert len(sv.pairs) == 6  # The four photos with features, every pair of them.
    assert all(len(sv.kp[k]) == 0 for k in left)


def _photo(name: str, order: float) -> Photo:
    return Photo(path=Path(name), name=name, lat=float("nan"), lon=float("nan"), alt=float("nan"), width=W,
                 height=H, stream="", order=order, pitch=None, yaw=None, roll=None, xyz=None)


class _Found:
    """The features step's outcome without a graphics card: ``empty`` gave none."""

    def __init__(self, empty: set[str]) -> None:
        self.empty = empty
        self.matcher = type("Matcher", (), {"route": "cpu", "probe": None})()

    def extract(self, *_a) -> float:
        return 0.0

    def missing(self, names: list[str]) -> list[str]:
        return [n for n in names if n in self.empty]

    def close(self) -> None:
        pass


def test_photos_without_features_are_left_out_of_matching_and_mapping(tmp_path, monkeypatch):
    names = [f"frame_{k:06d}.jpg" for k in range(8)]
    empty = {names[1], names[6]}
    log: list[str] = []
    e = SurveyEngine([tmp_path], tmp_path / "out", SurveyOptions(sky=""), log.append)
    e.photos.photos = {n: _photo(n, k) for k, n in enumerate(names)}
    e.photos.kept = list(names)
    seen: dict[str, list[str]] = {}

    class Stop(Exception):
        pass

    def models(these):
        seen["mapped"] = list(these)
        raise Stop

    monkeypatch.setattr(E, "Correspondences", lambda *_a, **_k: _Found(empty))
    monkeypatch.setattr(e, "_read", lambda: None)
    monkeypatch.setattr(e, "_shrink", lambda *_a: None)
    monkeypatch.setattr(e, "_match_pairs", lambda _found, these: seen.setdefault("matched", list(these)))
    monkeypatch.setattr(e, "_models", models)
    with pytest.raises(Stop):
        e._align(gpu=None)
    wanted = [n for n in names if n not in empty]
    assert seen == {"matched": wanted, "mapped": wanted}
    assert any("2 of 8 photos gave no features" in line and "left out" in line for line in log)


def test_a_stopped_alignment_tells_where_in_the_run_log(tmp_path, monkeypatch):
    log: list[str] = []
    e = SurveyEngine([tmp_path], tmp_path / "out", SurveyOptions(), log.append)

    def deep_inside():
        return np.zeros(0)[725]

    monkeypatch.setattr(e, "_run", deep_inside)
    e.run()
    assert isinstance(e.error, IndexError) and "index 725 is out of bounds" in str(e.error)
    assert "deep_inside" in e.trace and "Traceback" in e.trace
    assert log[-2].endswith(f"stopped: {e.error}") and "deep_inside" in log[-1]


def test_the_sequence_pairs_of_photos_left_out_are_not_matched(tmp_path, monkeypatch):
    names = [f"frame_{k:06d}.jpg" for k in range(6)]
    with_features = [n for n in names if n != names[2]]
    e = SurveyEngine([tmp_path], tmp_path / "out", SurveyOptions(pairs_by="look-alike"), lambda _m: None)
    e.photos.photos = {n: _photo(n, k) for k, n in enumerate(names)}
    e.frame = type("Frame", (), {"local": True})()
    window = [(a, b) for k, a in enumerate(names) for b in names[k + 1:k + 3]]
    monkeypatch.setattr(e, "_look_alike_pairs", lambda *_a: window)
    asked: list[list[tuple[str, str]]] = []
    monkeypatch.setattr(e, "_match", lambda _found, _names, pairs: asked.append(list(pairs)))
    e._match_pairs(_Found({names[2]}), with_features)
    assert asked == [[p for p in window if names[2] not in p]]
