"""The mesh yardstick of #65: distances to triangles, and a reference in another frame and scale."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from _mesh_testkit import grid
from engine.mesh.files import write_ply
from engine.sfm.reference import so3_exp
from engine.survey import colmap_io as io

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mesh_accuracy  # noqa: E402


def test_triangle_distance_matches_a_dense_sampling() -> None:
    rng = np.random.default_rng(1)
    a, b, c = (rng.normal(size=(200, 3)) for _ in range(3))
    p = rng.normal(size=(200, 3)) * 2
    got = mesh_accuracy.triangle_distance(p, a, b, c)
    r1, r2 = np.sqrt(rng.random(20000)), rng.random(20000)
    for i in range(0, 200, 23):
        q = a[i] * (1 - r1)[:, None] + b[i] * (r1 * (1 - r2))[:, None] + c[i] * (r1 * r2)[:, None]
        sampled = np.linalg.norm(q - p[i], axis=1).min()
        assert got[i] <= sampled + 1e-9 and got[i] == pytest.approx(sampled, abs=0.02)


def _model(path: Path, rotations, centres, points) -> Path:
    n = len(centres)
    io.write_model(io.Model(names=[f"photo_{i}.JPG" for i in range(n)], image_ids=list(range(1, n + 1)),
                            camera_ids=[1] * n, rotations=rotations, centres=centres, points=points,
                            colours=np.zeros((len(points), 3), np.uint8),
                            cameras_bin=io.write_cameras([(1, 1, 100, 100, (90.0, 90.0, 50.0, 50.0))])), path)
    return path


def test_points_in_another_frame_are_measured_in_the_meshs(tmp_path) -> None:
    folder = tmp_path / "mesh"
    folder.mkdir()
    write_ply(folder / "mesh.ply", grid(10, size=10.0))               # the ground, z = 0, metres
    (folder / "mesh.json").write_text(json.dumps({"coordinates": "relative", "files": ["mesh.ply"]}))
    rng = np.random.default_rng(2)
    rotations, centres = so3_exp(rng.normal(size=(8, 3))), rng.uniform(0.0, 10.0, (8, 3)) + [0, 0, 20.0]
    above = np.r_[np.zeros(60), np.full(30, 0.08), np.full(10, 2.0)]   # 60 on it, 30 at 8 cm, 10 at 2 m
    points = np.c_[rng.uniform(1.0, 9.0, (100, 2)), above]
    turn = so3_exp(np.array([[0.4, 0.2, -0.9]]))[0]
    their = lambda x: 3.0 * x @ turn.T + [100.0, -5.0, 7.0]           # noqa: E731
    _model(tmp_path / "ours", rotations, centres, np.zeros((1, 3)))
    _model(tmp_path / "theirs", rotations @ turn.T, their(centres), their(points))
    result = mesh_accuracy.measure(folder, tmp_path / "ours", tmp_path / "theirs")
    assert result["fit"]["camera_max"] < 1e-6 and result["accuracy"]["points"] == 100
    assert result["accuracy"]["within_5cm"] == pytest.approx(0.6)
    assert result["accuracy"]["within_10cm"] == pytest.approx(0.9)
    assert result["accuracy"]["median"] < 1e-6
