# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The mesh step (#59): a surface mesh of a model's surface model, textured, written with the index and, only with
GPS, a coordinate system."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aertak.work import mesh as M
from aertak.work.ortho import RENDER_SAMPLES
from engine.frontend.viewer import exports as X
from engine.mesh.check import check
from engine.mesh.files import read_glb, read_ply


class _Job:
    def __init__(self, folder: Path) -> None:
        self._folder, self.logs, self.results = folder, [], {}

    def folder(self, _key: str) -> Path:
        return self._folder

    def get(self, _key, default=None):
        return default

    def check(self) -> None:
        pass

    def log(self, message: str) -> None:
        self.logs.append(message)

    def progress(self, *_a, **_k) -> None:
        pass


class _Viewer:
    """Draws the model as a solid colour: red east of x = 5, blue west of it."""

    def render_image(self, cam, w, h, alpha=True):
        m = np.asarray(cam.view_matrix, np.float64)
        p = np.asarray(cam.proj_matrix, np.float64)
        eye = -m[:3, :3].T @ m[:3, 3]
        half = 1.0 / p[0, 0] * (eye[2] - 0.0)      # the half width seen at ground level
        x = eye[0] + (np.arange(w) + 0.5 - w / 2) / (w / 2) * half
        out = np.zeros((h, w, 4), np.float32)
        out[..., 3] = 1.0
        out[:, x > 5.0, 0] = 1.0
        out[:, x <= 5.0, 2] = 1.0
        return out


def _scene(local: bool) -> SimpleNamespace:
    from engine.survey.frame import SiteFrame
    rng = np.random.default_rng(1)
    xy = rng.uniform(0.0, 10.0, (40000, 2))
    z = 2.0 + 0.1 * xy[:, 0] + np.where(np.hypot(xy[:, 0] - 5, xy[:, 1] - 5) < 2, 3.0, 0.0)
    means = np.c_[xy, z]
    frame = SiteFrame.unplaced() if local else SiteFrame.around(45.0, 11.0, 100.0)
    return SimpleNamespace(
        result={"gsd": 0.05}, settings={"formats": "all"}, local=local, frame=frame, region=None,
        epsg=None if local else 32632, plan=X.PlanFrame.of((0.0, 0.0, 1.0), True), means=means,
        sites=[("orthophoto", (0.0, 10.0, 0.0, 10.0, 0.0, 8.0), np.ones(len(means), bool))],
        size=lambda length: f"{length:.3g}")


@pytest.mark.parametrize("local", [False, True])
def test_the_surface_mesh_is_clean_textured_and_placed(tmp_path, local) -> None:
    scene, job = _scene(local), _Job(tmp_path)
    parts = M._surface(job, scene, _Viewer(), tmp_path)
    assert len(parts) == 1 and parts[0]["name"] == "mesh"
    names = set(parts[0]["files"])
    assert {"mesh.glb", "mesh.obj", "mesh.mtl", "mesh.jpg", "mesh.ply"} <= names
    assert ("mesh.prj" in names) != local and (tmp_path / "mesh.prj").exists() != local
    ply = read_ply(tmp_path / "mesh.ply")
    report = check(ply)
    assert report.ok(), str(report)
    assert report.parts == 1 and report.boundary_loops == 1
    assert ply.face_count < 0.5 * 2 * (10.0 / parts[0]["cell"]) ** 2      # simplified, not one cell per vertex
    # The texture: east is red, west blue, where the uv put each vertex.
    from PIL import Image
    tex = np.asarray(Image.open(tmp_path / "mesh.jpg"))
    h, w = tex.shape[:2]
    u, v = ply.uv[:, 0], ply.uv[:, 1]
    col = tex[np.clip(((1.0 - v) * h).astype(int), 0, h - 1), np.clip((u * w).astype(int), 0, w - 1)]
    east, west = ply.vertices[:, 0] > 5.5, ply.vertices[:, 0] < 4.5
    assert (col[east, 0] > 200).all() and (col[west, 2] > 200).all()
    gltf, _ = read_glb(tmp_path / "mesh.glb")
    extras = gltf["asset"]["extras"]
    assert extras["epsg"] == (None if local else 32632)
    assert extras["units"] == ("model units" if local else "metres")
    if local:
        assert extras["note"] == M.LOCAL_NOTE


def test_the_index_lists_what_was_written(tmp_path, monkeypatch) -> None:
    scene = _scene(False)
    monkeypatch.setattr(M, "_Scene", lambda job: scene)
    monkeypatch.setattr(M, "_viewer", lambda data: (_Viewer(), None))
    scene.data = {}
    job = _Job(tmp_path)
    job.result = lambda **kw: job.results.update(kw)
    M.mesh(job)
    index = json.loads((tmp_path / "mesh" / "mesh.json").read_text())
    assert index["method"] == "surface" and index["epsg"] == 32632
    assert all((tmp_path / "mesh" / f).is_file() for f in index["files"])
    assert job.results["mesh"][-1] == "mesh.json"


def test_surface_tiles_are_files_that_share_their_borders(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(M, "SURFACE_LEVELS", 5)
    scene, job = _scene(False), _Job(tmp_path)
    parts = M._surface(job, scene, _Viewer(), tmp_path)
    tiles = parts[0]["tiles"]
    assert len(tiles) >= 4 and all(t["name"] == f"mesh_r{t['row']}_c{t['col']}" for t in tiles)
    meshes = {(t["row"], t["col"]): read_ply(tmp_path / f"{t['name']}.ply") for t in tiles}
    from engine.mesh.mesh import Edges
    for (r, c), m in meshes.items():
        right = meshes.get((r, c + 1))
        if right is None:
            continue
        # The vertices on the shared side are the same points in both files.
        edge_x = m.vertices[:, 0].max()
        a = m.vertices[np.isclose(m.vertices[:, 0], edge_x)]
        b = right.vertices[np.isclose(right.vertices[:, 0], edge_x)]
        assert len(a) >= 2
        np.testing.assert_array_equal(np.unique(a, axis=0), np.unique(b, axis=0))
        e = Edges(m.faces)
        assert e.count.max() <= 2
    assert sum(t["triangles"] for t in tiles) == parts[0]["triangles"]


def test_a_model_lists_its_mesh_files_from_the_index(tmp_path) -> None:
    from aertak.projects import Project
    project = Project(tmp_path / "project.json", {"id": "p", "name": "p", "chunks": [{"id": "c1"}]})
    item = {"id": "gs-1", "chunk": "c1", "steps": []}
    folder = project.item_folder("c1", "gs-1") / "mesh"
    folder.mkdir(parents=True)
    assert project.mesh_files(item) == []
    (folder / "mesh.glb").write_bytes(b"x")
    (folder / "mesh.json").write_text(json.dumps({"files": ["mesh.glb", "mesh.ply"]}))
    assert [p.name for p in project.mesh_files(item)] == ["mesh.glb"]      # only what is there
    item["steps"] = [{"step": "mesh", "state": "running"}]
    assert project.mesh_files(item) == []                                   # not while it is made


def test_the_model_origin_comes_from_its_sidecar(tmp_path) -> None:
    ply = tmp_path / "output.ply"
    assert M.model_origin(ply) == (0.0, 0.0, 0.0)
    (tmp_path / "output.origin.json").write_text(json.dumps({"origin": [1.5, -2.0, 3.0]}))
    assert M.model_origin(ply) == (1.5, -2.0, 3.0)


def test_holes_touching_at_a_corner_leave_no_bowtie(tmp_path) -> None:
    scene = _scene(False)
    x, y = scene.means[:, 0], scene.means[:, 1]
    holes = ((x > 1) & (x < 4) & (y > 1) & (y < 4)) | ((x > 4) & (x < 7) & (y > 4) & (y < 7))
    scene.means = scene.means[~holes]
    scene.sites = [("orthophoto", scene.sites[0][1], np.ones(len(scene.means), bool))]
    parts = M._surface(_Job(tmp_path), scene, _Viewer(), tmp_path)
    assert parts[0]["check"]["nonmanifold_vertices"] == 0
    report = check(read_ply(tmp_path / "mesh.ply"))
    assert report.ok(), str(report)


def test_heights_from_the_rendered_model_fall_back_to_centres_without_depth(tmp_path) -> None:
    scene, job = _scene(False), _Job(tmp_path)
    scene.settings["source"] = "rendered"
    parts = M._surface(job, scene, _Viewer(), tmp_path)        # this viewer renders no depth
    assert parts[0]["heights_from"] == "centres"
    assert any("splat centres instead" in line for line in job.logs)
    scene.settings["source"] = "centres"
    assert M._surface(job, scene, _Viewer(), tmp_path)[0]["heights_from"] == "centres"


def test_heights_from_the_rendered_model_when_it_renders_depth(tmp_path, monkeypatch) -> None:
    class Depth(_Viewer):
        def render_depth(self, cam, w, h, origin):
            return None

    asked = {}

    def flat(render, plan, extent, cell, keep=None, cancelled=None, **how):     # 3 m everywhere
        asked.update(how)
        x0, x1, y0, y1 = extent[:4]
        return np.full((int(np.ceil((y1 - y0) / cell)), int(np.ceil((x1 - x0) / cell))), 3.0, np.float32)
    monkeypatch.setattr(X, "render_surface", flat, raising=False)
    scene = _scene(False)
    scene.settings["source"] = "rendered"
    parts = M._surface(_Job(tmp_path), scene, Depth(), tmp_path)
    assert parts[0]["heights_from"] == "rendered"
    assert asked == {"samples": RENDER_SAMPLES, "top": 100.0}            # the heights the surface model shows
    assert np.allclose(read_ply(tmp_path / "mesh.ply").vertices[:, 2], 3.0)
    full = 2 * (np.ceil(10.0 / parts[0]["cell"]) - 1) ** 2
    assert parts[0]["triangles"] < 0.2 * full                       # flat: large triangles, small at the edge


def test_floaters_far_above_or_below_the_scene_make_no_spikes(tmp_path) -> None:
    scene, job = _scene(False), _Job(tmp_path)
    rng = np.random.default_rng(2)
    up = np.c_[rng.uniform(2.0, 3.0, (300, 2)), np.full(300, 50.0)]          # a floater near the cameras
    down = np.c_[rng.uniform(7.0, 8.0, (300, 2)), np.full(300, -40.0)]       # and one under the ground
    scene.means = np.r_[scene.means, up, down]
    scene.sites = [("orthophoto", scene.sites[0][1], np.ones(len(scene.means), bool))]
    M._surface(job, scene, _Viewer(), tmp_path)
    z = read_ply(tmp_path / "mesh.ply").vertices[:, 2]
    assert z.max() <= 8.0 + 2.0 and z.min() >= 0.0 - 2.0
    assert any("outside the scene" in line for line in job.logs)
