# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The volume mesh step end to end on the GPU (#60-#63), with a model that is an analytic coloured ball: fused,
finished, textured from its renders (or coloured per vertex), cut into tiles and written with its index."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aertak.work import mesh as M
from engine.backend.compute.gpu import GpuRuntime
from engine.data.dataset import build_view_matrix
from engine.mesh.check import check
from engine.mesh.files import read_glb, read_ply
from test_mesh_bake import _paint
from test_mesh_tsdf import _around


class _Job:
    def __init__(self, folder: Path) -> None:
        self._folder, self.logs, self.results = folder, [], {}
        (folder / "temp").mkdir()

    def __getitem__(self, key):
        return {"source": str(self._folder / "model.ply"), "temp": str(self._folder / "temp")}[key]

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

    def result(self, **kw) -> None:
        self.results.update(kw)


class _BallViewer:
    """A ball of radius 1 at the origin, painted by :func:`_paint`, rendered with its depth."""

    def __init__(self, device) -> None:
        self.runtime = GpuRuntime(device)

    def render_depth(self, cam, w, h, _origin):
        m = np.asarray(cam.view_matrix, np.float64)
        p = np.asarray(cam.proj_matrix, np.float64)
        fx, fy, cx, cy = p[0, 0] * w / 2, p[1, 1] * h / 2, (p[0, 2] + 1) * w / 2, (p[1, 2] + 1) * h / 2
        eye = -m[:3, :3].T @ m[:3, 3]
        px, py = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        d = np.stack([(px - cx) / fx, (py - cy) / fy, np.ones_like(px)], axis=-1) @ m[:3, :3]
        a, b, c = np.sum(d * d, axis=-1), 2.0 * d @ eye, eye @ eye - 1.0
        disc = b * b - 4 * a * c
        t = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0.0))) / (2 * a), np.nan)
        hit = eye + np.nan_to_num(t)[..., None] * d
        rgba = np.zeros((h, w, 4))
        rgba[..., :3] = _paint(hit.reshape(-1, 3)).reshape(h, w, 3) / 255.0
        rgba[..., 3] = np.isfinite(t)
        rgba[..., :3] *= rgba[..., 3:]
        return rgba, t, t


def _cams(longest: int):
    size = min(int(longest), 128)
    focal = size * 1.0
    out = []
    for k, eye in enumerate(_around(3.5, 8)):
        up = (0.0, 0.0, 1.0) if abs(eye[2]) < 3.0 else (0.0, 1.0, 0.0)
        view = build_view_matrix(eye, np.zeros(3), np.asarray(up)).astype(np.float64)
        out.append((f"c{k:02d}", view, focal, focal, size / 2, size / 2, size, size, size / 128.0))
    return out


def _scene(settings: dict) -> SimpleNamespace:
    from engine.survey.frame import SiteFrame
    return SimpleNamespace(
        result={"gsd": 3.5 / 128.0, "scene": "unused"}, settings=dict(settings), local=False,
        frame=SiteFrame.around(45.0, 11.0, 100.0), region=None, epsg=32632,
        sites=[("model", np.array([-1.3, 1.3, -1.3, 1.3, -1.3, 1.3]), None)], size=lambda length: f"{length:.3g}")


@pytest.mark.parametrize("colour", ["texture", "vertex"])
def test_a_coloured_ball_meshes_textured_or_coloured(gpu_device, tmp_path, monkeypatch, colour) -> None:
    monkeypatch.setattr(M, "_training_views", lambda _scene, longest, _origin=None: _cams(longest))
    monkeypatch.setattr(M, "DEPTH_PX", 128)
    scene, job = _scene({"colour": colour, "formats": "all", "detail": "standard"}), _Job(tmp_path)
    parts = M._volume(job, scene, _BallViewer(gpu_device), gpu_device, tmp_path)
    assert len(parts) == 1
    tiles = parts[0]["tiles"]
    for t in tiles:
        ply = read_ply(tmp_path / f"{t['name']}.ply")
        assert check(ply).ok()
        r = np.linalg.norm(ply.vertices, axis=1)
        assert np.abs(r - 1.0).max() < 0.1
        gltf, _ = read_glb(tmp_path / f"{t['name']}.glb")
        attributes = gltf["meshes"][0]["primitives"][0]["attributes"]
        if colour == "vertex":
            err = np.abs(ply.colors.astype(float) - _paint(ply.vertices))
            assert np.median(err) < 6 and "COLOR_0" in attributes
        else:
            assert "TEXCOORD_0" in attributes and len(gltf["images"]) == 1
            from PIL import Image
            tex = np.asarray(Image.open(tmp_path / f"{t['name']}.jpg")).astype(float)
            h, w = tex.shape[:2]
            # Each face's centre: the texture there against the ball's paint there.
            uv = ply.uv[ply.faces].mean(axis=1)
            p = ply.vertices[ply.faces].mean(axis=1)
            got = tex[np.clip(((1 - uv[:, 1]) * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1)]
            err = np.abs(got - _paint(p / np.linalg.norm(p, axis=1, keepdims=True)))
            assert np.median(err) < 8
        assert (tmp_path / f"{t['name']}.prj").is_file() and (tmp_path / f"{t['name']}.origin.json").is_file()
    assert not list((tmp_path / "temp").glob("*.npy"))           # the renders on disk are gone


def test_a_small_tile_budget_cuts_the_ball_into_tiles(gpu_device, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(M, "_training_views", lambda _scene, longest, _origin=None: _cams(longest))
    monkeypatch.setattr(M, "DEPTH_PX", 128)
    monkeypatch.setattr(M, "MAX_TILE_FACES", 120)
    scene, job = _scene({"colour": "texture", "formats": "glb"}), _Job(tmp_path)
    parts = M._volume(job, scene, _BallViewer(gpu_device), gpu_device, tmp_path)
    tiles = parts[0]["tiles"]
    assert parts[0]["triangles"] > 400
    assert len(tiles) >= 4 and all(t["triangles"] <= 120 for t in tiles)
    assert sum(t["triangles"] for t in tiles) == parts[0]["triangles"]
    assert len({t["name"] for t in tiles}) == len(tiles)
