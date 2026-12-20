# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Mesh files (#59, #63): PLY, OBJ and GLB carry the same vertices, faces and colour, and GLB is Y up."""

from __future__ import annotations

import numpy as np

from _mesh_testkit import grid, sphere
from engine.mesh.files import read_glb, read_ply, to_gltf_axes, write_glb, write_obj, write_ply
from engine.mesh.finish import vertex_normals


def _textured():
    mesh = grid(4, size=2.0, height=lambda x, y: 0.1 * x)
    mesh.vertices += [1000.0, 2000.0, 50.0]
    mesh.uv = np.c_[(mesh.vertices[:, 0] - 1000.0) / 2.0, (mesh.vertices[:, 1] - 2000.0) / 2.0]
    mesh.texture = np.zeros((16, 16, 3), np.uint8)
    mesh.texture[:8] = [200, 30, 30]
    mesh.normals = vertex_normals(mesh)
    return mesh


def test_ply_round_trip(tmp_path) -> None:
    mesh = sphere(2)
    mesh.colors = (np.abs(mesh.vertices) * 255).astype(np.uint8)
    mesh.normals = vertex_normals(mesh)
    back = read_ply(write_ply(tmp_path / "m.ply", mesh))
    np.testing.assert_allclose(back.vertices, mesh.vertices, atol=1e-6)
    np.testing.assert_array_equal(back.faces, mesh.faces)
    np.testing.assert_array_equal(back.colors, mesh.colors)


def test_obj_with_texture(tmp_path) -> None:
    mesh = _textured()
    files = write_obj(tmp_path / "m.obj", mesh)
    assert [f.name for f in files] == ["m.obj", "m.mtl", "m.jpg"]
    lines = (tmp_path / "m.obj").read_text().splitlines()
    assert "mtllib m.mtl" in lines
    v = np.array([[float(t) for t in ln.split()[1:]] for ln in lines if ln.startswith("v ")])
    f = np.array([[int(t.split("/")[0]) for t in ln.split()[1:]] for ln in lines if ln.startswith("f ")]) - 1
    np.testing.assert_allclose(v, mesh.vertices, atol=1e-5)
    np.testing.assert_array_equal(f, mesh.faces)
    assert sum(ln.startswith("vt ") for ln in lines) == mesh.vertex_count
    assert "map_Kd m.jpg" in (tmp_path / "m.mtl").read_text()


def test_glb_is_valid_and_y_up(tmp_path) -> None:
    mesh = _textured()
    gltf, binary = read_glb(write_glb(tmp_path / "m.glb", mesh, extras={"origin": [1.0, 2.0, 3.0]}))
    prim = gltf["meshes"][0]["primitives"][0]
    assert set(prim["attributes"]) == {"POSITION", "NORMAL", "TEXCOORD_0"}
    assert gltf["asset"]["extras"]["origin"] == [1.0, 2.0, 3.0]
    acc = gltf["accessors"][prim["attributes"]["POSITION"]]
    view = gltf["bufferViews"][acc["bufferView"]]
    pos = np.frombuffer(binary, np.float32, acc["count"] * 3, view["byteOffset"]).reshape(-1, 3)
    np.testing.assert_allclose(pos, to_gltf_axes(mesh.vertices), rtol=1e-6)
    assert np.allclose(acc["min"], pos.min(axis=0)) and np.allclose(acc["max"], pos.max(axis=0))
    idx = gltf["accessors"][prim["indices"]]
    faces = np.frombuffer(binary, np.uint32, idx["count"], gltf["bufferViews"][idx["bufferView"]]["byteOffset"])
    np.testing.assert_array_equal(faces.reshape(-1, 3), mesh.faces)
    # Y up: the faces of ground facing up face +y.
    p = pos[faces.reshape(-1, 3)]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    assert (n[:, 1] > 0).all()
    assert gltf["images"][0]["mimeType"] == "image/jpeg"
    assert len(binary) % 4 == 0


def test_stl_holds_the_triangles_and_their_normals(tmp_path) -> None:
    from engine.mesh.files import read_stl, write_stl
    mesh = sphere(2)
    tris, normals = read_stl(write_stl(tmp_path / "m.stl", mesh))
    np.testing.assert_allclose(tris, mesh.vertices[mesh.faces], atol=1e-6)
    np.testing.assert_allclose(normals, mesh.face_normals(), atol=1e-6)
    assert (tmp_path / "m.stl").stat().st_size == 84 + 50 * mesh.face_count


def test_absolute_coordinates_keep_the_millimetre(tmp_path) -> None:
    mesh = _textured()
    origin = np.array([712345.678, 4987654.321, 123.456])
    back = read_ply(write_ply(tmp_path / "a.ply", mesh, offset=origin))
    assert back.vertices.dtype == np.float64
    np.testing.assert_allclose(back.vertices, mesh.vertices + origin, rtol=0, atol=1e-9)
    write_obj(tmp_path / "a.obj", mesh, offset=origin, comment="absolute UTM")
    lines = (tmp_path / "a.obj").read_text().splitlines()
    assert "# absolute UTM" in lines
    v = np.array([[float(t) for t in ln.split()[1:]] for ln in lines if ln.startswith("v ")])
    np.testing.assert_allclose(v, mesh.vertices + origin, rtol=0, atol=0.0005)
    # Relative: the same mesh without the offset, finer.
    rel = read_ply(write_ply(tmp_path / "r.ply", mesh))
    np.testing.assert_allclose(rel.vertices + origin, mesh.vertices + origin, rtol=0, atol=1e-3)


def test_glb_north_is_minus_z_and_a_surface_is_double_sided(tmp_path) -> None:
    mesh = _textured()
    mesh.vertices = mesh.vertices - mesh.vertices.min(axis=0)
    gltf, binary = read_glb(write_glb(tmp_path / "s.glb", mesh, double_sided=True))
    acc = gltf["accessors"][gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    pos = np.frombuffer(binary, np.float32, acc["count"] * 3, gltf["bufferViews"][acc["bufferView"]]["byteOffset"])
    pos = pos.reshape(-1, 3)
    north = np.argmax(mesh.vertices[:, 1])
    assert pos[north, 2] == -mesh.vertices[north, 1] and pos[north, 1] == np.float32(mesh.vertices[north, 2])
    assert gltf["materials"][0]["doubleSided"] is True
    assert "KHR_materials_unlit" in gltf["extensionsUsed"] and "extensionsRequired" not in gltf


def test_glb_vertex_colours_are_linear(tmp_path) -> None:
    # glTF reads COLOR_0 as linear; the photos' bytes are sRGB, so mid grey 128 is stored as about 0.216.
    mesh = grid(2)
    mesh.colors = np.tile([[128, 0, 255]], (mesh.vertex_count, 1)).astype(np.uint8)
    gltf, binary = read_glb(write_glb(tmp_path / "c.glb", mesh))
    acc = gltf["accessors"][gltf["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]]
    assert acc["componentType"] == 5123 and acc["normalized"] and acc["type"] == "VEC4"
    view = gltf["bufferViews"][acc["bufferView"]]
    rgba = np.frombuffer(binary, np.uint16, acc["count"] * 4, view["byteOffset"]).reshape(-1, 4) / 65535.0
    np.testing.assert_allclose(rgba[0], [0.2158605, 0.0, 1.0, 1.0], atol=1e-4)
