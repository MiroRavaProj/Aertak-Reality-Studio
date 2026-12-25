"""3D models placed in a project (#160): their storage, the readers and the ways to them. No GPU."""
from __future__ import annotations

import base64
import io
import json
import socket
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest

import _models_testkit as kit
from engine.mesh import models, placed
from engine.mesh.files import read_glb

UTM = {"zone": 32, "south": False, "origin": [645800.0, 4950300.0, 184.0], "crs": "EPSG:32632"}


def _saved(tmp_path, **values):
    folder = placed.new_folder(tmp_path, "My house")
    placed.save(folder, placed.Placed(id=folder.name, name="My house", **values))
    return folder


def test_a_placed_model_is_saved_changed_and_listed(tmp_path):
    first, second = _saved(tmp_path, created=1.0), _saved(tmp_path, created=2.0)
    assert (first.name, second.name) == ("my-house", "my-house-2")
    placed.change(first, heading_deg=-90, visible=False)
    broken = placed.new_folder(tmp_path, "broken")
    (broken / placed.FILE).write_text("{")
    listed = placed.list_placed(tmp_path)
    assert [p.id for p in listed] == ["my-house", "my-house-2"]
    assert listed[0].heading_deg == 270.0 and not listed[0].visible
    for wrong in ({"scale": 0}, {"position": [1, 2]}, {"position": [0, 0, float("nan")]}, {"colour": "red"}):
        with pytest.raises(ValueError):
            placed.change(first, **wrong)
    with pytest.raises(ValueError):
        placed.folder_of(tmp_path, "../placed/my-house")


def test_with_gps_the_place_survives_another_origin(tmp_path):
    where = placed.from_scene([10.0, 20.0, -80.0], UTM, "alignment-1")
    assert where == {"position": [645810.0, 4950320.0, 104.0], "frame": {"crs": "EPSG:32632"}}
    model = placed.load(_saved(tmp_path, **where, heading_deg=30.0))
    xyz, heading = placed.in_scene(model, {**UTM, "origin": [645700.0, 4950300.0, 180.0]}, "alignment-2")
    assert xyz.tolist() == [110.0, 20.0, -76.0] and heading == 30.0
    # In the next zone too: the same point of the ground, and the grid's north turned.
    from engine.frontend.geo import utm_to_wgs84, wgs84_to_utm
    next_zone = {"origin": [0.0, 0.0, 0.0], "crs": "EPSG:32633"}
    xyz, heading = placed.in_scene(model, next_zone, "alignment-2")
    assert np.allclose(xyz[:2], wgs84_to_utm(*utm_to_wgs84(645810.0, 4950320.0, 32, False), 33, False))
    assert 1.0 < abs(heading - 30.0) < 6.0


def test_without_gps_the_place_belongs_to_one_alignment(tmp_path):
    frame = {"zone": 0, "south": False, "origin": [0.0, 0.0, 0.0], "crs": "local"}
    folder = _saved(tmp_path, **placed.from_scene([1.0, 2.0, 3.0], frame, "alignment-1"))
    assert json.loads((folder / placed.FILE).read_text())["frame"] == {"crs": "local", "alignment": "alignment-1"}
    model = placed.load(folder)
    assert placed.in_scene(model, frame, "alignment-1")[0].tolist() == [1.0, 2.0, 3.0]
    assert placed.in_scene(model, frame, "alignment-2") is None
    assert placed.in_scene(model, UTM, "alignment-1") is None


def test_the_heading_is_clockwise_from_north():
    ahead = placed.matrix([5.0, 5.0, 0.0], 90.0, 2.0) @ [0.0, 1.0, 0.0, 1.0]
    assert np.allclose(ahead, [7.0, 5.0, 0.0, 1.0])


# The readers


def _converted(folder):
    """The triangles of a model.glb by colour: middles, areas, normals (east, north, up), and its glTF."""
    tree, binary = read_glb(folder / placed.GLB)
    kinds = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}
    widths = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def rows(k):
        a = tree["accessors"][k]
        width = widths[a["type"]]
        return np.frombuffer(binary, kinds[a["componentType"]], a["count"] * width,
                             tree["bufferViews"][a["bufferView"]]["byteOffset"]).reshape(-1, width)
    out = []
    for part in tree["meshes"][0]["primitives"]:
        at, index = part["attributes"], rows(part["indices"]).ravel()
        x, y, z = rows(at["POSITION"])[index].astype(float).T
        p = np.c_[x, -z, y].reshape(-1, 3, 3)
        cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        nx, ny, nz = rows(at["NORMAL"])[index].astype(float).T
        assert ((np.c_[nx, -nz, ny].reshape(-1, 3, 3) * cross[:, None]).sum(axis=2) > 0).all()  # Winding and normals agree.
        looks = tree["materials"][part["material"]]
        assert looks["doubleSided"]
        out.append({"points": p, "area": np.linalg.norm(cross, axis=1) / 2, "normal": cross.sum(axis=0) / 2,
                    "looks": looks, "uv": rows(at["TEXCOORD_0"])[index] if "TEXCOORD_0" in at else None,
                    "colors": rows(at["COLOR_0"])[index] / 65535 if "COLOR_0" in at else None})
    return out, tree, binary


def _srgb(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055) * 255


def _expected():
    """Middle, area and summed normal of each of the house's materials, about the middle of its base."""
    out = {}
    for name, polygons in kit._convex().items():
        p = kit._soup(polygons).reshape(-1, 3, 3) - [5.0, 1.5, 0.0]
        cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) / 2
        area = np.linalg.norm(cross, axis=1)
        out[name] = (area @ p.mean(axis=1) / area.sum(), area.sum(), cross.sum(axis=0))
    return out


@pytest.mark.parametrize("kind", list(kit.WRITERS))
def test_the_house_is_the_same_from_every_format(tmp_path, kind):
    kit.WRITERS[kind](tmp_path / f"House {kind}.{kind}")
    new, problems = models.import_model(tmp_path / f"House {kind}.{kind}", tmp_path / "chunk")
    folder = placed.folder_of(tmp_path / "chunk", new.id)
    assert not problems and np.allclose(new.size, kit.SIZE) and new.format == kind
    declared = {"glb": ("m", "y"), "gltf": ("m", "y"), "dae": ("in", "z"), "3mf": ("mm", "z")}
    assert (new.units, new.up) == declared.get(kind, ("m", "y" if kind == "obj" else "z"))
    assert (new.units_from, new.up_from) == (("file",) * 2 if kind in declared else ("guess",) * 2)
    parts, tree, binary = _converted(folder)
    want = _expected()
    if kind in ("stl", "off", "ply"):         # One surface: the whole of it is right, so no part is mirrored.
        (part,) = parts
        area = sum(a for _, a, _ in want.values())
        assert np.isclose(part["area"].sum(), area, rtol=1e-5)
        assert np.allclose(part["area"] @ part["points"].mean(axis=1) / area,
                           sum(m * a for m, a, _ in want.values()) / area, atol=1e-4)
        if kind == "ply":
            red = np.flatnonzero((np.abs(_srgb(part["colors"][:, :3]) - (200, 30, 30)) < 1).all(axis=1))
            assert np.allclose(part["points"].reshape(-1, 3)[red].mean(axis=0), want["door"][0], atol=0.4)
        return
    for name, (middle, area, normal) in want.items():
        r, g, b, a = kit.COLORS[name]
        (part,) = [p for p in parts if np.allclose(
            _srgb(p["looks"]["pbrMetallicRoughness"]["baseColorFactor"][:3]), (r, g, b), atol=1)]
        assert np.isclose(part["area"].sum(), area, rtol=1e-4), name
        assert np.allclose(part["area"] @ part["points"].mean(axis=1) / area, middle, atol=1e-3), name
        assert np.allclose(part["normal"], normal, atol=1e-3), name
        assert part["looks"]["alphaMode"] == ("BLEND" if a < 1 else "OPAQUE")
        assert np.isclose(part["looks"]["pbrMetallicRoughness"]["baseColorFactor"][3], a, atol=0.002)
        if name == "roof" and kind != "3mf":
            corners = part["points"].reshape(-1, 3) + [5.0, 1.5, 0.0]
            uv = np.array([kit.roof_uv(c) for c in corners])
            assert np.allclose(part["uv"], np.c_[uv[:, 0], 1 - uv[:, 1]], atol=1e-4)
            view = tree["bufferViews"][tree["images"][0]["bufferView"]]
            from PIL import Image
            image = Image.open(io.BytesIO(binary[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]))
            assert np.allclose(image.convert("RGB").getpixel((32, 4)), 255, atol=6)        # The ridge's white.
    originals = {p.relative_to(folder / placed.ORIGINAL).as_posix() for p in (folder / placed.ORIGINAL).rglob("*.*")}
    assert originals == {"glb": {"House glb.glb"}, "gltf": {"House gltf.gltf", "House gltf.bin", "tex tures/roof.png"},
                         "dae": {"House dae.dae", "roof.png"}, "3mf": {"House 3mf.3mf"},
                         "obj": {"House obj.obj", "House obj.mtl", "roof tiles.png"}}[kind]


def test_units_and_up_axis_are_guessed_and_can_be_corrected(tmp_path):
    kit.write_obj(tmp_path / "a.obj", 1000.0, "z", "# FreeCAD v1.0")
    new, _ = models.import_model(tmp_path / "a.obj", tmp_path)
    assert (new.units, new.units_from, new.up, new.up_from) == ("mm", "guess", "z", "guess")
    assert np.allclose(new.size, kit.SIZE)
    folder = placed.folder_of(tmp_path, new.id)
    placed.change(folder, heading_deg=45.0)
    new = models.convert_again(folder, units="ft")
    assert (new.units, new.units_from, new.up_from, new.heading_deg) == ("ft", "user", "guess", 45.0)
    assert np.allclose(new.size, np.array(kit.SIZE) * 304.8)
    new = models.convert_again(folder, units="mm", up="y")
    assert np.allclose(new.size, [kit.SIZE[0], kit.SIZE[2], kit.SIZE[1]]) and new.up_from == "user"
    kit.write_obj(tmp_path / "b.obj", 100.0, "y", "# File units = centimeters")
    new, _ = models.import_model(tmp_path / "b.obj", tmp_path)
    assert (new.units, new.units_from) == ("cm", "file") and np.allclose(new.size, kit.SIZE)
    for wrong in ("yard", "0", "nan", "-1"):
        with pytest.raises(ValueError, match="unit"):
            models.convert_again(folder, units=wrong)


def test_text_and_embedded_kinds(tmp_path):
    kit.write_stl(tmp_path / "a.stl", text=True)
    assert np.allclose(models.import_model(tmp_path / "a.stl", tmp_path)[0].size, kit.SIZE)
    kit.write_gltf(tmp_path / "b.gltf", embedded=True)
    new, problems = models.import_model(tmp_path / "b.gltf", tmp_path)
    assert np.allclose(new.size, kit.SIZE) and not problems


def _gltf(path, primitive, arrays, **more):
    """A glTF of one primitive; ``arrays``: (rows, component type, kind, more of the accessor)."""
    blob, views, accessors = b"", [], []
    for rows, component, kind, extra in arrays:
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": rows.nbytes})
        accessors.append({"bufferView": len(views) - 1, "componentType": component, "count": len(rows), "type": kind,
                          **extra})
        blob += rows.tobytes() + b"\0" * (-rows.nbytes % 4)
    path.write_text(json.dumps({
        "asset": {"version": "2.0"}, "nodes": [{"mesh": 0}], "meshes": [{"primitives": [primitive]}],
        "buffers": [{"byteLength": len(blob), "uri": "data:;base64," + base64.b64encode(blob).decode()}],
        "bufferViews": views, "accessors": accessors, **more}))
    return path


def test_the_rarer_parts_of_gltf(tmp_path):
    square = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], "<f4")
    zigzag = square[[0, 1, 3, 2]]
    for mode, points in ((6, square), (5, zigzag)):
        path = _gltf(tmp_path / f"{mode}.gltf", {"attributes": {"POSITION": 0}, "mode": mode}, [(points, 5126, "VEC3", {})])
        (part,) = models.read(models.Files(path)).parts
        assert len(part.points) == 6 and part.points.max() == 10
    # Whole numbers for 0 to 1, moved texture coordinates, and a list with only its changes stored.
    uv = np.array([[0, 0], [65535, 0], [65535, 65535], [0, 65535]], "<u2")
    where = {"index": 0, "extensions": {"KHR_texture_transform": {"scale": [2, 3], "offset": [0.5, 0]}}}
    path = _gltf(tmp_path / "uv.gltf", {"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "mode": 6, "material": 0},
                 [(square, 5126, "VEC3", {}), (uv, 5123, "VEC2", {"normalized": True})],
                 materials=[{"pbrMetallicRoughness": {"baseColorTexture": where}}], textures=[{"source": 0}],
                 images=[{"uri": "data:image/png;base64," + base64.b64encode(kit.picture()).decode()}],
                 extensionsRequired=["KHR_texture_transform"])
    (part,) = models.read(models.Files(path)).parts
    assert np.allclose(part.uv.max(axis=0), [2.5, 3.0])
    sparse = {"sparse": {"count": 1, "indices": {"bufferView": 1, "componentType": 5123},
                         "values": {"bufferView": 2}}}
    path = _gltf(tmp_path / "sparse.gltf", {"attributes": {"POSITION": 0}, "mode": 6},
                 [(square, 5126, "VEC3", sparse), (np.array([[2]], "<u2"), 5123, "SCALAR", {}),
                  (np.array([[20, 20, 0]], "<f4"), 5126, "VEC3", {})])
    (part,) = models.read(models.Files(path)).parts
    assert part.points.max() == 20
    path = _gltf(tmp_path / "packed.gltf", {"attributes": {"POSITION": 0}}, [(square, 5126, "VEC3", {})],
                 extensionsRequired=["KHR_draco_mesh_compression"])
    with pytest.raises(ValueError, match="without compression"):
        models.read(models.Files(path))


def test_hollow_polygons_keep_their_shape():
    ell = np.array([[0, 0, 0], [4, 0, 0], [4, 4, 0], [2, 1, 0], [0, 4, 0]], float)
    dart = np.array([[0, 0, 0], [4, 0, 0], [1, 1, 0], [0, 4, 0]], float)
    points = np.concatenate([ell, dart[[1, 2, 3, 0]], dart])
    p = points[models.triangulate(points, [5, 4, 4])].reshape(-1, 3, 3)
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2] / 2
    assert (cross >= 0).all() and np.isclose(cross.sum(), 10 + 4 + 4) and np.isclose(cross[-3:].sum(), 10)


def test_blenders_colours_are_linear(tmp_path):
    (tmp_path / "a.obj").write_text("mtllib a.mtl\nusemtl a\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    for head, value in (("# Blender 4.0.2 MTL File: 'None'\n", 0.5), ("", 0.2140)):
        (tmp_path / "a.mtl").write_text(head + "newmtl a\nKd 0.5 0.5 0.5\n")
        (part,) = models.read(models.Files(tmp_path / "a.obj")).parts
        assert np.allclose(part.material.color, (value, value, value, 1.0), atol=1e-3)


# Files from anywhere


def test_nothing_outside_the_models_folder_is_read(tmp_path):
    from PIL import Image
    inside, secret = tmp_path / "in", tmp_path / "secret.png"
    inside.mkdir()
    Image.new("RGB", (4, 4), "red").save(secret)
    (tmp_path / "secret.mtl").write_text("newmtl a\nKd 1 0 0\n")
    body = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nusemtl a\nf 1/1 2/1 3/1\n"
    for name in ("../secret.png", str(secret), secret.as_uri(), "..\\secret.png", "x/../../secret.png", "%2e%2e/secret.png"):
        (inside / "a.mtl").write_text(f"newmtl a\nmap_Kd {name}\n")
        (inside / "a.obj").write_text("mtllib a.mtl\n" + body)
        files = models.Files(inside / "a.obj")
        model = models.read(files)
        assert not model.parts[0].material.texture and "secret.png" in model.problems[0]
        assert [p.name for p in files.used] == ["a.obj", "a.mtl"]
    (inside / "b.obj").write_text("mtllib ../secret.mtl\n" + body)
    assert "colours are missing" in models.read(models.Files(inside / "b.obj")).problems[0]
    triangle = np.zeros((3, 3), "<f4")
    path = _gltf(inside / "c.gltf", {"attributes": {"POSITION": 0}}, [(triangle, 5126, "VEC3", {})])
    tree = json.loads(path.read_text())
    tree["buffers"][0]["uri"] = "../secret.png"
    path.write_text(json.dumps(tree))
    with pytest.raises(ValueError, match="missing"):
        models.read(models.Files(path))


def test_large_and_damaged_files_end_in_a_clear_message(tmp_path, monkeypatch):
    for kind, write in kit.WRITERS.items():
        path = write(tmp_path / f"a.{kind}")[0]
        whole = path.read_bytes()
        for cut in (0, 10, len(whole) // 3, len(whole) - len(whole) // 5):
            path.write_bytes(whole[:cut])
            try:
                models.read(models.Files(path))       # An OBJ or a text STL may still be one, only smaller.
            except ValueError as error:
                assert path.name in str(error)
        path.write_bytes(whole)
        with monkeypatch.context() as m:
            m.setattr(models, "MAX_TRIANGLES", 20)
            with pytest.raises(ValueError, match="triangles"):
                models.read(models.Files(path))
        with monkeypatch.context() as m:
            m.setattr(models, "MAX_BYTES", 100)
            with pytest.raises(ValueError, match="larger"):
                models.read(models.Files(path))
    (tmp_path / "far.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n")
    (tmp_path / "loop.dae").write_text(
        '<COLLADA><library_visual_scenes><visual_scene id="s"><node id="n"><instance_node url="#n"/></node></visual_scene>'
        '</library_visual_scenes><scene><instance_visual_scene url="#s"/></scene></COLLADA>')
    (tmp_path / "points.obj").write_text("v 0 0 0\n")
    for name, said in (("far.obj", "damaged"), ("loop.dae", "hold themselves"), ("points.obj", "no surfaces")):
        with pytest.raises(ValueError, match=said):
            models.import_model(tmp_path / name, tmp_path / "chunk")
    assert not list((tmp_path / "chunk").rglob("*.glb")) and not placed.list_placed(tmp_path / "chunk")


def test_closed_formats_say_what_to_export(tmp_path):
    for name, said in (("a.skp", "File > Export > 3D Model"), ("a.step", "FreeCAD"), ("a.ifc", "FreeCAD"),
                       ("a.fbx", "GLB, DAE or OBJ"), ("a", "GLB, DAE or OBJ")):
        (tmp_path / name).write_bytes(b"x")
        with pytest.raises(ValueError, match=said):
            models.import_model(tmp_path / name, tmp_path)


# In a project


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A project with a finished model, and this PC's API and the web's, both listening."""
    from aertak import client, config, placing
    from aertak.library import Library
    from aertak.projects import ALIGNMENT, DONE, MODEL
    from aertak.service import Server
    from aertak.users import Users
    from aertak.views import Views
    from aertak.web.api import make_app
    monkeypatch.setattr(config, "HOME", tmp_path / "home")
    monkeypatch.setattr(client, "INFO", tmp_path / "home" / "service.json")
    monkeypatch.setattr(placing, "recycle", lambda path: path.rename(tmp_path / "bin"))
    config.change(projects=str(tmp_path / "projects"))
    lib = Library()
    project = lib.create("Plot")
    align = project.new_item("chunk-1", ALIGNMENT)
    folder = project.item_folder("chunk-1", align["id"])
    (folder / "_survey").mkdir()
    (folder / "survey.json").write_text(json.dumps({"frame": UTM, "height": 80.0}))
    np.savez(folder / "_survey" / "cameras.npz", dirs=np.tile([0.0, 0.0, -1.0], (4, 1)),
             eyes=np.tile([0.0, 0.0, 20.0], (4, 1)), looks=np.array([[0, 0], [40, 0], [40, 20], [0, 20]], float))
    align.update(state=DONE)
    project.save_item(align)
    model = project.new_item("chunk-1", MODEL)
    model.update(state=DONE, alignment=align["id"])
    project.save_item(model)
    views = Views(lib)
    monkeypatch.setattr(views, "scene", lambda *a, **k: {"state": "none"})
    service = SimpleNamespace(library=lib, users=Users(), views=views, token="t", touched=0.0, stamp=client.stamp())
    servers = []
    for local in (True, False):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        servers.append(Server(make_app(service, local), "127.0.0.1", port))
    config.write_json(client.INFO, {"port": servers[0].port, "token": "t", "pid": 0})
    yield SimpleNamespace(project=project, model=model, service=service, folder=folder, web=servers[1].port)
    for server in servers:
        server.stop()
    lib.queue.close()


def _run(*words):
    from aertak import cli
    return cli.act(cli.build().parse_args(list(words)))


def test_the_command_line_places_a_model(site, tmp_path, capsys):
    kit.write_obj(tmp_path / "house.obj")
    assert _run("import-model", "Plot", str(tmp_path / "house.obj"), "--name", "New house", "--heading", "30") == 0
    said = capsys.readouterr().out
    assert "size 10.00 x 9.00 x 6.50 m" in said and "unit m (a guess), up axis Y (a guess)" in said
    (one,) = placed.list_placed(site.project.chunk_folder("chunk-1"))
    # In the middle of what the photos see, on the ground, in the project's coordinate system.
    assert one.position == [645820.0, 4950310.0, 124.0] and one.frame == {"crs": "EPSG:32632"} and one.heading_deg == 30.0
    _run("place", "Plot", "new house", "--at", "645800", "4950300", "120", "--scale", "2", "--hide")
    _run("place", "Plot", "new-house", "--up", "z", "--units", "cm")
    capsys.readouterr()
    _run("models", "Plot")
    said = capsys.readouterr().out
    assert "(hidden)" in said and "at 645800.00, 4950300.00, 120.00 (EPSG:32632), heading 30 degrees, scale 2" in said
    assert "unit cm (as you said)" in said
    _run("remove-model", "Plot", "new-house")
    assert not placed.list_placed(site.project.chunk_folder("chunk-1"))
    assert (tmp_path / "bin" / "original" / "house.obj").is_file()


def test_without_gps_the_units_are_said(site, tmp_path, capsys):
    (site.folder / "survey.json").write_text(json.dumps(
        {"frame": {"zone": 0, "south": False, "origin": [0, 0, 0], "crs": "local"}, "height": 80.0}))
    kit.write_stl(tmp_path / "house.stl")
    _run("import-model", "Plot", str(tmp_path / "house.stl"))
    said = capsys.readouterr().out
    assert "in the units of alignment-1" in said and "no GPS" in said and "EPSG" not in said
    assert site.service.views.placed(site.project, site.model, "")[0]["position"] == [20.0, 10.0, -60.0]


def test_the_viewer_and_shared_links_get_only_what_is_shown(site, tmp_path):
    def ask(path, method="GET", body=None, headers=None):
        request = urllib.request.Request(f"http://127.0.0.1:{site.web}{path}", body, headers or {}, method=method)
        try:
            with urllib.request.urlopen(request, timeout=20) as reply:
                return reply.status, reply.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()
    # Uploaded from a browser: the model, its materials and its picture in one request.
    key = site.service.users.new_key("test")
    body = b""
    for path in kit.write_obj(tmp_path / "house.obj"):
        body += (f'--edge\r\nContent-Disposition: form-data; name="files"; filename="{path.name}"\r\n\r\n'.encode()
                 + path.read_bytes() + b"\r\n")
    address = f"/api/v1/projects/{site.project.id}/chunks/chunk-1/placed"
    kind = {"Content-Type": "multipart/form-data; boundary=edge"}
    assert ask(f"{address}/files", "POST", body + b"--edge--\r\n", kind)[0] == 401
    status, new = ask(f"{address}/files", "POST", body + b"--edge--\r\n", {**kind, "Authorization": f"Bearer {key}"})
    new = json.loads(new)
    assert status == 200 and not new["problems"] and new["triangles"] == 72
    assert ask(address, "POST", b'{"path": "C:/a.obj"}',
               {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})[0] == 403
    token = site.service.views.share(site.project, "chunk-1", site.model["id"])["token"]
    (shown,) = json.loads(ask(f"/s/{token}/view")[1])["placed"]
    assert shown["position"] == [20.0, 10.0, -60.0] and "source" not in shown
    status, glb = ask(shown["url"])
    assert status == 200 and glb[:4] == b"glTF"
    for name in ("house.obj", "../placed.json", "placed.json", "other.glb", "%2e%2e/house.glb"):
        assert ask(f"/s/{token}/placed/{name}")[0] == 404
    placed.change(placed.folder_of(site.project.chunk_folder("chunk-1"), new["id"]), visible=False)
    assert json.loads(ask(f"/s/{token}/view")[1])["placed"] == []
    assert ask(shown["url"])[0] == 404
