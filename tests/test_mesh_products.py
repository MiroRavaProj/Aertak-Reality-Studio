"""Meshes as products (#64): presets, the command line, the project's listing, downloads and the web viewer's
data. No GPU: the mesh files are written here by the same writer the mesh step uses."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aertak import config, tools
from aertak.library import Library
from aertak.projects import ALIGNMENT, DONE, MODEL, RUNNING
from engine.mesh.files import read_glb, write_glb
from engine.mesh.mesh import Mesh

SRC = str(Path(__file__).resolve().parents[1] / "src")


@pytest.fixture
def home(tmp_path, monkeypatch):
    place = tmp_path / "home"
    (place / "tools").mkdir(parents=True)
    monkeypatch.setattr(config, "HOME", place)
    monkeypatch.setenv("AERTAK_HOME", str(place))
    monkeypatch.setenv("PYTHONPATH", SRC)
    config.change(projects=str(tmp_path / "projects"))
    tools.all_tools(reload=True)
    yield place
    monkeypatch.undo()
    tools.all_tools(reload=True)


def _steps(name: str) -> list[tuple[str, dict]]:
    from aertak.presets import BUILT_IN, clean_steps
    return [(s["step"], s["settings"]) for s in clean_steps(BUILT_IN[name]["steps"])]


def test_the_mesh_presets(home):
    fast, survey, solid = _steps("fast-mesh"), _steps("survey-mesh"), _steps("3d-mesh")
    assert [s for s, _ in fast] == ["align", "train", "mesh"]
    assert [s for s, _ in survey] == ["align", "train", "ortho", "dsm", "mesh"]
    assert [s for s, _ in solid] == ["align", "train", "mesh"]
    assert fast[1][1]["quality"] == "ultrafast" and survey[1][1]["quality"] == "balanced"
    assert solid[1][1]["quality"] == "quality"
    assert (fast[-1][1]["method"], fast[-1][1]["detail"]) == ("surface", "draft")
    assert (survey[-1][1]["method"], survey[-1][1]["detail"]) == ("surface", "standard")
    assert (solid[-1][1]["method"], solid[-1][1]["detail"]) == ("volume", "standard")
    for unchanged in ("balanced", "maximum"):          # their run time and outputs stay as they were
        assert "mesh" not in [s for s, _ in _steps(unchanged)]


def test_a_mesh_step_comes_last(home):
    from aertak.presets import clean_steps
    with pytest.raises(ValueError, match="mesh"):
        clean_steps([{"tool": "mesh"}, {"tool": "ortho"}])


def test_the_command_line_runs_a_mesh_step(home):
    from aertak.cli import parse_step
    from aertak.presets import clean_steps
    step = parse_step("mesh:method=volume,detail=full")
    assert step == {"tool": "mesh", "settings": {"method": "volume", "detail": "full"}}
    (cleaned,) = clean_steps([step])
    assert cleaned["step"] == "mesh" and cleaned["settings"]["method"] == "volume"
    with pytest.raises(ValueError):
        clean_steps([parse_step("mesh:method=sideways")])


MESHER = """
import json
from pathlib import Path
from aertak.tools import MESH, TRAIN, Tool
def train(job):
    Path(job["model"], "model.ply").write_text("ply")
def mesh(job):
    folder = Path(job["model"], "mesh")
    folder.mkdir(exist_ok=True)
    (folder / "mesh.glb").write_text(job["source"])
    (folder / "mesh.json").write_text(json.dumps({"files": ["mesh.glb"], "meshes": []}))
TOOLS = [Tool(name="t", title="T", step=TRAIN, run=train), Tool(name="m", title="M", step=MESH, run=mesh)]
"""


def test_a_mesh_by_itself_starts_from_the_newest_model(home, tmp_path):
    import time

    from PIL import Image
    (home / "tools" / "mesher.py").write_text(MESHER)
    tools.all_tools(reload=True)
    lib = Library()
    lib.queue.start()
    try:
        project = lib.create("Field")
        shots = tmp_path / "shots"
        shots.mkdir()
        for i in range(3):
            Image.new("RGB", (32, 24), (i, 80, 90)).save(shots / f"p{i}.jpg")
        lib.add_folders(project, "chunk-1", [str(shots)])

        def until(what):
            end = time.time() + 40
            while not what():
                assert time.time() < end, "it never happened"
                time.sleep(0.05)
        until(lambda: project.photo_count("chunk-1") == 3 and not project.chunk("chunk-1").get("adding"))
        aligned = project.new_item("chunk-1", ALIGNMENT, "a")
        aligned.update(state=DONE, steps=[], folders=[str(p) for p in project.photo_folders("chunk-1")],
                       photo_count=3)
        project.save_item(aligned)

        def step(tool):
            run = lib.run(project, "chunk-1", steps=[{"tool": tool}])
            until(lambda: run["state"] not in ("queued", "running"))
            assert run["state"] == "done", run["error"]
            return run
        first, newest = step("t")["model"], step("t")["model"]
        made = step("m")
        assert made["model"] == newest
        item = project.item("chunk-1", newest)
        assert newest in (project.mesh_folder(item) / "mesh.glb").read_text()
        listed = {i["id"]: i for i in lib.full(project)["chunks"][0]["items"]}
        assert "mesh" in listed[newest]["made"] and "mesh" not in listed[first]["made"]
        assert "mesh.glb" in [f["name"] for f in lib.files(project, "chunk-1", newest)]
    finally:
        lib.queue.close()


def _model(tmp_path, origin=(645000.0, 4950000.0, 30.0), mesh_origin=None, dirs=None):
    """A project with an alignment (its frame, its cameras) and a finished model with a two-tile surface mesh."""
    lib = Library()
    project = lib.create("Site", str(tmp_path / "projects"))
    chunk = project.chunks[0]["id"]
    align = project.new_item(chunk, ALIGNMENT, "a")
    folder = project.item_folder(chunk, align["id"])
    (folder / "_survey").mkdir(parents=True)
    (folder / "survey.json").write_text(json.dumps({"frame": {"origin": list(origin), "zone": 32, "south": False,
                                                              "crs": "EPSG:32632"}}))
    if dirs is None:
        dirs = np.tile([0.0, 0.0, -1.0], (10, 1))
    np.savez(folder / "_survey" / "cameras.npz", dirs=np.asarray(dirs, float), eyes=np.zeros((len(dirs), 3)),
             looks=np.zeros((len(dirs), 2)))
    align.update(state=DONE, steps=[])
    project.save_item(align)
    model = project.new_item(chunk, MODEL, "m")
    model.update(state=DONE, alignment=align["id"], steps=[{"step": "mesh", "state": DONE}])
    project.save_item(model)
    out = project.item_folder(chunk, model["id"]) / "mesh"
    out.mkdir()
    tiles = []
    for col in range(2):
        square = Mesh(vertices=np.array([[col, 0, 0], [col + 1, 0, 0], [col + 1, 1, 0.5], [col, 1, 0.5]], float),
                      faces=np.array([[0, 1, 2], [0, 2, 3]]), colors=np.full((4, 3), 200, np.uint8))
        name = f"surface_r0_c{col}"
        write_glb(out / f"{name}.glb", square)
        (out / f"{name}.ply").write_bytes(b"ply")
        tiles.append({"name": name, "files": [f"{name}.glb", f"{name}.ply"], "triangles": 2,
                      "box": [list(map(float, v)) for v in square.box()]})
    index = {"method": "surface", "origin": list(mesh_origin or origin), "units": "metres", "epsg": 32632,
             "meshes": [{"name": "surface", "files": [f for t in tiles for f in t["files"]], "tiles": tiles,
                         "triangles": 4}],
             "files": [f for t in tiles for f in t["files"]]}
    (out / "mesh.json").write_text(json.dumps(index))
    (out / "notes.txt").write_text("not listed")
    return lib, project, project.item(chunk, model["id"])


def test_the_viewer_gets_the_mesh_tiles_where_the_splats_are(home, tmp_path):
    from aertak.views import Views
    lib, project, item = _model(tmp_path)
    (mesh,) = Views(lib).meshes(project, item, "/here")
    assert mesh["method"] == "surface" and mesh["triangles"] == 4 and mesh["formats"] == ["glb", "ply"]
    assert [t["url"] for t in mesh["tiles"]] == ["/here/mesh/surface_r0_c0.glb", "/here/mesh/surface_r0_c1.glb"]
    assert {f["name"]: f["size"] for f in mesh["files"]}["surface_r0_c0.ply"] == 3
    # The mesh and the splats are both relative to the site's origin: the viewer moves the mesh by nothing.
    assert mesh["offset"] == [0.0, 0.0, 0.0]
    lib2, project2, item2 = _model(tmp_path / "other", mesh_origin=(645001.0, 4950000.0, 29.5))
    assert Views(lib2).meshes(project2, item2, "")[0]["offset"] == [1.0, 0.0, -0.5]


def test_the_glb_is_y_up_and_the_viewer_turns_it_back(home, tmp_path):
    """mesh3d.js turns the GLB by +90 degrees about x; that must give back the east, north, up of mesh.json."""
    lib, project, item = _model(tmp_path)
    gltf, binary = read_glb(project.mesh_folder(item) / "surface_r0_c1.glb")
    acc = gltf["accessors"][gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    view = gltf["bufferViews"][acc["bufferView"]]
    stored = np.frombuffer(binary, np.float32, acc["count"] * 3, view["byteOffset"]).reshape(-1, 3)
    turn = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)   # +90 degrees about x
    box = json.loads((project.mesh_folder(item) / "mesh.json").read_text())["meshes"][0]["tiles"][1]["box"]
    back = stored @ turn.T
    np.testing.assert_allclose([back.min(axis=0), back.max(axis=0)], box, atol=1e-6)
    js = (Path(SRC) / "aertak" / "web" / "static" / "mesh3d.js").read_text(encoding="utf-8")
    assert "upright.rotation.x = Math.PI / 2" in js


def test_only_listed_glbs_of_the_mesh_folder_are_served(home, tmp_path):
    from aertak.views import Views
    lib, project, item = _model(tmp_path)
    views = Views(lib)
    assert views.mesh_file(project, item, "surface_r0_c0.glb").name == "surface_r0_c0.glb"
    for name in ("surface_r0_c0.ply", "notes.txt", "mesh.json", "../item.json", "..\\item.json", "other.glb"):
        with pytest.raises(ValueError):
            views.mesh_file(project, item, name)


def test_a_mesh_being_made_is_hidden(home, tmp_path):
    from aertak.views import Views
    lib, project, item = _model(tmp_path)
    assert project.meshes(item)["method"] == "surface"
    item["steps"] = [{"step": "mesh", "state": RUNNING}]
    assert project.meshes(item) == {} and project.mesh_files(item) == []
    assert Views(lib).meshes(project, item, "") == []
    with pytest.raises(ValueError):
        Views(lib).mesh_file(project, item, "surface_r0_c0.glb")


def test_shared_links_serve_the_mesh(home, tmp_path):
    from aertak.users import Users
    from aertak.views import Views
    from aertak.web.api import make_app
    lib, project, item = _model(tmp_path)
    views = Views(lib)
    views.scene = lambda *a, **k: {"state": "none"}
    token = views.share(project, item["chunk"], item["id"])["token"]
    app = make_app(SimpleNamespace(views=views, library=lib, users=Users(), token="t", touched=0.0), local=False)

    async def ask(path):
        got, asked = [], []

        async def receive():  # the request, then nothing until the answer is sent (a file waits for a hang-up)
            if asked:
                await asyncio.sleep(3600)
            asked.append(1)
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            got.append(message)
        await app({"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET",
                   "path": path, "raw_path": path.encode(), "query_string": b"", "headers": [],
                   "scheme": "http", "server": ("pc", 80), "client": ("a", 1)}, receive, send)
        return got[0]["status"], b"".join(m.get("body", b"") for m in got[1:])

    status, body = asyncio.run(ask(f"/s/{token}/view"))
    assert status == 200
    (mesh,) = json.loads(body)["meshes"]
    status, glb = asyncio.run(ask(mesh["tiles"][0]["url"]))
    assert status == 200 and glb[:4] == b"glTF"
    assert asyncio.run(ask(f"/s/{token}/mesh/surface_r0_c0.ply"))[0] == 404
    assert asyncio.run(ask(f"/s/{token}/mesh/notes.txt"))[0] == 404
    assert asyncio.run(ask("/s/nothing/mesh/surface_r0_c0.glb"))[0] == 404


def test_the_warning_for_photos_that_all_look_down(home, tmp_path):
    lib, project, item = _model(tmp_path)
    align = project.item(item["chunk"], item["alignment"])
    assert project.looks_down(align)
    assert lib.full(project)["chunks"][0]["looks_down"]
    tilt = np.radians(30.0)
    side = [[0.0, np.sin(tilt), -np.cos(tilt)]] * 2 + [[0.0, 0.0, -1.0]] * 8     # 80 % look down
    _, project2, item2 = _model(tmp_path / "other", dirs=side)
    assert not project2.looks_down(project2.item(item2["chunk"], item2["alignment"]))
    nearly = np.radians(9.0)
    _, project3, item3 = _model(tmp_path / "third", dirs=[[np.sin(nearly), 0.0, -np.cos(nearly)]] * 10)
    assert project3.looks_down(project3.item(item3["chunk"], item3["alignment"]))
