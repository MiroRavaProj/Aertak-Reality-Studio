"""3D models placed in the viewer (#160): drawn among the splats, moved, picked and measured."""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

import _models_testkit as kit
from engine.frontend.viewer import measure as M
from engine.frontend.viewer import placed as P
from engine.frontend.viewer.camera import CameraRig
from engine.frontend.viewer.workspace import Workspace
from engine.mesh import models
from engine.mesh import placed as store

# The house of the testkit on the middle of its base: x -5 to 5, its south wall at y -1.5, its north wall at 4.5, the
# terrace down to y -4.5, a window in the east wall.
SIZE = 160
GROUND, BUSH, HEDGE = (0.3, 0.3, 0.3), (0.9, 0.1, 0.1), (0.1, 0.1, 0.9)


def _splats() -> dict:
    """Ground, a red bush in front of the west half of the south wall, a blue hedge behind the house."""
    def sheet(a, b, place):
        a, b = (g.ravel() for g in np.meshgrid(a, b))
        return place(a, b)
    ground = sheet(np.arange(-20, 20.1, 0.5), np.arange(-20, 20.1, 0.5), lambda x, y: np.c_[x, y, 0 * x])
    bush = sheet(np.arange(-5, -1, 0.2), np.arange(0, 2.5, 0.2), lambda x, z: np.c_[x, 0 * x - 8, z])
    hedge = sheet(np.arange(-14, 14.1, 0.3), np.arange(0, 4, 0.3), lambda x, z: np.c_[x, 0 * x + 9, z])
    means = np.concatenate([ground, bush, hedge]).astype(np.float32)
    colors = np.repeat([GROUND, BUSH, HEDGE], [len(ground), len(bush), len(hedge)], axis=0).astype(np.float32)
    sizes = np.repeat([[0.3, 0.3, 0.02], [0.15, 0.05, 0.15], [0.2, 0.05, 0.2]], [len(ground), len(bush), len(hedge)], 0)
    n = len(means)
    return dict(means=means, log_scales=np.log(sizes).astype(np.float32),
                rot_quats=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)), opacities=np.full(n, 0.99, np.float32),
                color_logits=np.log(colors / (1 - colors)), features_rest=None)


def _import(chunk, **where) -> store.Placed:
    (chunk / "in").mkdir(exist_ok=True)
    kit.write_gltf(chunk / "in" / "house.glb")
    return models.import_model(chunk / "in" / "house.glb", chunk, "House",
                               **(where or store.from_scene([0, 0, 0], {}, "a")))[0]


def _workspace(points=None) -> Workspace:
    ws = Workspace(CameraRig(fovy=50.0, render_size=(200, 200)), read_means=None if points is None else lambda: points)
    ws.set_georef(level=True)
    return ws


def _placed(tmp_path, points=None, scene=None, **where) -> P.PlacedModels:
    _import(tmp_path, **where)
    ws = _workspace(points)
    ws.placed = P.PlacedModels(ws, tmp_path, scene or {}, "a")
    return ws.placed


@pytest.fixture
def viewer(gpu_device, tmp_path):
    from engine.frontend.viewer.viewer import Viewer
    viewer = Viewer(gpu_device, width=SIZE, height=SIZE, max_splats=1024)
    viewer.show_model(_splats())
    viewer.workspace.set_georef(level=True)
    _import(tmp_path)
    viewer.workspace.placed = P.PlacedModels(viewer.workspace, tmp_path, {}, "a")
    return viewer


def _look(viewer, eye, target, models=True):
    """The picture, and a function that gives the colour at a point of the scene."""
    from engine.frontend.viewer.exports import pose_camera
    eye, target = np.array(eye, float), np.array(target, float)
    ahead = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(ahead, [0, 0, 1])
    right /= np.linalg.norm(right)
    down = np.cross(ahead, right)
    image = viewer.render_image(pose_camera(eye, ahead, down, 40.0, SIZE, SIZE, 0.1, 500.0), SIZE, SIZE, models=models)

    def at(*point):
        d, f = np.array(point) - eye, SIZE / 2 / math.tan(math.radians(20))
        x, y = SIZE / 2 + f * (d @ right) / (d @ ahead), SIZE / 2 + f * (d @ down) / (d @ ahead)
        return image[int(y), int(x)]
    return image, at


SOUTH = (0, -30, 3), (0, 0, 2)


def test_without_a_model_nothing_is_made_and_the_picture_is_the_same(viewer) -> None:
    placed = viewer.workspace.placed
    placed.items[0].placed.visible = False
    plain, _ = _look(viewer, *SOUTH, models=False)
    hidden, _ = _look(viewer, *SOUTH)
    assert np.array_equal(plain, hidden)
    assert viewer._models is None and viewer._pipeline.rasterizer._model_kernels is None
    viewer.workspace.placed = None
    assert np.array_equal(plain, _look(viewer, *SOUTH)[0])
    # And what is measured never has one, also after it was shown.
    viewer.workspace.placed = placed
    placed.items[0].placed.visible = True
    assert not np.array_equal(plain, _look(viewer, *SOUTH)[0])
    assert np.array_equal(plain, _look(viewer, *SOUTH, models=False)[0])


def test_the_model_covers_and_is_covered(viewer) -> None:
    _, bare = _look(viewer, *SOUTH, models=False)
    _, at = _look(viewer, *SOUTH)
    assert bare(3, 9, 1.5)[2] > 0.5 > bare(3, 9, 1.5)[0]        # The hedge,
    wall = at(3, -1.5, 2)
    assert wall[0] > 0.4 and wall[1] > 0.4 and wall.max() - wall.min() < 0.3    # is behind the light wall now.
    assert np.allclose(at(-3, -8, 1.2), bare(-3, -8, 1.2), atol=0.03)       # The bush in front is as before,
    assert np.allclose(at(12, 9, 1.5), bare(12, 9, 1.5), atol=1e-6)         # and so is all beside the house.
    assert np.allclose(at(4, -12, 0), bare(4, -12, 0), atol=1e-6)
    # From the other side the hedge hides the walls, and the white ridge shows above it.
    north = (0, 30, 6), (0, 0, 2)
    _, bare = _look(viewer, *north, models=False)
    _, at = _look(viewer, *north)
    assert np.allclose(at(-3, 4.5, 2.8), bare(-3, 4.5, 2.8), atol=0.03) and at(-3, 4.5, 2.8)[2] > 0.5
    assert bare(0, 1.95, 4.7).max() < 0.1 and at(0, 1.95, 4.7).min() > 0.5


def test_glass_shows_what_is_behind_it(viewer) -> None:
    _, at = _look(viewer, (30, 1.5, 2), (0, 1.5, 2))
    box, room = at(5, 1.5, 1.5), at(5, 2.3, 1.5)
    assert box[0] > box[2] + 0.1 and room[2] > room[0] + 0.1        # The orange box, and beside it the light walls,
    assert box[2] > 0.15                                            # both through the blue pane.


def test_a_texture_ends_as_its_file_says(viewer) -> None:
    from engine.backend.render.models import Material, ModelGeometry
    item = viewer.workspace.placed.items[0]
    halves = np.full((8, 8, 4), 255, np.uint8)
    halves[:, :4, 1:3], halves[:, 4:, :2] = 0, 0                    # Red, then blue.
    corners = np.array([[-4, 0, 1], [4, 0, 1], [4, 0, 5], [-4, 0, 5]], np.float32)     # Shown from u 0 to 2.
    uv = np.array([[0, 1], [2, 1], [2, 0], [0, 0]], np.float32)
    seen = {}
    for name, wrap in (("repeat", 10497), ("clamp", 33071), ("mirror", 33648)):
        item.model = ModelGeometry(corners, np.tile([0, -1, 0], (4, 1)).astype(np.float32),
                                   np.array([[0, 1, 2], [0, 2, 3]]), uv, None, [Material(texture=halves, wrap=(wrap, wrap))])
        item.gpu = None
        _, at = _look(viewer, *SOUTH)
        seen[name] = "".join("r" if at(x, 0, 4)[0] > at(x, 0, 4)[2] else "b" for x in (-3, -1, 1, 3))
    assert seen == {"repeat": "rbrb", "clamp": "rbbb", "mirror": "rbbr"}


def test_a_moved_model_is_drawn_where_it_stands(viewer) -> None:
    placed = viewer.workspace.placed
    first, _ = _look(viewer, *SOUTH)
    placed.move_to(placed.items[0], [0, 0, -50])
    assert not np.array_equal(first, _look(viewer, *SOUTH)[0])
    plain, _ = _look(viewer, *SOUTH, models=False)
    placed.move_to(placed.items[0], [500, 0, 0])
    assert np.allclose(plain, _look(viewer, *SOUTH)[0], atol=1e-6)


def test_a_model_that_moves_leaves_no_trail(viewer) -> None:
    placed = viewer.workspace.placed
    item = placed.items[0]
    places = [[-8, 0, 0], [0, 0, 0], [4, 3, 2], [0, -25, 0], [9, 0, 0], [500, 0, 0], [-3, 0, 0]]   # One very near,
    moved = [(placed.move_to(item, at), _look(viewer, *SOUTH)[0])[1] for at in places]              # one off screen.
    for at, seen in zip(places, moved, strict=True):
        placed.move_to(item, at)
        viewer._models.release()                                    # New layers, which hold nothing yet.
        assert np.array_equal(seen, _look(viewer, *SOUTH)[0]), at


def test_a_model_off_screen_draws_nothing(viewer) -> None:
    placed = viewer.workspace.placed
    plain, _ = _look(viewer, *SOUTH, models=False)
    for at in ([500, 0, 0], [0, -80, 0]):                           # Beside the view, and behind the camera.
        placed.move_to(placed.items[0], at)
        assert np.array_equal(plain, _look(viewer, *SOUTH)[0])
        assert viewer._models.bytes == 0 and viewer._pipeline.rasterizer._model_kernels is None


def test_the_blocks_do_not_show_and_the_samples_are_in_their_places(viewer, monkeypatch) -> None:
    from engine.backend.render import models as drawing
    whole, _ = _look(viewer, *SOUTH)
    viewer._models.release()
    monkeypatch.setattr(drawing, "BLOCK", (37, 23))
    off = np.abs(whole - _look(viewer, *SOUTH)[0]).max(axis=-1)
    assert off.max() < 1 / 8 and (off > 1 / 255).sum() <= 5         # A sample right on an edge may fall either way.
    # A leaning triangle covers each pixel by as many eighths as it has samples inside it.
    item = viewer.workspace.placed.items[0]
    corners = np.array([[-5, 0, 0.5], [6, 0, 1.7], [0.7, 0, 6]])
    item.model = drawing.ModelGeometry(corners.astype(np.float32), np.tile([0, -1, 0], (3, 1)).astype(np.float32),
                                       np.array([[0, 1, 2]]))
    item.gpu = None
    _look(viewer, *SOUTH)
    layers = viewer._models
    left, top, right, bottom = layers.rect
    assert 0 < left < right < SIZE and 0 < top < bottom < SIZE
    seen = layers.solid.to_numpy()[top:bottom, left:right, 3]
    eye, target = np.array(SOUTH[0], float), np.array(SOUTH[1], float)
    ahead = (target - eye) / np.linalg.norm(target - eye)
    right_, down = np.array([1.0, 0, 0]), np.cross(ahead, [1.0, 0, 0])
    d = corners - eye
    on = SIZE / 2 + SIZE / 2 / math.tan(math.radians(20)) * np.stack([d @ right_, d @ down], 1) / (d @ ahead)[:, None]
    y, x = np.mgrid[top:bottom, left:right] + 0.5
    want = np.zeros(seen.shape)
    for dx, dy in drawing.SAMPLES:
        # The picture is shifted by the sample's place (down is negative dy), so the sample lies the other way.
        px, py = x - dx / 16, y + dy / 16
        sides = [(b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]) for a, b in zip(on, np.roll(on, -1, 0), strict=True)]
        want += np.all(np.array(sides) > 0, axis=0) | np.all(np.array(sides) < 0, axis=0)
    assert ((want > 0) & (want < 8)).sum() > 100
    assert (np.abs(seen - want / 8) < 0.01).mean() > 0.995          # But for a sample right on an edge.
    assert np.abs(seen - want / 8).max() < 0.26


def test_a_picture_has_the_view_s_shape_and_the_models(viewer) -> None:
    viewer._view_size = 200.0, 100.0
    viewer.workspace.placed.items[0].placed.visible = False
    empty = viewer.picture(320)
    viewer.workspace.placed.items[0].placed.visible = True
    seen = viewer.picture(320)
    assert (viewer.width, viewer.height) == (SIZE, SIZE) and viewer._models.bytes == 0      # Its memory went back.
    assert empty.shape == (160, 320, 3) and empty.dtype == np.uint8 and not np.array_equal(empty, seen)


# Without a GPU


def test_the_rectangle_that_boxes_cover() -> None:
    from engine.backend.render.models import screen_rect

    def box(x0, y0, x1, y1, near=2.0, far=4.0):                     # Of these pixels at the near side.
        return np.array([[x * near, y * near, w] for x in (x0, x1) for y in (y0, y1) for w in (near, far)], float)
    size = 200, 100
    assert screen_rect([box(50, 40, 60, 50)], size) == (24, 19, 61, 51)         # The far side is seen at half of it.
    assert screen_rect([box(50, 40, 60, 50), box(150, 60, 190, 90)], size) == (24, 19, 191, 91)
    assert screen_rect([box(50, 40, 900, 900)], size) == (24, 19, 200, 100)
    assert screen_rect([], size) is None and screen_rect([box(900, 40, 990, 50)], size) is None
    assert screen_rect([box(50, 40, 60, 50, near=-2.0, far=-1.0)], size) is None                # Behind the camera,
    around = np.array([[x, y, w] for x in (-5, 5) for y in (-5, 5) for w in (-2, 2)], float)
    assert screen_rect([around], size) == (0, 0, 200, 100)                                      # and partly so.


def test_a_ray_meets_the_model(tmp_path) -> None:
    placed = _placed(tmp_path)
    item = placed.items[0]
    assert placed.pick(np.array([3.0, -30, 2]), np.array([0.0, 1, 0])) == pytest.approx(28.5, abs=1e-4)
    assert placed.pick(np.array([20.0, -30, 2]), np.array([0.0, 1, 0])) is None
    item.placed.scale, item.heading = 2.0, 90.0                     # Its south wall now looks west, 3 from the middle.
    placed.move_to(item, [100, 0, 0])
    assert placed.pick(np.array([50.0, -6, 4]), np.array([1.0, 0, 0])) == pytest.approx(47.0, abs=1e-4)
    item.placed.visible = False
    assert placed.pick(np.array([50.0, -6, 4]), np.array([1.0, 0, 0])) is None


def test_measuring_picks_the_nearer_of_model_and_splats(tmp_path) -> None:
    points = np.stack(np.meshgrid(np.arange(-20, 20, 0.25), np.arange(-20, 20, 0.25), [0.0]), -1).reshape(-1, 3)
    placed = _placed(tmp_path, points.astype(np.float32))
    ws, view = placed.ws, SimpleNamespace(x=0.0, y=0.0, w=200.0, h=200.0)
    from engine.frontend.viewer.tools import view_matrix
    ws.rig.cam.set_from_view_matrix(view_matrix(np.array([0.0, 1.5, 40.0]), (0, 0, -1), (0, -1, 0)))
    assert ws.pick(100, 100, view)[2] == pytest.approx(5.0, abs=0.05)       # The ridge,
    placed.items[0].placed.visible = False
    assert ws.pick(100, 100, view)[2] == pytest.approx(0.0, abs=0.3)        # and the ground without the house.


def _line(placed, kind, points) -> M.Measurement:
    m = M.Measurement(kind=kind, points=[tuple(map(float, p)) for p in points], ident=1)
    placed.ws.measures.items.append(m)
    placed.set_boundary(m)
    return m


def test_the_distance_to_a_boundary(tmp_path) -> None:
    placed = _placed(tmp_path)
    item = placed.items[0]
    assert placed.to_boundary(item) is None
    line = _line(placed, M.POLYLINE, [(-50, -8.5, 3), (50, -8.5, 3)])
    gap, on_model, on_line = placed.to_boundary(item)
    assert gap == pytest.approx(4.0, abs=1e-3)                  # From the terrace, level, whatever the heights.
    assert on_model[1] == pytest.approx(-4.5, abs=1e-3) and on_line[2] == pytest.approx(3.0)
    placed.move_to(item, [0, 0.75, 0])
    assert placed.to_boundary(item)[0] == pytest.approx(4.75, abs=1e-3)
    item.heading = 180.0
    placed.changed(item)
    assert placed.to_boundary(item)[0] == pytest.approx(4.75, abs=1e-3)     # The north wall, 4.5 from the middle.
    placed.move_to(item, [0, -8, 0])
    assert placed.to_boundary(item)[0] == 0.0
    assert placed.limit == P.LIMIT == 4.5
    placed.limit = 3.0
    kept = M.Measurement.from_json(json.loads(json.dumps(line.to_json())))
    assert kept.extra == {"boundary": True, "limit": 3.0}
    # The notch of the terrace is measured, not the outline around it: a short line inside it does not touch.
    placed.ws.measures.items.clear()
    placed.move_to(item, [0, 0, 0])
    item.heading = 0.0
    _line(placed, M.DISTANCE, [(3, -4, 0), (3, -5, 0)])
    assert placed.to_boundary(item)[0] == pytest.approx(1.5, abs=1e-3)      # The terrace ends at y -2.5 there,
    placed.ws.measures.items.clear()                                        # and at x 1 beside it: 2 away.
    _line(placed, M.AREA, [(9, -20, 0), (9, 20, 0), (30, 0, 0)])            # An area counts by its edge.
    assert placed.to_boundary(item)[0] == pytest.approx(4.0, abs=1e-3)


def test_changes_are_saved_and_those_of_others_taken_over(tmp_path) -> None:
    frame = {"origin": [645800.0, 4950300.0, 184.0], "crs": "EPSG:32632"}
    placed = _placed(tmp_path, scene=frame, **store.from_scene([1, 2, 3], frame, "a"))
    item = placed.items[0]
    assert item.xyz.tolist() == [1, 2, 3] and placed.world(item) == [645801.0, 4950302.0, 187.0]
    item.heading, item.placed.scale = 30.0, 1.5
    placed.move_to(item, [10, 20, 30])
    placed.refresh()
    saved = store.load(item.folder)
    assert (saved.position, saved.heading_deg, saved.scale) == ([645810.0, 4950320.0, 214.0], 30.0, 1.5)
    assert not item.changed_at and P.PlacedModels(placed.ws, tmp_path, frame, "a").items[0].xyz.tolist() == [10, 20, 30]
    store.change(item.folder, visible=False)
    placed.refresh()
    assert placed.items == [item] and not placed.shown()
    models.convert_again(item.folder, units="cm")               # The shape itself changed: read again.
    placed.refresh()
    assert placed.items[0] is not item and np.ptp(placed.items[0].model.vertices[:, 0]) == pytest.approx(0.1, abs=1e-4)
    (item.folder / store.FILE).unlink()
    placed.refresh()
    assert placed.items == [] and placed.item is None
    # Without GPS the place counts for one alignment only.
    _import(tmp_path)
    other = P.PlacedModels(placed.ws, tmp_path, {}, "b")
    assert other.items == [] and other.elsewhere == 1


def test_the_handles_move_turn_and_set_down(tmp_path) -> None:
    x, y = (g.ravel() for g in np.meshgrid(np.arange(-20, 20, 0.25), np.arange(-20, 20, 0.25)))
    points = np.c_[x, y, np.where(x > 5, 2.0, 0.0)].astype(np.float32)
    placed = _placed(tmp_path, points)
    item, view = placed.items[0], SimpleNamespace(x=0.0, y=0.0, w=400.0, h=400.0)
    from engine.frontend.viewer.tools import view_matrix
    placed.ws.rig.cam.set_from_view_matrix(view_matrix(np.array([0.0, 0.0, 60.0]), (0, 0, -1), (0, -1, 0)))
    places = {h.kind: at for h, at in placed.handles(view)}
    assert set(places) == {P.MOVE, P.ROTATE}
    ws = placed.ws

    def pull(start, by, **keys):
        assert ws.clip_press(*start, view)
        ws.clip_drag(start[0] + by[0], start[1] + by[1], view, **keys)
        ws.clip_release()
    metre = 200 / (60 * math.tan(math.radians(ws.rig.fovy) / 2))
    pull(places[P.MOVE], (12 * metre, 0))
    assert np.allclose(item.xyz, [12, 0, 2], atol=0.05)         # It climbed onto the terrace.
    before = item.heading
    knob = {h.kind: at for h, at in placed.handles(view)}[P.ROTATE]
    pull(knob, (0, 5 * metre))                                  # South on the screen: clockwise from the east.
    assert 5 < (item.heading - before) % 360 < 90
    placed.on_ground = False
    pull({h.kind: at for h, at in placed.handles(view)}[P.MOVE], (-12 * metre * 60 / 58, 0))   # 2 nearer to the camera.
    assert np.allclose(item.xyz, [0, 0, 2], atol=0.05)
    placed.edit = False
    assert placed.handles(view) == [] and not ws.clip_press(200, 200, view)
    placed.move_to(item, [500, 0, 0])
    assert not placed.drop(item)


def test_studio_brings_in_a_model_and_takes_it_out(tmp_path, monkeypatch) -> None:
    from aertak import projects
    from aertak.studio.link import ShownModels
    x, y = (g.ravel() for g in np.meshgrid(np.arange(-20, 20, 0.25), np.arange(-20, 20, 0.25)))
    ws, said = _workspace(np.c_[x, y, np.full(x.size, 7.0)].astype(np.float32)), []
    link = SimpleNamespace(say=lambda text, bad=False: said.append((text, bad)), ask=lambda what: what(None))
    ws.measures.scale, ws.measures.calibrated = 0.5, True           # One unit of the scene is half a metre.
    ws.rig.cam.eye, ws.rig.cam.pivot_dist = np.array([0.0, 0.0, 500.0]), 500.0
    shown = ws.placed = ShownModels(link, ws, tmp_path / "chunk", {}, "a")
    kit.write_obj(tmp_path / "house.obj")
    shown.bring_in(tmp_path / "house.obj")
    item = shown.item
    assert item.xyz[2] == pytest.approx(7.0) and item.size()[0] == pytest.approx(20.0) and not shown.adding
    assert said[0][0].startswith("house is placed") and not said[0][1]
    assert ws.fly is not None                                       # From 500 away it would hardly be seen.
    shown.read_as(item, units="cm")
    assert shown.item.size()[0] == pytest.approx(0.2) and shown.item.placed.scale == 2.0
    gone = []
    monkeypatch.setattr(projects, "recycle", lambda folder: (gone.append(folder), (folder / store.FILE).unlink()))
    shown.remove(shown.item)
    assert gone == [item.folder] and shown.items == []
    with pytest.raises(ValueError):
        shown.bring_in(tmp_path / "missing.obj")
    assert not shown.adding


def test_studio_draws_the_section_and_the_handles(gpu_device, tmp_path) -> None:
    pytest.importorskip("imgui_bundle")
    from imgui_bundle import imgui

    from engine.frontend.viewer.ui import studio
    from engine.frontend.viewer.ui.scene_tools import SceneToolsUI
    from engine.frontend.viewer.viewer import Rect
    from test_studio_ui_render import _draw
    ui = studio.StudioUI(gpu_device, hub=False, actions=None, setup=None, rig=None, commands=studio.UiCommands(),
                         settings=studio.ViewportSettings())
    placed = _placed(tmp_path)
    ws, asked = placed.ws, []
    placed.add = lambda: asked.append("add")
    tools = SceneToolsUI(ui, ws, request=asked.append, invalidate=lambda: None)
    from engine.frontend.viewer.tools import view_matrix
    ws.rig.cam.set_from_view_matrix(view_matrix(np.array([0.0, 0.0, 60.0]), (0, 0, -1), (0, -1, 0)))
    ui.expand_all = True

    def frame():
        def build(width, height):
            tools.placed.overlay(imgui.get_background_draw_list(), Rect(0.0, 0.0, 400.0, 400.0))
            imgui.set_next_window_pos(imgui.ImVec2(400, 0))
            imgui.set_next_window_size(imgui.ImVec2(400, 1000))
            imgui.begin("panel")
            tools.placed.section()
            imgui.end()
        return _draw(ui, gpu_device, 800, 1000, build)

    frame()
    bare = frame()
    assert bare[150:250, 150:250].any()                         # The handles and the outline.
    _line(placed, M.POLYLINE, [(-15, -8.5, 0), (15, -8.5, 0)])
    frame()
    near = frame()
    placed.move_to(placed.items[0], [0, 6, 0])
    frame()
    far = frame()
    view = slice(0, 400), slice(0, 400)
    red = lambda image: int(((image[view][..., 0] > 200) & (image[view][..., 1] < 120)).sum())      # noqa: E731
    assert red(near) > 20 and red(far) == 0                     # 4 m of 4.5 m, and 10 m.
    tools.placed.toggle()
    assert not placed.edit
    placed.items.clear()
    tools.placed.toggle()
    assert asked == ["add"]
