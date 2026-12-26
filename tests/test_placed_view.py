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


def _sun(viewer, east, north, up, **settings):
    """A sky with little light but its sun, in this direction."""
    from engine.frontend.viewer.light import PLAIN, SkyLight
    sun = np.array([east, north, up], float) / np.linalg.norm([east, north, up])
    viewer._skybox = SimpleNamespace(light=SkyLight(sun, np.full(3, 1.0), PLAIN.ambient * 0.3))
    for name, value in settings.items():
        setattr(viewer.view_settings, name, value)


def test_shadows_fall_away_from_the_sun(viewer) -> None:
    above = (0, -1, 60), (0, 0, 0)
    _, bare = _look(viewer, *above, models=False)
    places = {"west": (-8, 1, 0), "east": (8, 1, 0), "south": (0, -7, 0), "north": (2, 7, 0)}

    def dark():
        _, at = _look(viewer, *above)
        return {name for name, p in places.items() if at(*p)[0] < 0.8 * bare(*p)[0]}
    _sun(viewer, 1, 0, 1)
    assert dark() == {"west"}
    _sun(viewer, 0, 1, 0.5)                                     # The ridge is 4.7 m high.
    assert dark() == {"south"}
    _sun(viewer, 0, 1, 0.5, sky_turn=90.0)                      # Clockwise: from the north to the east.
    assert dark() == {"west"}
    _sun(viewer, 0, 1, 1, sun_height=85.0)
    assert dark() == set()
    _sun(viewer, 0, 1, 1, sky_turn=0.0, sun_height=0.0, shadow_strength=0.0)
    assert dark() == set()
    _, at = _look(viewer, *above)
    assert all(np.allclose(at(*p), bare(*p), atol=1e-6) for p in places.values())
    # Also when only the shadow is in the view.
    _sun(viewer, 0, 1, 0.3, shadow_strength=1.0)
    _, bare = _look(viewer, (0, -13, 8), (0, -12, 0), models=False)
    _, at = _look(viewer, (0, -13, 8), (0, -12, 0))
    assert viewer._models.rect == (0, 0, 0, 0) and at(0, -11, 0)[0] < 0.8 * bare(0, -11, 0)[0]


@pytest.mark.parametrize("sun", [(0.3, 1, 0.35), (-1, 0.4, 0.5), (0.5, 0.6, 0.6)])
def test_the_shadow_is_where_a_ray_to_the_sun_meets_the_model(viewer, sun) -> None:
    item = viewer.workspace.placed.items[0]
    _, bare = _look(viewer, (0, -1, 60), (0, 0, 0), models=False)
    _sun(viewer, *sun)
    _, at = _look(viewer, (0, -1, 60), (0, 0, 0))
    toward = np.array(sun, float) / np.linalg.norm(sun)
    steps = np.arange(-18, 18.1, 0.5)
    hidden = np.array([[P.PlacedModels._hit(item, np.array([x, y, 0.0]), toward) is not None for x in steps]
                       for y in steps])
    checked = {True: 0, False: 0}
    for j, y in enumerate(steps[1:-1], 1):
        for i, x in enumerate(steps[1:-1], 1):
            around = hidden[j - 1:j + 2, i - 1:i + 2]
            # Not at the shadow's edge, nor where the bush, the hedge or the house is seen before the ground.
            if around.any() != around.all() or y > 7 or -7 < y + 8 < 2 and -6 < x < 0 or abs(x) < 7 and abs(y) < 6:
                continue
            assert (at(x, y, 0)[0] < 0.8 * bare(x, y, 0)[0]) == hidden[j, i], (x, y)
            checked[bool(hidden[j, i])] += 1
    assert checked[True] > 10 and checked[False] > 1000


def test_a_model_is_lit_by_the_sun_and_shades_itself(viewer) -> None:
    _sun(viewer, 0, -1, 0.2)
    _, at = _look(viewer, *SOUTH)
    lit = at(3, -1.5, 2)
    _sun(viewer, 0, 1, 0.2)
    _, at = _look(viewer, *SOUTH)
    assert at(3, -1.5, 2).max() < 0.75 * lit.min()
    ridge = (0, -20, 30), (0, 0, 4)                             # The west half of a gable roof, from a sun in the east.
    _sun(viewer, 1, 0, 0.05, shadow_strength=1.0)
    drawn = viewer._models._draw_shadow
    count = []
    viewer._models._draw_shadow = lambda commands: (count.append(viewer._models._map_drawn), drawn(commands))
    _look(viewer, *ridge)
    _look(viewer, *SOUTH)
    assert count == [False, True]                               # Not again for another view.
    viewer.workspace.placed.items[0].gpu = None                 # Another model in the same place, as after a new unit.
    _look(viewer, *SOUTH)
    assert count == [False, True, False]


def test_the_sun_is_found_in_a_picture() -> None:
    from engine.frontend.viewer.light import light, read_light
    from engine.frontend.viewer.skybox import frame
    sky = np.full((256, 512, 3), 110, np.uint8)
    grey = read_light(sky)
    assert grey.color.max() < 0.01                              # An even sky throws no shadow,
    assert light(grey, np.eye(3)).shade().min() > 0.99
    sky[60:68, 380:388] = 255                                   # and this has a sun in the east, 45 degrees high.
    found = read_light(sky)
    assert np.allclose(found.sun, [math.sqrt(0.5), 0, math.sqrt(0.5)], atol=0.03) and found.color.min() > 0.5
    up = found.ambient[0] + found.ambient[3] + 2 * found.ambient[6]
    assert 0.6 < up.mean() + found.color.mean() * found.sun[2] < 1.1        # White ground in it is nearly white.
    turned = light(found, frame((0, 0, 1), 90.0), height=30.0)
    assert np.allclose(turned.sun, [0, -math.cos(math.radians(30)), 0.5], atol=0.03)        # South, clockwise.
    assert turned.shade().max() < 0.8 < light(found, np.eye(3), shadow=0.0).shade().min()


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


def _from_above(placed, height=60.0):
    """The view of a camera that looks down on the scene, north up: pixels per metre, and a drag by (right, down)."""
    from engine.frontend.viewer.tools import view_matrix
    ws, view = placed.ws, SimpleNamespace(x=0.0, y=0.0, w=400.0, h=400.0)
    ws.rig.cam.set_from_view_matrix(view_matrix(np.array([0.0, 0.0, height]), (0, 0, -1), (0, -1, 0)))

    def pull(start, by, let_go=True, **keys):
        assert ws.clip_press(*start, view)
        for part in (0.5, 1.0):
            ws.clip_drag(start[0] + part * by[0], start[1] + part * by[1], view, **keys)
        if let_go:
            ws.clip_release()
    return view, 200 / (height * math.tan(math.radians(ws.rig.fovy) / 2)), pull


def test_the_handles_move_turn_and_resize(tmp_path) -> None:
    x, y = (g.ravel() for g in np.meshgrid(np.arange(-20, 20, 0.25), np.arange(-20, 20, 0.25)))
    points = np.c_[x, y, np.where(x > 5, 2.0, 0.0)].astype(np.float32)
    placed = _placed(tmp_path, points)
    item = placed.items[0]
    view, metre, pull = _from_above(placed)
    # The arrow up points at the camera.
    assert [h.axis for h, p in placed.handles(view) if p is None] == [2]

    def at(kind, **which):
        return next(p for h, p in placed.handles(view)
                    if h.kind == kind and all(getattr(h, k) == v for k, v in which.items()))
    pull(at(P.MOVE), (12 * metre, 0), let_go=False)
    assert np.allclose(item.xyz, [12, 0, 2], atol=0.05)         # It climbs onto the terrace while it is dragged.
    placed.ws.clip_release()
    pull(at(P.AXIS, axis=1), (0, -2 * metre * 60 / 58))        # Its north.
    assert np.allclose(item.xyz, [12, 2, 2], atol=0.05)
    centre = np.array(at(P.MOVE))
    pull(centre + [0, placed.gizmo.reach * metre * 60 / 58], (-10 * metre, 0))      # The ring, at its south, to the west.
    assert 20 < item.heading < 90 and np.allclose(item.xyz[:2], [12, 2])            # Clockwise.
    item.heading = 0.0
    corner = np.array(at(P.SIZE, signs=(1, 1)))
    pull(corner, (corner - centre) * 0.5)
    assert item.placed.scale == pytest.approx(1.5, abs=0.01) and np.allclose(item.xyz[:2], [12, 2])
    corner = np.array(at(P.SIZE, signs=(1, 1)))
    pull(corner, (centre - corner) * 0.23, snap=True)
    assert item.placed.scale == pytest.approx(1.2)
    # By its own roof, and up with shift: then its height is the user's.
    placed.move_to(item, [0, 0, 0])
    item.placed.scale = 1.0
    high = 60 / (60 - 4.0)
    pull((200 + 2 * metre, 200 - 1 * metre), (-4 * metre * high, 0))
    assert np.allclose(item.xyz, [-4, 0, 0], atol=0.4) and placed.on_ground
    pull((200 - 2 * metre, 200 - 1 * metre), (0, -20), vertical=True)
    assert abs(item.xyz[2]) > 0.1 and not placed.on_ground
    placed.move_to(item, [500, 0, 0])
    assert not placed.drop(item)


def test_a_model_is_moved_from_eye_height(tmp_path) -> None:
    from engine.frontend.viewer.tools import view_matrix
    placed = _placed(tmp_path)
    placed.on_ground, item = False, placed.items[0]
    ws, view = placed.ws, SimpleNamespace(x=0.0, y=0.0, w=400.0, h=400.0)
    ws.rig.cam.set_from_view_matrix(view_matrix(np.array([0.0, -30.0, 1.7]), (0, 1, 0), (0, 0, -1)))
    assert ws.clip_press(180, 190, view)                        # The south wall, where no ray meets the ground near.
    ws.clip_drag(250, 190, view)
    assert item.xyz[0] == pytest.approx(70 * 28.5 * math.tan(math.radians(25)) / 200, abs=0.05) and abs(item.xyz[1]) < 1e-9 and item.xyz[2] == 0
    ws.clip_drag(250, 180, view)
    assert 0.5 < item.xyz[1] < 5


def test_a_change_is_undone_and_a_drag_is_let_go(tmp_path) -> None:
    placed = _placed(tmp_path)
    placed.on_ground, item = False, placed.items[0]
    view, metre, pull = _from_above(placed)
    assert not placed.undo()
    pull((200, 200), (5 * metre, 0))
    pull((200 + 5 * metre, 200), (0, 5 * metre))
    assert np.allclose(item.xyz, [5, -5, 0], atol=0.01)
    pull((200 + 5 * metre, 200 + 5 * metre), (40, 40), let_go=False)
    assert placed.cancel() and np.allclose(item.xyz, [5, -5, 0], atol=0.01) and not placed.cancel()
    pull((200 + 5 * metre, 200 + 5 * metre), (0, 0))            # Only a click: nothing to undo.
    assert placed.undo() and np.allclose(item.xyz, [5, 0, 0], atol=0.01)
    assert placed.undo() and np.allclose(item.xyz, [0, 0, 0]) and not placed.undo()
    # A click beside it puts the handles away, and then it does not stand in the way of moving the view.
    assert not placed.click(10, 10, view) and placed.handles(view) == [] and not placed.ws.clip_press(210, 210, view)
    assert placed.click(210, 190, view) and placed.edit
    placed.ws.measures.set_tool(M.POLYLINE)                     # A click on its roof is the tool's.
    assert placed.under(200 + 2 * metre, 200 - metre, view, 1.0) is None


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
    placed.edit = False                                         # Without its red arrow.
    frame()
    near = frame()
    placed.move_to(placed.items[0], [0, 6, 0])
    frame()
    far = frame()
    view = slice(0, 400), slice(0, 400)
    red = lambda image: int(((image[view][..., 0] > 200) & (image[view][..., 1] < 120)).sum())      # noqa: E731
    assert red(near) > 20 and red(far) == 0                     # 4 m of 4.5 m, and 10 m.
    tools.placed.toggle()
    assert placed.edit
    placed.items.clear()
    tools.placed.toggle()
    assert asked == ["add"]
