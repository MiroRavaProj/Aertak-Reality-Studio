"""The 3D models placed in the scene shown (#160): reading their model.glb, where they stand, moving them with the
mouse, picking points on them, and how far their outline is from a line or an area that the user drew.

The files are :mod:`engine.mesh.placed`'s, the drawing :mod:`engine.backend.render.models`'. All in the scene's
local coordinates, with z up."""
from __future__ import annotations

import io
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from engine.backend.render.models import Material, ModelGeometry
from engine.frontend.viewer import measure as M
from engine.frontend.viewer.tools import MOVE, ROTATE, Handle, _line_param, _ray_plane
from engine.mesh import placed as store
from engine.mesh.files import read_glb

UP = np.array([0.0, 0.0, 1.0])
SAVE_AFTER_S = 0.5
MOST_FACES, MOST_EDGES = 300_000, 60_000
BODY, AXIS, SIZE = "body", "axis", "size"
UNDOS = 50
LIMIT = 4.5                     # The least distance to a boundary until the user says another.
BOUNDARIES = (M.DISTANCE, M.POLYLINE, M.AREA)

_TYPES = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_model(path: Path) -> ModelGeometry:
    """The model.glb of a placed model: one mesh with a primitive for each material, y up, in metres."""
    from PIL import Image
    gltf, binary = read_glb(path)

    def view(index: int) -> tuple[int, dict]:
        entry = gltf["bufferViews"][index]
        return entry.get("byteOffset", 0), entry

    def read(index: int) -> np.ndarray:
        acc = gltf["accessors"][index]
        kind, width, count = np.dtype(_TYPES[acc["componentType"]]), _WIDTH[acc["type"]], acc["count"]
        start, entry = view(acc["bufferView"])
        stride = entry.get("byteStride") or kind.itemsize * width
        rows = np.ndarray((count, width), kind, binary, start + acc.get("byteOffset", 0), (stride, kind.itemsize))
        return rows / np.float32(np.iinfo(kind).max) if acc.get("normalized") else rows

    def picture(reference: dict) -> np.ndarray:
        image = gltf["images"][gltf["textures"][reference["index"]]["source"]]
        start, entry = view(image["bufferView"])
        with Image.open(io.BytesIO(binary[start:start + entry["byteLength"]])) as im:
            return np.asarray(im.convert("RGBA"))

    def wrap(reference: dict) -> tuple[int, int]:
        sampler = gltf["textures"][reference["index"]].get("sampler")
        how = gltf["samplers"][sampler] if sampler is not None else {}
        return how.get("wrapS", 10497), how.get("wrapT", 10497)

    materials = []
    for m in gltf.get("materials", []):
        pbr = m.get("pbrMetallicRoughness", {})
        materials.append(Material(
            tuple(pbr.get("baseColorFactor", (1.0, 1.0, 1.0, 1.0))),
            picture(pbr["baseColorTexture"]) if "baseColorTexture" in pbr else None,
            m.get("alphaMode", "OPAQUE"), float(m.get("alphaCutoff", 0.5)),
            wrap(pbr["baseColorTexture"]) if "baseColorTexture" in pbr else (10497, 10497)))
    materials.append(Material())
    points, normals, uvs, colors, faces, parts = [], [], [], [], [], []
    vertex = face = 0
    for primitive in gltf["meshes"][0]["primitives"]:
        attributes = primitive["attributes"]
        p = read(attributes["POSITION"]).astype(np.float32)
        f = (read(primitive["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in primitive
             else np.arange(len(p)).reshape(-1, 3))
        if "NORMAL" in attributes:
            n = read(attributes["NORMAL"]).astype(np.float32)
        else:                                   # Flat: each triangle gets corners of its own.
            p, f = p[f.ravel()], np.arange(f.size).reshape(-1, 3)
            n = np.repeat(np.cross(p[1::3] - p[::3], p[2::3] - p[::3]), 3, axis=0)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
        same = len(p) == gltf["accessors"][attributes["POSITION"]]["count"] and "NORMAL" in attributes
        rows = slice(None) if same else read(primitive["indices"]).ravel() if "indices" in primitive else slice(None)
        uv = read(attributes["TEXCOORD_0"])[rows] if "TEXCOORD_0" in attributes else np.zeros((len(p), 2))
        c = np.ones((len(p), 4), np.float32)
        if "COLOR_0" in attributes:
            own = read(attributes["COLOR_0"])[rows]
            c[:, :own.shape[1]] = own
        points.append(p)
        normals.append(n)
        uvs.append(uv)
        colors.append(c)
        faces.append(f + vertex)
        parts.append((face, len(f), primitive.get("material", len(materials) - 1)))
        vertex, face = vertex + len(p), face + len(f)
    to_scene = lambda a: np.stack([a[:, 0], -a[:, 2], a[:, 1]], 1)     # noqa: E731 - glTF's y up to z up
    return ModelGeometry(to_scene(np.concatenate(points)), to_scene(np.concatenate(normals)), np.concatenate(faces),
                         np.concatenate(uvs), np.concatenate(colors), materials, parts)


def plan_edges(model: ModelGeometry) -> np.ndarray:
    """The edges of the model seen from above, (n, 2, 2) in its own metres: what a distance to its footprint is
    measured from. The convex outline's for a model too fine to try them all."""
    xy = model.vertices[:, :2].astype(np.float64)
    if len(model.faces) <= MOST_FACES:
        places, index = np.unique(np.round(xy, 3), axis=0, return_inverse=True)
        f = index.reshape(-1)[model.faces]
        edges = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
        edges = edges[edges[:, 0] != edges[:, 1]]
        if 0 < len(edges) <= MOST_EDGES:
            return places[edges]
    hull = outline(xy)
    return np.stack([hull, np.roll(hull, -1, axis=0)], 1)


def outline(points: np.ndarray) -> np.ndarray:
    """The convex outline of points in plan, (n, 2)."""
    from scipy.spatial import ConvexHull, QhullError
    xy = np.asarray(points, np.float64)[:, :2]
    try:
        return xy[ConvexHull(xy).vertices]
    except (QhullError, ValueError):            # All on one line.
        return np.array([xy.min(axis=0), xy.max(axis=0)])


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _nearest(points: np.ndarray, segments: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """The least distance from ``points`` (n, 2) to ``segments`` (m, 2, 2), and the point of each."""
    best = (math.inf, points[0], points[0])
    for a, b in segments if len(segments) < len(points) else [(segments[:, 0], segments[:, 1])]:
        for p in [points] if len(segments) < len(points) else points:
            d = b - a
            t = ((p - a) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-300)
            foot = a + np.clip(t, 0.0, 1.0)[:, None] * d
            gap = np.linalg.norm(p - foot, axis=1)
            k = int(np.argmin(gap))
            if gap[k] < best[0]:
                best = float(gap[k]), np.broadcast_to(p, foot.shape)[k].copy(), foot[k]
    return best


def plan_distance(edges: np.ndarray, line: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """The shortest distance in plan between ``edges`` (n, 2, 2) and the segments ``line`` (m, 2, 2), and the point
    of each that it lies between; 0 where they cross."""
    a, ab = edges[:, 0], edges[:, 1] - edges[:, 0]
    for c, d in line:
        cd = d - c
        turn = _cross(ab, cd)
        with np.errstate(divide="ignore", invalid="ignore"):
            s, t = _cross(c - a, cd) / turn, _cross(c - a, ab) / turn
        hit = np.flatnonzero((np.abs(turn) > 1e-12) & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1))
        if len(hit):
            at = a[hit[0]] + s[hit[0]] * ab[hit[0]]
            return 0.0, at, at
    one = _nearest(edges.reshape(-1, 2), line)
    gap, on_line, on_edge = _nearest(line.reshape(-1, 2), edges)
    return one if one[0] <= gap else (gap, on_edge, on_line)


class RayTarget:
    """The triangles of a model in blocks of neighbours with their bounds, so that a ray tries only a few of them."""

    def __init__(self, model: ModelGeometry) -> None:
        corners = model.vertices[model.faces].astype(np.float64)
        middle = corners.mean(axis=1)
        low = middle.min(axis=0)
        cell = ((middle - low) / max(float(np.ptp(middle, axis=0).max()), 1e-9) * 63.99).astype(np.int64)
        code = sum((cell[:, k] >> bit & 1) << (3 * bit + k) for bit in range(6) for k in range(3))
        self.corners = corners[np.argsort(code, kind="stable")]
        starts = np.arange(0, len(corners), 256)
        self.low = np.minimum.reduceat(self.corners.min(axis=1), starts) - 1e-6
        self.high = np.maximum.reduceat(self.corners.max(axis=1), starts) + 1e-6

    def hit(self, origin: np.ndarray, direction: np.ndarray) -> float | None:
        """Where a ray (in the model's own metres) first meets the model, in lengths of ``direction``."""
        with np.errstate(divide="ignore", invalid="ignore"):
            one, two = (self.low - origin) / direction, (self.high - origin) / direction
        enter, leave = np.fmin(one, two).max(axis=1), np.fmax(one, two).min(axis=1)
        blocks = np.flatnonzero((enter <= leave) & (leave > 0))
        rows = (blocks[:, None] * 256 + np.arange(256)).ravel()
        corners = self.corners[rows[rows < len(self.corners)]]
        a, e1, e2 = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        p = np.cross(direction, e2)
        det = np.einsum("ij,ij->i", e1, p)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = origin - a
            u = np.einsum("ij,ij->i", s, p) / det
            q = np.cross(s, e1)
            v = q @ direction / det
            t = np.einsum("ij,ij->i", e2, q) / det
            hit = (np.abs(det) > 1e-15) & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-9)
        return float(t[hit].min()) if hit.any() else None


@dataclass
class Item:
    """One placed model, as it stands in the scene shown."""
    placed: store.Placed
    folder: Path
    model: ModelGeometry
    edges: np.ndarray                    # plan_edges of the model
    target: RayTarget
    xyz: np.ndarray
    heading: float
    stamp: int = 0                       # when placed.json was written, as read
    changed_at: float = 0.0              # a change that is not saved yet; 0: none
    gpu: object = None
    distance: tuple | None = None        # what to_boundary found last, and for what
    hull: np.ndarray = field(init=False)         # its outline seen from above, (n, 3) in its own metres at its base

    def __post_init__(self) -> None:
        plan = outline(self.model.vertices)
        self.hull = np.c_[plan, np.zeros(len(plan))]

    def matrix(self) -> np.ndarray:
        return store.matrix(self.xyz, self.heading, self.placed.scale)

    def size(self) -> np.ndarray:
        """East, north and up of the model itself, in units of the scene."""
        return np.asarray(self.placed.size, float) * self.placed.scale


class ModelGizmo:
    """The handles of a placed model: its own surface and a cross at its base move it over the ground, three arrows
    along its sides and up, a ring turns it, the corners of its base make it larger or smaller. They keep a size on
    screen that can be grabbed, however far the model is."""

    LEAST, MOST = 70.0, 0.4              # The ring's radius: pixels, and a share of the view's shorter side.
    FLAT = 0.17                          # A ray flatter than this does not say where on the ground it points.

    def __init__(self) -> None:
        self.active: Handle | None = None
        self.hover: Handle | None = None
        self.reach = 1.0                 # The ring's radius in the scene, in the last frame.
        self._start: dict = {}

    def layout(self, item: Item, eye, ahead, tan_half: float, viewport, scale: float = 1.0) -> dict[Handle, np.ndarray]:
        """Where the handles stand in the scene."""
        size = item.size()
        radius = 1.25 * max(float(np.hypot(size[0], size[1])) / 2, 1e-9)
        pixel = 2 * max(float((item.xyz - eye) @ ahead), 1e-9) * tan_half / max(viewport.h, 1.0)
        self.reach = float(np.clip(radius, self.LEAST * scale * pixel,
                                   max(self.MOST * min(viewport.w, viewport.h), self.LEAST * scale) * pixel))
        turn = store.matrix([0, 0, 0], item.heading, 1.0)[:3, :3]
        corner = np.array([size[0], size[1], 0.0]) / 2 * self.reach / radius
        out = {Handle(MOVE): item.xyz.copy()}
        for k, along in enumerate((turn[:, 0], turn[:, 1])):
            out[Handle(AXIS, k)] = item.xyz + along * 1.4 * self.reach
        out[Handle(AXIS, 2)] = item.xyz + UP * (min(size[2], 1.2 * self.reach) + 0.5 * self.reach)
        for signs in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            out[Handle(SIZE, signs=signs)] = item.xyz + turn @ (corner * [*signs, 0])
        return out

    def ring(self, item: Item) -> np.ndarray:
        t = np.linspace(0, 2 * math.pi, 65)
        return item.xyz + self.reach * np.c_[np.cos(t), np.sin(t), 0 * t]

    def begin(self, handle: Handle, item: Item, eye, ray, at, middle, grabbed: float | None, tan_half, viewport) -> None:
        """``at``: the mouse and ``middle`` the model's base on screen; ``grabbed``: how far along the ray its surface
        is, for BODY."""
        point = item.xyz if grabbed is None else eye + ray * grabbed
        self.active = handle
        self._start = dict(xyz=item.xyz.copy(), heading=item.heading, scale=item.placed.scale, at=np.array(at, float),
                           middle=None if middle is None else np.array(middle[:2], float), height=float(point[2]),
                           pixel=2 * max(float(np.linalg.norm(point - eye)), 1e-9) * tan_half / max(viewport.h, 1.0),
                           flat=abs(float(ray[2])) < self.FLAT, vertical=False)
        self._start["anchor"] = self._anchor(eye, ray)

    def _anchor(self, eye, ray):
        s, h = self._start, self.active
        if h.kind == AXIS or s["vertical"]:
            return _line_param(eye, ray, s["xyz"], self._along())
        if h.kind == SIZE:
            return None
        return _ray_plane(eye, ray, [0.0, 0.0, s["height"]], UP)

    def _along(self) -> np.ndarray:
        if self.active.kind != AXIS or self.active.axis == 2:
            return UP
        return store.matrix([0, 0, 0], self._start["heading"], 1.0)[:3, self.active.axis]

    def drag(self, item: Item, eye, ray, at, right, *, vertical: bool, snap: bool, metres: float) -> bool:
        """Move, turn or size ``item``. ``right``: of the camera; ``metres``: in a unit of the scene."""
        s, h, moved = self._start, self.active, np.array(at, float) - self._start["at"]
        if h.kind in (MOVE, BODY) and vertical != s["vertical"]:        # Shift pressed or let go: go on from here.
            s.update(xyz=item.xyz.copy(), at=np.array(at, float), vertical=vertical)
            s["anchor"] = self._anchor(eye, ray)
            return False
        if h.kind == SIZE:
            if s["middle"] is None:
                return False
            far = float(np.linalg.norm(s["at"] - s["middle"]))
            scale = s["scale"] * max(float(np.linalg.norm(np.array(at) - s["middle"])) / max(far, 1.0), 0.01)
            if snap:
                scale = max(round(scale * metres, 1), 0.1) / metres
            item.placed.scale = float(np.clip(scale, 1e-6, 1e6))
            return True
        if h.kind == ROTATE:
            now = None if s["flat"] else _ray_plane(eye, ray, [0.0, 0.0, s["height"]], UP)
            if now is None or s["anchor"] is None:
                turned = -0.4 * moved[0]                                # Seen from the side: the near edge follows.
            else:
                (x0, y0), (x1, y1) = (s["anchor"] - s["xyz"])[:2], (now - s["xyz"])[:2]
                turned = math.degrees(math.atan2(y0, x0) - math.atan2(y1, x1))
            heading = s["heading"] + turned
            item.heading = (round(heading / 15.0) * 15.0 if snap else heading) % 360.0
            return True
        if h.kind == AXIS or vertical:
            now, along = _line_param(eye, ray, s["xyz"], self._along()), self._along()
            if now is None or s["anchor"] is None:
                return False
            item.xyz = s["xyz"] + along * (now - s["anchor"])
            return True
        now = None if s["flat"] else _ray_plane(eye, ray, [0.0, 0.0, s["height"]], UP)
        if now is None or s["anchor"] is None:       # From eye height: sideways, and away with the mouse going up.
            ahead = np.cross(UP, right)
            by = (right * moved[0] - 3 * ahead / max(np.linalg.norm(ahead), 1e-9) * moved[1]) * s["pixel"]
        else:
            by = now - s["anchor"]
        item.xyz = np.array([*(s["xyz"] + by)[:2], item.xyz[2]])
        return True

    def end(self) -> None:
        self.active = None


class PlacedModels:
    """The placed models of the chunk shown. ``frame`` is the "frame" of the alignment's survey.json. Bringing in a
    file and removing a model are the program's around the viewer: it gives ``add``, ``remove`` and ``read_as``."""

    def __init__(self, workspace, chunk_folder: Path, frame: dict, alignment: str) -> None:
        self.ws, self.chunk_folder = workspace, Path(chunk_folder)
        self.frame, self.alignment = dict(frame or {}), alignment
        self.items: list[Item] = []
        self.selected = ""               # its id
        self.edit = True                 # show the handles
        self.on_ground = True            # after a move over the ground, set it down on it
        self.gizmo = ModelGizmo()
        self._before: tuple | None = None        # where the model in hand stood
        self._undo: list[tuple] = []
        self._ground: tuple | None = None        # the points around the last ground_under
        self.adding = ""                 # what is being brought in
        self.elsewhere = 0               # models that stand in another alignment's units
        self._bad: dict[str, int] = {}   # what could not be read, not to try it again until it changes
        self.refresh()

    # ---- files ----

    def refresh(self) -> None:
        """Take over what other programs changed on disk, and save what changed here."""
        self.save()
        held = {item.placed.id: item for item in self.items}
        found, elsewhere, new = [], 0, False
        for placed in store.list_placed(self.chunk_folder):
            folder = store.folder_of(self.chunk_folder, placed.id)
            stamp = (folder / store.FILE).stat().st_mtime_ns
            item = held.get(placed.id)
            if item is not None and (item.changed_at or item.stamp == stamp):
                found.append(item)
                continue
            place = store.in_scene(placed, self.frame, self.alignment)
            if place is None:
                elsewhere += 1
                continue
            if item is not None and (item.placed.units, item.placed.up) == (placed.units, placed.up):
                item.placed, (item.xyz, item.heading), item.stamp = placed, place, stamp
                found.append(item)
                new = True
                continue
            if self._bad.get(placed.id) == stamp:
                continue
            try:
                model = read_model(folder / store.GLB)
                found.append(Item(placed, folder, model, plan_edges(model), RayTarget(model), *place, stamp=stamp))
                new = True
            except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
                self._bad[placed.id] = stamp
                self.ws._notify(f"{placed.name} cannot be shown: {error}")
        if new or len(found) != len(self.items):
            self.items = found
            if self.item is None and found:
                self.selected = found[-1].placed.id
            self.ws.revision += 1
            self.ws._invalidate()
        self.elsewhere = elsewhere

    def save(self, wait: float = 0.0) -> None:
        """Write the changes that are at least ``wait`` seconds old."""
        for item in list(self.items):
            at = item.changed_at
            if not at or time.monotonic() - at < wait or (item is self.item and self.gizmo.active is not None):
                continue
            p = item.placed
            try:
                saved = store.change(item.folder, name=p.name, scale=p.scale, visible=p.visible,
                                     heading_deg=item.heading,
                                     **store.from_scene(item.xyz, self.frame, self.alignment))
                item.stamp = (item.folder / store.FILE).stat().st_mtime_ns
                item.placed.name = saved.name
            except (OSError, ValueError) as error:
                self.ws._notify(f"{p.name} could not be saved: {error}")
            if item.changed_at == at:    # Not moved again meanwhile.
                item.changed_at = 0.0

    def remember(self, item: Item, was: tuple | None = None) -> None:
        """Keep where a model stands, or stood, for :meth:`undo`: before it is changed."""
        self._undo = [*self._undo, was or self._state(item)][-UNDOS:]

    @staticmethod
    def _state(item: Item) -> tuple:
        return item.placed.id, tuple(item.xyz), item.heading, item.placed.scale

    def _restore(self, was: tuple) -> bool:
        item = next((i for i in self.items if i.placed.id == was[0]), None)
        if item is None or self._state(item) == was:
            return False
        item.xyz, item.heading, item.placed.scale = np.array(was[1]), was[2], was[3]
        self.selected = was[0]
        self.changed(item)
        return True

    def undo(self) -> bool:
        """Take back the last move, turn or resize."""
        while self._undo:
            if self._restore(self._undo.pop()):
                return True
        return False

    def changed(self, item: Item) -> None:
        item.changed_at = time.monotonic()
        self.ws.revision += 1
        self.ws._invalidate()

    # ---- the list ----

    def add(self) -> None:
        """Ask for a file and place it."""

    def remove(self, item: Item) -> None:
        """Take a model out of the project."""

    def read_as(self, item: Item, units: str = "", up: str = "") -> None:
        """Correct the unit or the up axis of the model's file."""

    @property
    def item(self) -> Item | None:
        return next((i for i in self.items if i.placed.id == self.selected), None)

    def shown(self) -> list[Item]:
        return [i for i in self.items if i.placed.visible]

    # ---- placing ----

    def world(self, item: Item) -> list[float]:
        """The middle of its base as it is saved: easting, northing and height where the photos had GPS."""
        return store.from_scene(item.xyz, self.frame, self.alignment)["position"]

    def move_to(self, item: Item, xyz) -> None:
        item.xyz = np.asarray(xyz, np.float64).copy()
        self.changed(item)

    def fly_to(self, item: Item) -> None:
        """Look at the model from the present direction, near enough to fill a good part of the view."""
        size = item.size()
        self.ws.fly_to_point(item.xyz + [0.0, 0.0, size[2] / 2], keep_height=False,
                             distance=3.0 * float(np.linalg.norm(size)))

    def ground_under(self, item: Item) -> float | None:
        """The middle height of the surface under the model: the median of the splats in each part of its outline, and
        then of the parts, so that a bush with many splats does not count for more than its place."""
        points = self.ws.points()
        if points is None:
            return None
        hull = outline(item.hull @ item.matrix()[:3, :3].T) + item.xyz[:2]
        low, high = hull.min(axis=0), hull.max(axis=0)
        held = self._ground
        if held is None or held[0] is not points or (low < held[1]).any() or (high > held[2]).any():
            wide = 2 * (high - low).max()        # While it is dragged, the next places are near.
            some = points[((points[:, :2] >= low - wide) & (points[:, :2] <= high + wide)).all(axis=1)]
            held = self._ground = points, low - wide, high + wide, some
        points = held[3]
        near = points[((points[:, :2] >= low) & (points[:, :2] <= high)).all(axis=1)].astype(np.float64)
        near = near[M._inside_polygon(near[:, 0], near[:, 1], hull[:, 0], hull[:, 1])]
        if len(near) < 10:
            return None
        cell = np.minimum(((near[:, :2] - low) / np.maximum(high - low, 1e-9) * 8).astype(int), 7) @ [8, 1]
        return float(np.median([np.median(near[cell == c, 2]) for c in np.unique(cell)]))

    def drop(self, item: Item) -> bool:
        height = self.ground_under(item)
        if height is None:
            return False
        self.move_to(item, [item.xyz[0], item.xyz[1], height])
        return True

    # ---- with the mouse ----

    def _view(self, px, py, viewport) -> tuple:
        cam = self.ws.rig.cam
        return (np.asarray(cam.eye, np.float64), np.asarray(self.ws.rig.ray(px, py, viewport), np.float64),
                math.tan(math.radians(self.ws.rig.fovy) / 2))

    def handles(self, viewport, scale: float = 1.0) -> list[tuple[Handle, tuple[float, float] | None]]:
        """The handles of the chosen model and where they are on screen."""
        item = self.item
        if not self.edit or item is None or not item.placed.visible:
            return []
        cam, project = self.ws.rig.cam, self.ws.projector(viewport)
        places = self.gizmo.layout(item, np.asarray(cam.eye, np.float64), np.asarray(cam.forward, np.float64),
                                   math.tan(math.radians(self.ws.rig.fovy) / 2), viewport, scale)
        middle, out = project(item.xyz), []
        for handle, place in places.items():
            at = project(place)
            if at is not None and middle is not None and handle.kind == AXIS and \
                    math.dist(at[:2], middle[:2]) < 20 * scale:
                at = None                        # It points at the camera: it lies on the cross and pulls badly.
            out.append((handle, None if at is None else at[:2]))
        return out

    def under(self, px: float, py: float, viewport, radius: float) -> Handle | None:
        """The handle at a place of the view: a knob, else the ring, else the chosen model itself."""
        item, scale = self.item, radius / 14.0
        found = [(math.dist(at, (px, py)), h) for h, at in self.handles(viewport, scale) if at is not None]
        near = min(found, key=lambda f: f[0], default=(math.inf, None))
        if near[0] <= radius:
            return near[1]
        if not found:
            return None
        project = self.ws.projector(viewport)
        ring = [project(p) for p in self.gizmo.ring(item)]
        lines = np.array([(a[:2], b[:2]) for a, b in zip(ring, ring[1:]) if a is not None and b is not None])
        if len(lines) and _nearest(np.array([[px, py]], float), lines)[0] <= 0.6 * radius:
            return Handle(ROTATE)
        # The model itself, unless a click is for a tool.
        ws = self.ws
        if ws.measures.tool or ws.inspect or ws.path.picking:
            return None
        eye, ray, _ = self._view(px, py, viewport)
        return Handle(BODY) if self._hit(item, eye, ray) is not None else None

    @staticmethod
    def _hit(item: Item, eye, direction) -> float | None:
        back = np.linalg.inv(item.matrix())
        return item.target.hit(back[:3, :3] @ eye + back[:3, 3], back[:3, :3] @ direction)

    def press(self, px: float, py: float, viewport, radius: float) -> bool:
        handle, item = self.under(px, py, viewport, radius), self.item
        if handle is None:
            return False
        self.ws.rig.leave()
        eye, ray, tan_half = self._view(px, py, viewport)
        self._before = self._state(item)
        self.gizmo.begin(handle, item, eye, ray, (px, py), self.ws.projector(viewport)(item.xyz),
                         self._hit(item, eye, ray) if handle.kind == BODY else None, tan_half, viewport)
        return True

    def drag(self, px: float, py: float, viewport, *, vertical: bool, snap: bool) -> None:
        item, handle = self.item, self.gizmo.active
        if item is None or handle is None:
            return
        eye, ray, _ = self._view(px, py, viewport)
        right = np.asarray(self.ws.rig.cam.right, np.float64)
        if not self.gizmo.drag(item, eye, ray, (px, py), right, vertical=vertical, snap=snap, metres=self.ws.scale()):
            return
        if vertical and handle.kind in (MOVE, BODY) or handle == Handle(AXIS, 2):
            self.on_ground = False               # Its height is the user's now.
        elif self.on_ground and handle.kind != ROTATE:
            height = self.ground_under(item)
            if height is not None:
                item.xyz[2] = height
        self.changed(item)

    def release(self) -> None:
        active, item, was = self.gizmo.active, self.item, self._before
        self.gizmo.end()
        if active is None or item is None or was is None or self._state(item) == was:
            return
        if self.on_ground and active.kind == ROTATE:
            self.drop(item)
        self.remember(item, was)
        self.changed(item)

    def cancel(self) -> bool:
        """Let go of the model where it was. False: none is in hand."""
        if self.gizmo.active is None:
            return False
        self.gizmo.end()
        if self._before is not None:
            self._restore(self._before)
        return True

    def click(self, px: float, py: float, viewport) -> bool:
        """Choose the model at a place of the view and show its handles; beside the models, put the handles away."""
        eye, ray, _ = self._view(px, py, viewport)
        hits = [(t, item) for item in self.shown() if (t := self._hit(item, eye, ray)) is not None]
        if not hits:
            self.edit = False
            return False
        self.selected, self.edit = min(hits, key=lambda h: h[0])[1].placed.id, True
        return True

    def pick(self, eye, direction) -> float | None:
        """The distance along a ray to the first placed model."""
        best = None
        for item in self.shown():
            t = self._hit(item, eye, direction)
            if t is not None and (best is None or t < best):
                best = t
        return best

    # ---- the distance to a boundary ----

    def boundary(self) -> M.Measurement | None:
        """The drawn line or area the distances are measured to; saved with the measurements."""
        return next((m for m in self.ws.measures.items if m.extra.get("boundary") and m.kind in BOUNDARIES), None)

    def set_boundary(self, chosen: M.Measurement | None) -> None:
        limit = self.limit
        for m in self.ws.measures.items:
            m.extra.pop("boundary", None)
        if chosen is not None:
            chosen.extra["boundary"] = True
            chosen.extra.setdefault("limit", limit)
        self.ws.measures._touch()

    @property
    def limit(self) -> float:
        """The least distance to the boundary that is wanted, in the unit of the measurements."""
        m = self.boundary()
        return float(m.extra.get("limit", LIMIT)) if m else LIMIT

    @limit.setter
    def limit(self, value: float) -> None:
        m = self.boundary()
        if m is not None:
            m.extra["limit"] = float(value)
            self.ws.measures._touch()

    def to_boundary(self, item: Item) -> tuple[float, np.ndarray, np.ndarray] | None:
        """The shortest horizontal distance from the model's outline to the boundary, in units of the scene, and the
        points it lies between: on the model at its base, on the boundary at the boundary's height."""
        m = self.boundary()
        if m is None or len(m.points) < 2:
            return None
        key = (*item.xyz, item.heading, item.placed.scale, m.kind, tuple(map(tuple, m.points)))
        if item.distance is None or item.distance[0] != key:
            item.distance = key, self._measure(item, m)
        return item.distance[1]

    @staticmethod
    def _measure(item: Item, m: M.Measurement) -> tuple[float, np.ndarray, np.ndarray]:
        points = m.array()
        ends = np.roll(points, -1, axis=0) if m.kind == M.AREA else points[1:]
        starts = points if m.kind == M.AREA else points[:-1]
        matrix = item.matrix()
        edges = item.edges @ matrix[:2, :2].T + matrix[:2, 3]
        gap, on_model, on_line = plan_distance(edges, np.stack([starts[:, :2], ends[:, :2]], 1))
        d = ends[:, :2] - starts[:, :2]
        t = np.clip(((on_line - starts[:, :2]) * d).sum(1) / np.maximum((d * d).sum(1), 1e-300), 0, 1)
        k = int(np.argmin(np.linalg.norm(starts[:, :2] + t[:, None] * d - on_line, axis=1)))
        height = starts[k, 2] + t[k] * (ends[k, 2] - starts[k, 2])
        return gap, np.array([*on_model, item.xyz[2]]), np.array([*on_line, height])
