"""Readers of 3D model files (#160): glTF and GLB, COLLADA (DAE), OBJ with MTL, STL, PLY, 3MF and OFF. Each takes
the :class:`engine.mesh.models.Files` of a model and gives the :class:`engine.mesh.models.Model` in them, in the file's
own units and axes. A damaged file may raise anything that :func:`engine.mesh.models.read` turns into a clear error.

Written here rather than taken from a library: Assimp has no Python 3.11 packages, and the pure Python ones drop or
bend parts of valid files without a word (triangle fans, quantized coordinates, hollow polygons)."""
from __future__ import annotations

import base64
import binascii
import io
import json
import posixpath
import re
import zipfile
from urllib.parse import unquote_to_bytes
from xml.etree import ElementTree

import numpy as np

from engine.mesh.models import (MAX_BYTES, UNITS, Files, Material, Model, Part, check_triangles, embedded, linear,
                                moved, paint, picture, triangulate, unit_name)

MAX_NODES = 200_000
TOO_LARGE = f"it holds more than {MAX_BYTES // 1_000_000} MB: export it with less detail or smaller textures"


# glTF 2.0

COMPONENTS = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
# What a file may insist on. Of these, what changes only the shine of a surface is left out.
KNOWN = {"KHR_mesh_quantization", "KHR_texture_transform", "KHR_lights_punctual", "EXT_texture_webp"}


def read_gltf(files: Files) -> Model:
    data = files.main()
    binary = None
    if data[:4] == b"glTF":
        if int.from_bytes(data[4:8], "little") != 2:
            raise ValueError("it is glTF 1: export it as glTF 2")
        at, chunks = 12, {}
        while at + 8 <= len(data):
            size = int.from_bytes(data[at:at + 4], "little")
            chunks.setdefault(data[at + 4:at + 8], data[at + 8:at + 8 + size])
            at += 8 + size
        data, binary = chunks[b"JSON"], chunks.get(b"BIN\0")
    return _Gltf(files, json.loads(data.decode("utf-8-sig")), binary).model()


class _Gltf:
    def __init__(self, files: Files, tree: dict, binary: bytes | None) -> None:
        self.files, self.tree, self.binary = files, tree, binary
        self.out = Model(units="m", up="y")
        if not str(tree["asset"]["version"]).startswith("2"):
            raise ValueError("it is not glTF 2: export it as glTF 2")
        for name in tree.get("extensionsRequired", []):
            if name not in KNOWN and not name.startswith("KHR_materials_"):
                raise ValueError(f"it needs {name}, which Aertak cannot read: export it without compression")
        self.buffers = [self._uri(b, "buffer") if b.get("uri") or k or binary is None else binary
                        for k, b in enumerate(tree.get("buffers", []))]
        self.materials: dict = {}

    def _uri(self, entry: dict, what: str) -> bytes:
        uri = entry["uri"]
        if uri.startswith("data:"):
            head, _, body = uri.partition(",")
            try:
                return base64.b64decode(unquote_to_bytes(body)) if head.endswith(";base64") else unquote_to_bytes(body)
            except binascii.Error as error:
                raise ValueError(f"a {what} in it is damaged") from error
        data = self.files.named(uri)
        if data is None:
            raise ValueError(f"the file {uri[-80:]} that belongs to it is missing: put it in the same folder, "
                             "or export the model as GLB, which is one file")
        return data

    def _view(self, index: int) -> memoryview:
        view = self.tree["bufferViews"][index]
        start = view.get("byteOffset", 0)
        data = memoryview(self.buffers[view["buffer"]])[start:start + view["byteLength"]]
        if start < 0 or len(data) != view["byteLength"]:
            raise ValueError("it is cut short")
        return data

    def array(self, index: int) -> np.ndarray:
        """An accessor's rows; normalized integers as 0 to 1 (or -1 to 1)."""
        a = self.tree["accessors"][index]
        kind, width, count = np.dtype(COMPONENTS[a["componentType"]]), WIDTHS[a["type"]], int(a["count"])
        if not 0 <= count <= MAX_BYTES // 4:
            raise ValueError(TOO_LARGE)

        def rows(view: int, offset: int, kind: np.dtype, width: int, count: int) -> np.ndarray:
            data, size = self._view(view), kind.itemsize * width
            step = self.tree["bufferViews"][view].get("byteStride") or size
            if offset < 0 or step < size or (count and offset + step * (count - 1) + size > len(data)):
                raise ValueError("it is cut short")
            raw = np.ndarray((count, size), np.uint8, data, offset, (step, 1))
            return np.ascontiguousarray(raw).view(kind).reshape(count, width)
        if "bufferView" in a:
            out = rows(a["bufferView"], a.get("byteOffset", 0), kind, width, count)
        else:
            check_triangles(count // 6)
            out = np.zeros((count, width), kind)
        if "sparse" in a:
            some, where, values = a["sparse"]["count"], a["sparse"]["indices"], a["sparse"]["values"]
            at = rows(where["bufferView"], where.get("byteOffset", 0), np.dtype(COMPONENTS[where["componentType"]]), 1,
                      some).ravel()
            out = out.copy()
            out[at] = rows(values["bufferView"], values.get("byteOffset", 0), kind, width, some)
        if a.get("normalized") and kind.kind in "iu":
            out = np.maximum(out / np.iinfo(kind).max, -1.0)
        return out

    def model(self) -> Model:
        tree, nodes = self.tree, self.tree.get("nodes", [])
        if tree.get("scenes"):
            roots = tree["scenes"][tree.get("scene", 0)].get("nodes", [])
        else:
            children = {c for n in nodes for c in n.get("children", [])}
            roots = [k for k in range(len(nodes)) if k not in children]
        todo, seen = [(k, np.eye(4)) for k in roots], 0
        while todo:
            index, above = todo.pop()
            node, seen = nodes[index], seen + 1
            if seen > MAX_NODES:
                raise ValueError("it has too many parts, or parts that hold themselves")
            here = above @ _placing(node)
            todo += [(k, here) for k in node.get("children", [])]
            if "mesh" in node:
                for primitive in tree["meshes"][node["mesh"]]["primitives"]:
                    part = self._part(primitive)
                    if part is not None:
                        self.out.add(moved(part, here))
        return self.out

    def _part(self, primitive: dict) -> Part | None:
        mode, at = primitive.get("mode", 4), primitive["attributes"]
        if mode not in (4, 5, 6) or "POSITION" not in at:      # Points and lines.
            return None
        points = self.array(at["POSITION"]).astype(np.float64)
        rows = (self.array(primitive["indices"]).ravel().astype(np.int64) if "indices" in primitive
                else np.arange(len(points)))
        if mode == 4:
            rows = rows[:len(rows) // 3 * 3]
        else:
            k = np.arange(max(len(rows) - 2, 0))
            rows = rows[(np.c_[k, k + 1 + k % 2, k + 2 - k % 2] if mode == 5
                         else np.c_[np.zeros_like(k), k + 1, k + 2]).ravel()]
        check_triangles(len(rows) // 3)
        material, texcoord, turn = self._material(primitive.get("material"))
        uv = colors = normals = None
        if material.texture and f"TEXCOORD_{texcoord}" in at:
            uv = self.array(at[f"TEXCOORD_{texcoord}"]).astype(np.float64)[rows]
            if turn is not None:
                uv = np.c_[uv, np.ones(len(uv))] @ turn.T
        if "COLOR_0" in at:
            colors = self.array(at["COLOR_0"]).astype(np.float64)[rows]
            colors = np.c_[colors[:, :3], colors[:, 3] if colors.shape[1] == 4 else np.ones(len(colors))]
        if "NORMAL" in at:
            normals = self.array(at["NORMAL"]).astype(np.float64)[rows]
        return Part(points[rows], material, normals, uv, colors)

    def _material(self, index: int | None) -> tuple[Material, int, np.ndarray | None]:
        """A material, the set of texture coordinates it uses, and how they are moved."""
        if index is None:
            return Material((1.0, 1.0, 1.0, 1.0)), 0, None
        if index not in self.materials:
            m = self.tree["materials"][index]
            looks = m.get("pbrMetallicRoughness", {})
            color, where = looks.get("baseColorFactor"), looks.get("baseColorTexture")
            older = m.get("extensions", {}).get("KHR_materials_pbrSpecularGlossiness")
            if older:
                color, where = older.get("diffuseFactor", color), older.get("diffuseTexture", where)
            color = tuple(float(np.clip(v, 0.0, 1.0)) for v in (color or (1.0, 1.0, 1.0, 1.0)))
            if len(color) != 4:
                raise ValueError("a colour in it is damaged")
            out, texcoord, turn = Material(color, alpha=m.get("alphaMode", "OPAQUE"),
                                           cutoff=float(m.get("alphaCutoff", 0.5))), 0, None
            if out.alpha not in ("OPAQUE", "MASK", "BLEND"):
                out.alpha = "OPAQUE"
            found = self._texture(where["index"]) if where else None
            if found:
                out.texture, out.wrap = found
                moving = where.get("extensions", {}).get("KHR_texture_transform", {})
                texcoord = int(moving.get("texCoord", where.get("texCoord", 0)))
                if moving:
                    (u, v), (su, sv) = moving.get("offset", (0, 0)), moving.get("scale", (1, 1))
                    c, s = np.cos(moving.get("rotation", 0.0)), np.sin(moving.get("rotation", 0.0))
                    turn = np.array([[c * su, s * sv, u], [-s * su, c * sv, v]], np.float64)
            self.materials[index] = out, texcoord, turn
        return self.materials[index]

    def _texture(self, index: int) -> tuple[bytes, tuple[int, int]] | None:
        texture = self.tree["textures"][index]
        source = texture.get("extensions", {}).get("EXT_texture_webp", {}).get("source", texture.get("source"))
        if source is None:
            self.out.problem("a texture has a format that Aertak cannot read, so the model is shown without it")
            return None
        entry = self.tree["images"][source]
        if "bufferView" in entry:
            found = embedded(self.out, bytes(self._view(entry["bufferView"])), str(entry.get("name", "")))
        elif entry["uri"].startswith("data:"):
            found = embedded(self.out, self._uri(entry, "texture"), str(entry.get("name", "")))
        else:
            found = picture(self.files, self.out, entry["uri"])
        sampler = self.tree["samplers"][texture["sampler"]] if "sampler" in texture else {}
        wrap = tuple(w if w in (33071, 33648) else 10497 for w in (sampler.get("wrapS"), sampler.get("wrapT")))
        return (found[0], wrap) if found else None


def _placing(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], np.float64).reshape(4, 4).T
    x, y, z, w = np.array(node.get("rotation", (0, 0, 0, 1)), np.float64)
    turn = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    out = np.eye(4)
    out[:3, :3] = turn * np.array(node.get("scale", (1, 1, 1)), np.float64)
    out[:3, 3] = node.get("translation", (0, 0, 0))
    return out


# OBJ and its MTL

def read_obj(files: Files) -> Model:
    out = Model(likely_up="y")
    text = files.main().decode("utf-8", "replace")
    head = "\n".join(line for line in text[:4000].splitlines() if line.lstrip().startswith("#")).lower()
    said = re.search(r"units?\s*[:=]\s*([a-z]+)", head)     # As SketchUp and some others write in a comment.
    if said:
        words = {"meters": "m", "metres": "m", "meter": "m", "metre": "m", "centimeters": "cm", "centimetres": "cm",
                 "millimeters": "mm", "millimetres": "mm", "inches": "in", "feet": "ft", **{u: u for u in UNITS}}
        out.units = words.get(said[1], "")
    if "z up" in head or "z-up" in head:
        out.up = "z"
    elif "freecad" in head:
        out.likely_up = "z"
    points, shades, uvs, normals = [], [], [], []
    lists = {"v": points, "vt": uvs, "vn": normals}
    materials: dict[str, Material] = {}
    groups: dict[str, tuple[list, list]] = {}      # By material: the corners, and how many each face has.
    group, count = groups.setdefault("", ([], [])), 0
    for line in text.replace("\\\r\n", " ").replace("\\\n", " ").splitlines():
        key, _, rest = line.strip().partition(" ")
        if key in lists:
            values = [float(v) for v in rest.split()]
            if key == "v":
                shades.append(values[3:6] if len(values) >= 6 else None)
                values = values[:3]
            elif key == "vt":
                values = (values + [0.0])[:2]
            if len(values) != (2 if key == "vt" else 3):
                raise ValueError(f"the line {line.strip()[:60]!r} has too few numbers")
            lists[key].append(values)
        elif key == "f":
            corners = []
            for corner in rest.split():
                v, t, n, *_ = (*corner.split("/"), "", "")
                v, t, n = int(v), int(t or 0), int(n or 0)
                corners.append((v - 1 if v > 0 else len(points) + v, t - 1 if t > 0 else len(uvs) + t if t else -1,
                                n - 1 if n > 0 else len(normals) + n if n else -1))
            if len(corners) >= 3:
                group[0].extend(corners)
                group[1].append(len(corners))
                count += len(corners) - 2
                check_triangles(count)
        elif key == "usemtl":
            group = groups.setdefault(rest.strip(), ([], []))
        elif key == "mtllib":
            data = files.named(rest)
            for name in [rest] if data is not None else rest.split():
                data = files.named(name) if data is None else data
                if data is None:
                    out.problem(f"{rest.strip()[-80:]} is not next to the model, so its colours are missing")
                    break
                materials.update(_mtl(files, out, data.decode("utf-8", "replace")))
                data = None
    for name, (corners, sizes) in groups.items():
        if not sizes:
            continue
        corners = np.array(corners, np.int64)
        if corners.min() < -1 or corners[:, 0].min() < 0:
            raise ValueError("a face names a point that is not there")
        xyz = np.array(points, np.float64)[corners[:, 0]]
        rows = triangulate(xyz, np.array(sizes))
        v, t, n = corners[rows].T
        colors = None
        if any(shades) and all(shades[k] is not None for k in np.unique(v)):
            rgb = np.array([s or (1.0, 1.0, 1.0) for s in shades])[v]
            colors = np.c_[linear(rgb if rgb.max() <= 1.0 else rgb / 255.0), np.ones(len(v))]
        material = materials.get(name) or (Material((1.0, 1.0, 1.0, 1.0)) if colors is not None else Material())
        uv = np.array(uvs, np.float64)[t] * [1.0, -1.0] + [0.0, 1.0] if len(t) and t.min() >= 0 else None
        out.add(Part(xyz[rows], material, np.array(normals, np.float64)[n] if n.min() >= 0 else None, uv, colors))
    return out


def _mtl(files: Files, out: Model, text: str) -> dict[str, Material]:
    found, now = {}, None
    for line in text.splitlines():
        key, _, rest = line.strip().partition(" ")
        rest = rest.strip()
        if key == "newmtl":
            now = found.setdefault(rest, {})
        elif now is not None and key in ("Kd", "d", "Tr", "map_Kd", "map_d"):
            now[key] = rest
    materials = {}
    for name, m in found.items():
        texture = None
        if m.get("map_Kd"):
            # The options come before the name, and the name may have spaces in it.
            file = re.sub(r"^(-(blendu|blendv|cc|clamp|texres|bm|boost|imfchan|type)\s+\S+\s+|-mm\s+\S+\s+\S+\s+"
                          r"|-[ost](\s+-?[\d.]+(e-?\d+)?){1,3}\s+)*", "", m["map_Kd"])
            texture = picture(files, out, file)
        rgb = [float(v) for v in re.findall(r"-?[\d.]+(?:e[-+]?\d+)?", m.get("Kd", "0.8 0.8 0.8"), re.I)]
        alpha = float(m["d"].split()[-1]) if "d" in m else 1.0 - float(m["Tr"].split()[-1]) if "Tr" in m else 1.0
        materials[name] = paint((rgb * 3)[:3], alpha, texture, text.partition("newmtl")[0])
    return materials


# STL, PLY and OFF

def read_stl(files: Files) -> Model:
    data, out = files.main(), Model()
    count = int.from_bytes(data[80:84], "little")
    if len(data) >= 84 and (len(data) == 84 + 50 * count or not data.lstrip()[:5].lower() == b"solid"):
        if len(data) < 84 + 50 * count:
            raise ValueError("it is cut short")
        check_triangles(count)
        rows = np.frombuffer(data, [("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")], count, 84)
        points = rows["v"].reshape(-1, 3).astype(np.float64)
    else:
        found = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data)
        check_triangles(len(found) // 3)
        points = np.array(found[:len(found) // 3 * 3], dtype="S32").astype(np.float64).reshape(-1, 3)
    out.add(Part(points, Material()))       # Its normals are those of the triangles.
    return out


def read_ply(files: Files) -> Model:
    from plyfile import PlyData, PlyParseError
    data, out = files.main(), Model()
    head = data[:data.find(b"end_header")].decode("latin-1")
    for size in re.findall(r"^element\s+\S+\s+(\d+)", head, re.M):
        if int(size) > len(data):
            raise ValueError("it is cut short")
    try:
        ply = PlyData.read(io.BytesIO(data))
    except PlyParseError as error:
        raise ValueError(f"it is damaged: {error}") from error
    names = [e.name for e in ply.elements]
    if "face" not in names or not len(ply["face"].data):
        raise ValueError("it has points but no faces. Aertak imports surfaces here, not point clouds or splats")
    v, f = ply["vertex"].data, ply["face"].data
    corners = f["vertex_indices" if "vertex_indices" in f.dtype.names else "vertex_index"]
    sizes = np.array([len(c) for c in corners])
    corners = np.concatenate(list(corners)).astype(np.int64)
    if corners.min() < 0:
        raise ValueError("a face names a point that is not there")
    xyz = np.c_[v["x"], v["y"], v["z"]].astype(np.float64)[corners]
    rows = triangulate(xyz, sizes)
    corners, has = corners[rows], v.dtype.names
    uv = colors = normals = texture = None
    if "nx" in has:
        normals = np.c_[v["nx"], v["ny"], v["nz"]].astype(np.float64)[corners]
    pair = next(((a, b) for a, b in (("s", "t"), ("u", "v"), ("texture_u", "texture_v")) if a in has and b in has), None)
    named = re.search(r"^comment\s+TextureFile\s+(.+)$", head, re.M | re.I)
    if pair and named:
        uv = np.c_[v[pair[0]], 1.0 - v[pair[1]]].astype(np.float64)[corners]
        texture = picture(files, out, named[1])
    if "red" in has and not texture:
        rgb = np.c_[v["red"], v["green"], v["blue"]]
        colors = np.c_[linear(rgb / 255.0 if rgb.dtype.kind in "iu" else rgb), np.ones(len(v))][corners]
    material = paint((1, 1, 1), 1.0, texture) if texture or colors is not None else Material()
    out.add(Part(xyz[rows], material, normals, uv, colors))
    return out


def read_off(files: Files) -> Model:
    text = re.sub(r"#.*", "", files.main().decode("latin-1"))
    kind, *_ = text.split(None, 1)
    if not re.fullmatch(r"C?OFF", kind):
        raise ValueError("it is a kind of OFF file that Aertak cannot read")
    lines = [line.split() for line in text.strip()[len(kind):].splitlines() if line.strip()]
    points, faces = int(lines[0][0]), int(lines[0][1])
    rows = lines[1:1 + points + faces]
    if len(rows) != points + faces or points < 0 or faces < 0:
        raise ValueError("it is cut short")
    corners, sizes = [], []
    for row in rows[points:]:
        n = int(row[0])
        if n >= 3:
            corners += [int(k) for k in row[1:1 + n]]
            sizes.append(n)
    if len(corners) != sum(sizes) or min(corners, default=0) < 0:
        raise ValueError("a face names a point that is not there")
    out = Model()
    if sizes:
        xyz = np.array([row[:3] for row in rows[:points]], np.float64)[np.array(corners)]
        out.add(Part(xyz[triangulate(xyz, np.array(sizes))], Material()))
    return out


# COLLADA

def _xml(data: bytes) -> ElementTree.Element:
    """An XML file's elements without their namespaces. It never fetches what the file refers to."""
    root = ElementTree.fromstring(data)
    for element in root.iter():
        if isinstance(element.tag, str):
            element.tag = element.tag.rsplit("}", 1)[-1]
    return root


def _numbers(element, kind=np.float64) -> np.ndarray:
    return np.array((element.text or "").split() if element is not None else [], kind)


def read_dae(files: Files) -> Model:
    return _Dae(files).model()


class _Dae:
    def __init__(self, files: Files) -> None:
        self.files, self.root = files, _xml(files.main())
        if self.root.tag != "COLLADA":
            raise ValueError("it is not a COLLADA file")
        unit, up = self.root.find("asset/unit"), (self.root.findtext("asset/up_axis") or "Y_UP").strip()
        self.out = Model(units=unit_name(float(unit.get("meter", 1.0))) if unit is not None else "m",
                         up="z" if up == "Z_UP" else "y")
        self.sideways = up == "X_UP"
        self.program = self.root.findtext("asset/contributor/authoring_tool") or ""
        self.ids = {e.get("id"): e for e in self.root.iter() if e.get("id")}
        self.materials: dict[str, Material] = {}
        self.sources: dict[str, np.ndarray] = {}
        self.seen = 0

    def _at(self, url: str | None):
        return self.ids.get((url or "").lstrip("#"))

    def model(self) -> Model:
        scene = self.root.find("scene/instance_visual_scene")
        scene = self._at(scene.get("url")) if scene is not None else self.root.find(".//visual_scene")
        start = np.eye(4)
        if self.sideways:                   # X up: brought to y up.
            start[:2, :2] = [[0.0, -1.0], [1.0, 0.0]]
        for node in scene.findall("node") if scene is not None else ():
            self._node(node, start, 0)
        return self.out

    def _node(self, node, above: np.ndarray, depth: int) -> None:
        self.seen += 1
        if self.seen > MAX_NODES or depth > 200:
            raise ValueError("it has too many parts, or parts that hold themselves")
        here = above
        for e in node:
            if e.tag == "matrix":
                here = here @ _numbers(e).reshape(4, 4)
            elif e.tag in ("translate", "scale"):
                step = np.eye(4)
                step[:3, 3 if e.tag == "translate" else slice(3)] = (
                    _numbers(e) if e.tag == "translate" else np.diag(_numbers(e)))
                here = here @ step
            elif e.tag == "rotate":
                here = here @ _turn(*_numbers(e))
        for e in node:
            if e.tag == "node":
                self._node(e, here, depth + 1)
            elif e.tag == "instance_node" and self._at(e.get("url")) is not None:
                self._node(self._at(e.get("url")), here, depth + 1)
            elif e.tag in ("instance_geometry", "instance_controller"):
                shape = self._at(e.get("url"))
                if shape is not None and shape.tag == "controller":     # A body with bones, as it was modelled.
                    skin = shape.find("skin")
                    shape = self._at(skin.get("source")) if skin is not None else None
                if shape is not None and shape.find("mesh") is not None:
                    paints = {m.get("symbol"): m.get("target") for m in e.iter("instance_material")}
                    for part in self._parts(shape.find("mesh"), paints):
                        self.out.add(moved(part, here))

    def _source(self, url: str) -> np.ndarray:
        if url not in self.sources:
            source = self._at(url)
            reader = source.find("technique_common/accessor")
            values, step = _numbers(source.find("float_array")), int(reader.get("stride", 1))
            self.sources[url] = values[int(reader.get("offset", 0)):][:len(values) // step * step].reshape(-1, step)
        return self.sources[url]

    def _parts(self, mesh, paints: dict):
        points = {}
        for vertices in mesh.findall("vertices"):
            points["#" + vertices.get("id", "")] = [(i.get("semantic"), i.get("source")) for i in vertices.findall("input")]
        for e in mesh:
            if e.tag not in ("triangles", "polylist", "polygons", "tristrips", "trifans"):
                continue
            inputs, width = {}, 1
            for i in e.findall("input"):
                offset = int(i.get("offset", 0))
                width = max(width, offset + 1)
                for semantic, source in points.get(i.get("source"), [(i.get("semantic"), i.get("source"))]):
                    inputs.setdefault(semantic, (offset, source))       # The first set of texture coordinates.
            runs = [_numbers(p, np.int64) for p in e.iter("p")]
            runs = [r[:len(r) // width * width].reshape(-1, width) for r in runs]
            if e.find("ph") is not None:
                self.out.problem("holes in some faces are shown closed: export the model with triangles to keep them")
            if e.tag == "triangles":
                sizes = [3] * sum(len(r) // 3 for r in runs)
                runs = [r[:len(r) // 3 * 3] for r in runs]
            elif e.tag == "polylist":
                sizes = _numbers(e.find("vcount"), np.int64)
            elif e.tag == "polygons":
                sizes = [len(r) for r in runs]
            else:
                strips = []
                for r in runs:
                    k = np.arange(max(len(r) - 2, 0))
                    strips.append(r[(np.c_[k, k + 1 + k % 2, k + 2 - k % 2] if e.tag == "tristrips"
                                     else np.c_[np.zeros_like(k), k + 1, k + 2]).ravel()])
                runs, sizes = strips, [3] * sum(len(r) // 3 for r in strips)
            if not len(sizes) or not runs:
                continue
            index = np.concatenate(runs)
            if len(index) != np.sum(sizes) or index.min() < 0:
                raise ValueError("a face names a point that is not there")

            def values(semantic: str) -> np.ndarray | None:
                if semantic not in inputs:
                    return None
                offset, source = inputs[semantic]
                return self._source(source)[index[:, offset]]
            xyz = values("POSITION")[:, :3]
            rows = triangulate(xyz, sizes)
            normals, uv, colors = values("NORMAL"), values("TEXCOORD"), values("COLOR")
            material = self._material(paints.get(e.get("material")) or e.get("material"))
            if colors is not None:
                colors = np.c_[linear(colors[rows, :3]), colors[rows, 3] if colors.shape[1] > 3 else np.ones(len(rows))]
                material = material or Material((1.0, 1.0, 1.0, 1.0))
            yield Part(xyz[rows], material or Material(), None if normals is None else normals[rows, :3],
                       None if uv is None else uv[rows, :2] * [1.0, -1.0] + [0.0, 1.0], colors)

    def _material(self, url: str | None) -> Material | None:
        found = self._at(url)
        effect = found.find("instance_effect") if found is not None else None
        effect = self._at(effect.get("url")) if effect is not None else None
        if effect is None:
            return None
        if url not in self.materials:
            looks = next((e for e in effect.iter() if e.tag in ("phong", "lambert", "blinn", "constant")), None)
            params = {p.get("sid"): p for p in effect.iter("newparam")}
            rgb, alpha, texture = (0.8, 0.8, 0.8), 1.0, None
            if looks is not None:
                base = looks.find("diffuse") if looks.find("diffuse") is not None else looks.find("emission")
                if base is not None and base.find("color") is not None:
                    rgb = _numbers(base.find("color"))[:3]
                elif base is not None and base.find("texture") is not None:
                    texture = self._texture(base.find("texture").get("texture"), params)
                alpha = _opacity(looks)
            self.materials[url] = paint(rgb, alpha, texture, self.program)
        return self.materials[url]

    def _texture(self, name: str, params: dict) -> tuple[bytes, str] | None:
        """From the sampler to its surface to its image; some programs name the image at once."""
        for step in ("sampler2D/source", "surface/init_from"):
            if name in params and params[name].findtext(step):
                name = params[name].findtext(step).strip()
            elif name in params and params[name].find("sampler2D/instance_image") is not None:      # COLLADA 1.5
                name = params[name].find("sampler2D/instance_image").get("url", "").lstrip("#")
        image = self.ids.get(name)
        file = (image.findtext("init_from") or image.findtext("init_from/ref") or "").strip() if image is not None else ""
        if not file:
            self.out.problem("a texture is not named in the file, so the model is shown without it")
            return None
        return picture(self.files, self.out, file)


def _opacity(looks) -> float:
    """What COLLADA's <transparent> and <transparency> make of each other."""
    clear, amount = looks.find("transparent"), looks.findtext("transparency/float")
    if clear is None and amount is None:
        return 1.0
    amount = float(amount) if amount is not None else 1.0
    color = _numbers(clear.find("color")) if clear is not None else []
    r, g, b, a = color if len(color) == 4 else (1.0, 1.0, 1.0, 1.0)
    mode = clear.get("opaque", "A_ONE") if clear is not None else "A_ONE"
    if mode.startswith("RGB"):
        a = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return 1.0 - a * amount if mode.endswith("ZERO") else a * amount


def _turn(x: float, y: float, z: float, degrees: float) -> np.ndarray:
    axis, a = np.array([x, y, z]), np.radians(degrees)
    axis = axis / (np.linalg.norm(axis) or 1.0)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    out = np.eye(4)
    out[:3, :3] += np.sin(a) * k + (1 - np.cos(a)) * k @ k
    return out


# 3MF

def read_3mf(files: Files) -> Model:
    archive = zipfile.ZipFile(io.BytesIO(files.main()))
    if sum(i.file_size for i in archive.infolist()) > MAX_BYTES:
        raise ValueError(TOO_LARGE)
    start = "3D/3dmodel.model"
    if "_rels/.rels" in archive.namelist():
        start = next((r.get("Target", "").lstrip("/") for r in _xml(archive.read("_rels/.rels"))
                      if r.get("Type", "").endswith("/3dmodel")), start)
    trees: dict[str, tuple] = {}

    def load(path: str) -> tuple:
        path = posixpath.normpath(path.lstrip("/"))
        if path not in trees:
            root = _xml(archive.read(path))
            trees[path] = root, {e.get("id"): e for e in root.findall("resources/*")}
        return (path, *trees[path])
    path, root, _ = load(start)
    unit = {"micron": 1e-6, "millimeter": 1e-3, "centimeter": 1e-2, "inch": 0.0254, "foot": 0.3048, "meter": 1.0}
    out, seen = Model(units=unit_name(unit[root.get("unit", "millimeter")]), up="z"), 0

    def place(e) -> np.ndarray:
        m = np.eye(4)
        if e.get("transform"):
            m[:3] = np.array(e.get("transform").split(), np.float64).reshape(4, 3).T
        return m

    def elsewhere(e, path: str) -> str:
        return next((v for k, v in e.attrib.items() if k.endswith("}path")), path)

    def add(path: str, index: str, here: np.ndarray, depth: int) -> None:
        nonlocal seen
        seen += 1
        if seen > MAX_NODES or depth > 100:
            raise ValueError("it has too many parts, or parts that hold themselves")
        path, _, things = load(path)
        thing = things[index]
        for c in thing.findall("components/component"):
            add(elsewhere(c, path), c.get("objectid"), here @ place(c), depth + 1)
        mesh = thing.find("mesh")
        if mesh is None or thing.get("type", "model") in ("support", "other"):
            return
        points = np.array([(v.get("x"), v.get("y"), v.get("z")) for v in mesh.findall("vertices/vertex")], np.float64)
        faces: dict[tuple, list] = {}
        for t in mesh.findall("triangles/triangle"):
            key = (t.get("pid") or thing.get("pid"), t.get("p1") or thing.get("pindex") or "0")
            faces.setdefault(key, []).append((int(t.get("v1")), int(t.get("v2")), int(t.get("v3"))))
        for (group, k), rows in faces.items():
            rows, looks = np.array(rows).ravel(), things.get(group)
            if rows.min() < 0:
                raise ValueError("a face names a point that is not there")
            text = ""
            if looks is not None and looks.tag in ("basematerials", "colorgroup") and int(k) < len(looks):
                text = looks[int(k)].get("displaycolor") or looks[int(k)].get("color") or ""
            rgba = bytes.fromhex(text.lstrip("#"))
            material = paint([v / 255 for v in rgba[:3]], rgba[3] / 255 if len(rgba) > 3 else 1.0) if rgba else Material()
            out.add(moved(Part(points[rows], material), here))
    for item in root.findall("build/item"):
        add(elsewhere(item, path), item.get("objectid"), place(item), 0)
    return out


READERS = {".glb": read_gltf, ".gltf": read_gltf, ".dae": read_dae, ".obj": read_obj, ".stl": read_stl,
           ".ply": read_ply, ".3mf": read_3mf, ".off": read_off}
