# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Mesh files (#59, #63): binary PLY, OBJ with its MTL and texture, GLB, and binary STL. Positions are written as
float32 relative to the site origin, like the splat model; the offset and the coordinate system go in sidecars,
never into the vertices. Only on request (``offset``) do OBJ and PLY hold absolute coordinates: OBJ in text to the
millimetre, PLY as float64, for tools that shift big coordinates themselves.

The site frame is east, north, up. PLY and OBJ keep it (CloudCompare, QGIS and Blender's OBJ import with Z up
read it as it is); glTF is Y up by definition, so GLB stores (east, up, -north) and opens upright everywhere."""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np

from engine.mesh.mesh import Mesh

JPEG_QUALITY = 90


def _texture_jpeg(texture: np.ndarray) -> bytes:
    from PIL import Image
    out = io.BytesIO()
    Image.fromarray(np.asarray(texture, np.uint8), "RGB").save(out, "JPEG", quality=JPEG_QUALITY)
    return out.getvalue()


def write_ply(path: Path, mesh: Mesh, offset=None) -> Path:
    """Binary little-endian PLY: x y z (float32, or float64 with ``offset`` added), optional normals, colours
    (uchar) and texture coordinates."""
    path = Path(path)
    n = mesh.vertex_count
    kind = "<f4" if offset is None else "<f8"
    fields = [("x", kind), ("y", kind), ("z", kind)]
    if mesh.normals is not None:
        fields += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    if mesh.colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    if mesh.uv is not None:
        fields += [("s", "<f4"), ("t", "<f4")]
    vert = np.empty(n, dtype=fields)
    xyz = mesh.vertices if offset is None else mesh.vertices + np.asarray(offset, np.float64)
    vert["x"], vert["y"], vert["z"] = xyz.T
    if mesh.normals is not None:
        vert["nx"], vert["ny"], vert["nz"] = np.asarray(mesh.normals, np.float32).T
    if mesh.colors is not None:
        vert["red"], vert["green"], vert["blue"] = np.asarray(mesh.colors, np.uint8).T
    if mesh.uv is not None:
        vert["s"], vert["t"] = np.asarray(mesh.uv, np.float32).T
    faces = np.empty(mesh.face_count, dtype=[("n", "u1"), ("v", "<i4", (3,))])
    faces["n"] = 3
    faces["v"] = mesh.faces.astype(np.int32)
    kinds = {"<f4": "float", "<f8": "double", "u1": "uchar"}
    header = ["ply", "format binary_little_endian 1.0", "comment Aertak Reality Studio mesh",
              f"element vertex {n}"] + [f"property {kinds[t]} {name}" for name, t in fields] + \
        [f"element face {mesh.face_count}", "property list uchar int vertex_indices", "end_header"]
    with open(path, "wb") as out:
        out.write(("\n".join(header) + "\n").encode("ascii"))
        out.write(vert.tobytes())
        out.write(faces.tobytes())
    return path


def write_obj(path: Path, mesh: Mesh, offset=None, comment: str = "") -> list[Path]:
    """OBJ, with an MTL and a JPEG next to it when the mesh has a texture; Z up. Positions to the micrometre
    relative to the site origin, or to the millimetre with ``offset`` added. Returns the files written."""
    path = Path(path)
    written = [path]
    lines = ["# Aertak Reality Studio mesh, Z up"] + [f"# {line}" for line in comment.splitlines() if line]
    textured = mesh.texture is not None and mesh.uv is not None
    if textured:
        mtl, jpg = path.with_suffix(".mtl"), path.with_suffix(".jpg")
        jpg.write_bytes(_texture_jpeg(mesh.texture))
        mtl.write_text(f"newmtl surface\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nillum 1\nmap_Kd {jpg.name}\n", encoding="ascii")
        written += [mtl, jpg]
        lines += [f"mtllib {mtl.name}", "usemtl surface"]
    buf = io.StringIO()
    buf.write("\n".join(lines) + "\n")
    v = mesh.vertices if offset is None else mesh.vertices + np.asarray(offset, np.float64)
    digits = "%.6f" if offset is None else "%.3f"
    if mesh.colors is not None:
        c = np.asarray(mesh.colors, np.float64) / 255.0
        np.savetxt(buf, np.c_[v, c], fmt=f"v {digits} {digits} {digits} %.4f %.4f %.4f")
    else:
        np.savetxt(buf, v, fmt=f"v {digits} {digits} {digits}")
    if textured:
        np.savetxt(buf, mesh.uv, fmt="vt %.6f %.6f")
    if mesh.normals is not None:
        np.savetxt(buf, mesh.normals, fmt="vn %.5f %.5f %.5f")
    f = mesh.faces + 1
    if textured and mesh.normals is not None:
        np.savetxt(buf, np.repeat(f, 3, axis=1), fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")
    elif textured:
        np.savetxt(buf, np.repeat(f, 2, axis=1), fmt="f %d/%d %d/%d %d/%d")
    elif mesh.normals is not None:
        np.savetxt(buf, np.repeat(f, 2, axis=1), fmt="f %d//%d %d//%d %d//%d")
    else:
        np.savetxt(buf, f, fmt="f %d %d %d")
    path.write_text(buf.getvalue(), encoding="ascii")
    return written


def srgb_to_linear(colors: np.ndarray) -> np.ndarray:
    """sRGB bytes to linear values in [0, 1]."""
    c = np.asarray(colors, np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_gltf_axes(p: np.ndarray) -> np.ndarray:
    """(east, north, up) to glTF's (x, y up, z towards the viewer): (east, up, -north)."""
    p = np.asarray(p)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)


class _Glb:
    """The buffer of a GLB file and the views, accessors and pictures in it."""

    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.size = 0
        self.views, self.accessors, self.images = [], [], []

    def _view(self, raw: bytes, target: int | None = None) -> int:
        view = {"buffer": 0, "byteOffset": self.size, "byteLength": len(raw)}
        if target is not None:
            view["target"] = target
        self.chunks.append(raw + b"\0" * (-len(raw) % 4))
        self.size += len(self.chunks[-1])
        self.views.append(view)
        return len(self.views) - 1

    def add(self, data: np.ndarray, component: int, kind: str, target: int | None, minmax: bool = False,
            normalized: bool = False) -> int:
        view = self._view(np.ascontiguousarray(data).tobytes(), target)
        acc = {"bufferView": view, "componentType": component, "count": int(len(data)), "type": kind}
        if normalized:
            acc["normalized"] = True
        if minmax:
            acc["min"] = np.asarray(data).min(axis=0).astype(float).tolist()
            acc["max"] = np.asarray(data).max(axis=0).astype(float).tolist()
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def image(self, data: bytes) -> int:
        """A JPEG or PNG file."""
        kind = "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"
        self.images.append({"bufferView": self._view(data), "mimeType": kind})
        return len(self.images) - 1

    def write(self, path: Path, primitives: list[dict], materials: list[dict], textures: list[dict],
              samplers: list[dict], extras: dict | None = None, extensions: tuple[str, ...] = ()) -> Path:
        gltf = {
            "asset": {"version": "2.0", "generator": "Aertak Reality Studio", **({"extras": extras} if extras else {})},
            "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": path.stem}],
            "meshes": [{"primitives": primitives}],
            "materials": materials, **({"extensionsUsed": list(extensions)} if extensions else {}),
            "buffers": [{"byteLength": self.size}],
            "bufferViews": self.views, "accessors": self.accessors,
        }
        if self.images:
            gltf.update(images=self.images, textures=textures, samplers=samplers)
        text = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        text += b" " * (-len(text) % 4)
        with open(path, "wb") as out:
            out.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + self.size))
            out.write(struct.pack("<I4s", len(text), b"JSON") + text)
            out.write(struct.pack("<I4s", self.size, b"BIN\0"))
            out.writelines(self.chunks)
        return path


FLOAT, USHORT, UINT = 5126, 5123, 5125
ARRAY, ELEMENTS = 34962, 34963


def write_glb(path: Path, mesh: Mesh, extras: dict | None = None, double_sided: bool = False) -> Path:
    """A binary glTF 2.0 file: one mesh, float32 positions (Y up), optional normals, vertex colours or a JPEG
    texture embedded. ``extras`` (the origin and the coordinate system) go into the asset's extras. The material
    is unlit (the colours are baked light), with a plain matte material for viewers without the extension;
    ``double_sided`` for a surface seen from below too."""
    glb = _Glb()
    attributes = {"POSITION": glb.add(to_gltf_axes(mesh.vertices).astype(np.float32), FLOAT, "VEC3", ARRAY, True)}
    if mesh.normals is not None:
        attributes["NORMAL"] = glb.add(to_gltf_axes(np.asarray(mesh.normals, np.float32)).astype(np.float32), FLOAT,
                                       "VEC3", ARRAY)
    material: dict = {"pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0},
                      "extensions": {"KHR_materials_unlit": {}}}
    if double_sided:
        material["doubleSided"] = True
    textures, samplers = [], []
    if mesh.texture is not None and mesh.uv is not None:
        uv = np.asarray(mesh.uv, np.float32).copy()
        uv[:, 1] = 1.0 - uv[:, 1]        # glTF's v runs down the image
        attributes["TEXCOORD_0"] = glb.add(uv, FLOAT, "VEC2", ARRAY)
        textures.append({"source": glb.image(_texture_jpeg(mesh.texture)), "sampler": 0})
        samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071})
        material["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
    elif mesh.colors is not None:
        # glTF's vertex colours are linear, the photos' bytes sRGB; 16 bits keep the dark tones from banding.
        linear = np.round(srgb_to_linear(np.asarray(mesh.colors, np.uint8)) * 65535).astype(np.uint16)
        attributes["COLOR_0"] = glb.add(np.c_[linear, np.full(mesh.vertex_count, 65535, np.uint16)], USHORT, "VEC4",
                                        ARRAY, normalized=True)
    indices = glb.add(mesh.faces.astype(np.uint32).ravel(), UINT, "SCALAR", ELEMENTS)
    return glb.write(Path(path), [{"attributes": attributes, "indices": indices, "material": 0, "mode": 4}],
                     [material], textures, samplers, extras, ("KHR_materials_unlit",))


def write_model_glb(path: Path, parts: list) -> Path:
    """A model from another program (:mod:`engine.mesh.models`) as one GLB mesh, a primitive for each of its ``parts``
    (:class:`engine.mesh.models.Part`). Not unlit: its colours have no light in them. Every face is seen from both
    sides, as planning programs show them: their files often have faces the wrong way round."""
    glb = _Glb()
    primitives, materials, textures, samplers = [], [], [], []
    pictures: dict[bytes, int] = {}
    for part in parts:
        uv = part.uv if part.material.texture else None
        rows = [to_gltf_axes(part.points), to_gltf_axes(part.normals)]
        rows += [a for a in (uv, part.colors) if a is not None]
        table = np.ascontiguousarray(np.concatenate(rows, axis=1), np.float32) + 0.0     # -0 and 0 are one corner.
        _, first, faces = np.unique(table.view(np.dtype((np.void, table.itemsize * table.shape[1]))).ravel(),
                                    return_index=True, return_inverse=True)
        table = table[first]
        attributes = {"POSITION": glb.add(table[:, :3], FLOAT, "VEC3", ARRAY, True),
                      "NORMAL": glb.add(table[:, 3:6], FLOAT, "VEC3", ARRAY)}
        m = part.material
        looks: dict = {"baseColorFactor": list(m.color), "metallicFactor": 0.0, "roughnessFactor": 1.0}
        if uv is not None:
            attributes["TEXCOORD_0"] = glb.add(table[:, 6:8], FLOAT, "VEC2", ARRAY)
            if m.texture not in pictures:
                pictures[m.texture] = glb.image(m.texture)
            looks["baseColorTexture"] = {"index": len(textures)}
            textures.append({"source": pictures[m.texture], "sampler": len(samplers)})
            samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": m.wrap[0], "wrapT": m.wrap[1]})
        if part.colors is not None:
            attributes["COLOR_0"] = glb.add(np.round(table[:, -4:] * 65535).astype(np.uint16), USHORT, "VEC4", ARRAY,
                                            normalized=True)
        indices = glb.add(faces.astype(np.uint32).ravel(), UINT, "SCALAR", ELEMENTS)
        primitives.append({"attributes": attributes, "indices": indices, "material": len(materials), "mode": 4})
        materials.append({"pbrMetallicRoughness": looks, "doubleSided": True, "alphaMode": m.alpha,
                          **({"alphaCutoff": m.cutoff} if m.alpha == "MASK" else {})})
    return glb.write(Path(path), primitives, materials, textures, samplers)


def write_stl(path: Path, mesh: Mesh) -> Path:
    """Binary STL (for 3D printing): triangles with their normals, no colour, Z up, float32."""
    path = Path(path)
    rows = np.zeros(mesh.face_count, dtype=[("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rows["n"] = mesh.face_normals()
    rows["v"] = mesh.vertices[mesh.faces]
    with open(path, "wb") as out:
        out.write(b"Aertak Reality Studio mesh, Z up".ljust(80, b" "))
        out.write(struct.pack("<I", mesh.face_count))
        out.write(rows.tobytes())
    return path


def read_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """The triangles (m, 3, 3) and normals (m, 3) of a binary STL."""
    data = Path(path).read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    rows = np.frombuffer(data, dtype=[("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")], count=count,
                         offset=84)
    return rows["v"].astype(np.float64), rows["n"].astype(np.float64)


def read_glb(path: Path) -> tuple[dict, bytes]:
    """The JSON and binary chunk of a GLB file (for the tests and the checker)."""
    data = Path(path).read_bytes()
    magic, version, total = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2 or total != len(data):
        raise ValueError(f"{path} is not a glTF 2.0 binary")
    n, kind = struct.unpack_from("<I4s", data, 12)
    gltf = json.loads(data[20:20 + n])
    m, kind2 = struct.unpack_from("<I4s", data, 20 + n)
    return gltf, data[28 + n:28 + n + m]


def read_ply(path: Path) -> Mesh:
    """A binary PLY written by :func:`write_ply` (vertices, faces and whatever per-vertex data it has)."""
    from plyfile import PlyData
    ply = PlyData.read(str(path))
    v = ply["vertex"].data
    mesh = Mesh(np.c_[v["x"], v["y"], v["z"]].astype(np.float64), np.vstack(ply["face"].data["vertex_indices"]))
    names = v.dtype.names
    if "nx" in names:
        mesh.normals = np.c_[v["nx"], v["ny"], v["nz"]]
    if "red" in names:
        mesh.colors = np.c_[v["red"], v["green"], v["blue"]]
    if "s" in names:
        mesh.uv = np.c_[v["s"], v["t"]]
    return mesh
