"""An asymmetric test house as a placed model's model.glb (#160): walls with windows of glass, a gable roof with a
chimney on its east side, a garage on the east and a red door on the south."""
from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np

from engine.mesh.files import to_gltf_axes


class _Parts:
    def __init__(self) -> None:
        self.quads: dict[str, list] = {}

    def quad(self, material: str, *corners, uv=None) -> None:
        self.quads.setdefault(material, []).append((np.array(corners, float), uv))

    def box(self, material: str, lo, hi, top: str | None = None) -> None:
        (x0, y0, z0), (x1, y1, z1) = lo, hi
        self.quad(material, (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1))
        self.quad(material, (x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1))
        self.quad(material, (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1))
        self.quad(material, (x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1))
        self.quad(top or material, (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))


def _tiles() -> bytes:
    from PIL import Image
    y, x = np.mgrid[0:128, 0:128]
    shade = 0.75 + 0.25 * ((y % 32) / 32.0) - 0.25 * ((x + 16 * (y // 32 % 2)) % 32 < 2)
    out = io.BytesIO()
    Image.fromarray((np.array([176, 84, 58]) * shade[..., None]).astype(np.uint8), "RGB").save(out, "PNG")
    return out.getvalue()


MATERIALS = {
    "wall": {"pbrMetallicRoughness": {"baseColorFactor": [0.80, 0.77, 0.68, 1.0]}},
    "garage": {"pbrMetallicRoughness": {"baseColorFactor": [0.35, 0.42, 0.50, 1.0]}},
    "door": {"pbrMetallicRoughness": {"baseColorFactor": [0.55, 0.04, 0.03, 1.0]}},
    "dark": {"pbrMetallicRoughness": {"baseColorFactor": [0.06, 0.06, 0.07, 1.0]}},
    "roof": {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}, "doubleSided": True},
    "glass": {"pbrMetallicRoughness": {"baseColorFactor": [0.35, 0.55, 0.70, 0.45]}, "alphaMode": "BLEND"},
}


def house() -> _Parts:
    """10 x 8 m with a 4 x 6 m garage east of it; 7 m to the ridge."""
    p = _Parts()
    x0, x1, y0, y1, eave, ridge = -7.0, 3.0, -4.0, 4.0, 4.5, 7.0
    # Every wall but the south one, which has a large opening with a pane in it.
    p.quad("wall", (x1, y1, 0), (x0, y1, 0), (x0, y1, eave), (x1, y1, eave))
    p.quad("wall", (x1, y0, 0), (x1, y1, 0), (x1, y1, eave), (x1, y0, eave))
    p.quad("wall", (x0, y1, 0), (x0, y0, 0), (x0, y0, eave), (x0, y1, eave))
    a, b, low, high = -6.0, -2.5, 0.4, 2.6
    for c in ((x0, 0, a, eave), (b, 0, x1, eave), (a, 0, b, low), (a, high, b, eave)):
        p.quad("wall", (c[0], y0, c[1]), (c[2], y0, c[1]), (c[2], y0, c[3]), (c[0], y0, c[3]))
    p.quad("glass", (a, y0 + 0.1, low), (b, y0 + 0.1, low), (b, y0 + 0.1, high), (a, y0 + 0.1, high))
    p.quad("dark", (x0, y0, 0.02), (x1, y0, 0.02), (x1, y1, 0.02), (x0, y1, 0.02))
    p.quad("door", (0.2, y0 - 0.03, 0), (1.4, y0 - 0.03, 0), (1.4, y0 - 0.03, 2.2), (0.2, y0 - 0.03, 2.2))
    for x in (x0, x1):
        p.quad("wall", (x, y0, eave), (x, y1, eave), (x, 0, ridge), (x, 0, ridge))
    o, drop = 0.5, 0.5 * (ridge - eave) / 4.0
    for s in (-1, 1):
        p.quad("roof", (x0 - o, s * (4 + o), eave - drop), (x1 + o, s * (4 + o), eave - drop), (x1 + o, 0, ridge),
               (x0 - o, 0, ridge), uv=np.array([(0, 2.5), (5.5, 2.5), (5.5, 0), (0, 0)]))
    p.box("dark", (1.0, 0.8, 5.5), (1.7, 1.5, 7.8))
    p.box("garage", (x1, -2.0, 0), (7.0, 4.0, 2.7), top="dark")
    return p


def write_house(path: Path, parts: _Parts | None = None) -> Path:
    parts = parts or house()
    chunks, views, accessors, primitives = [], [], [], []

    def view(raw: bytes) -> int:
        views.append({"buffer": 0, "byteOffset": sum(map(len, chunks)), "byteLength": len(raw)})
        chunks.append(raw + b"\0" * (-len(raw) % 4))
        return len(views) - 1

    def add(data, component: int, kind: str) -> int:
        accessors.append({"bufferView": view(data.tobytes()), "componentType": component, "count": len(data),
                          "type": kind})
        return len(accessors) - 1

    names = list(parts.quads)
    for k, name in enumerate(names):
        quads = parts.quads[name]
        points = np.concatenate([q for q, _ in quads])
        normals = np.concatenate([np.tile(np.cross(q[1] - q[0], q[2] - q[0]) / np.linalg.norm(
            np.cross(q[1] - q[0], q[2] - q[0])), (4, 1)) for q, _ in quads])
        faces = np.concatenate([np.array([0, 1, 2, 0, 2, 3]) + 4 * i for i in range(len(quads))])
        attributes = {"POSITION": add(to_gltf_axes(points).astype("<f4"), 5126, "VEC3"),
                      "NORMAL": add(to_gltf_axes(normals).astype("<f4"), 5126, "VEC3")}
        if quads[0][1] is not None:
            attributes["TEXCOORD_0"] = add(np.concatenate([uv for _, uv in quads]).astype("<f4"), 5126, "VEC2")
        primitives.append({"attributes": attributes, "indices": add(faces.astype("<u4"), 5125, "SCALAR"),
                           "material": k})
    image = view(_tiles())
    gltf = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": primitives}], "materials": [MATERIALS[n] for n in names],
            "images": [{"bufferView": image, "mimeType": "image/png"}], "samplers": [{}],
            "textures": [{"source": 0, "sampler": 0}], "bufferViews": views, "accessors": accessors,
            "buffers": [{"byteLength": sum(map(len, chunks))}]}
    text = json.dumps(gltf).encode()
    text += b" " * (-len(text) % 4)
    binary = b"".join(chunks)
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(binary))
                           + struct.pack("<I4s", len(text), b"JSON") + text
                           + struct.pack("<I4s", len(binary), b"BIN\0") + binary)
    return Path(path)
