"""A small house with no two sides alike, in the formats that planning programs write (#160). The writers are made
here, apart from the readers they test.

In metres, z up: 10 east, 6 north, walls 3 high, a gable roof whose ridge runs east at 5; a red door in the south wall,
near its west end; a window of blue glass in the east wall, with an orange box behind it; a dark chimney to 6.5 in the
north-east; a green L-shaped terrace, 0.1 thick, that reaches 3 to the south. The roof's picture is white at the ridge,
brown at the eaves, with a blue strip at its west end and a yellow one at its east end."""
from __future__ import annotations

import base64
import io
import json
import struct
import zipfile
from pathlib import Path

import numpy as np

SIZE = (10.0, 9.0, 6.5)
COLORS = {"walls": (230, 220, 190, 1.0), "roof": (255, 255, 255, 1.0), "door": (200, 30, 30, 1.0),
          "glass": (40, 110, 230, 0.4), "box": (240, 140, 20, 1.0), "chimney": (60, 60, 60, 1.0),
          "terrace": (60, 150, 60, 1.0)}


def _box(x0, y0, z0, x1, y1, z1):
    a, b, c, d = (x0, y0), (x1, y0), (x1, y1), (x0, y1)
    low, high = [(*p, z0) for p in (a, b, c, d)], [(*p, z1) for p in (a, b, c, d)]
    return [low[::-1], high, *([low[k], low[(k + 1) % 4], high[(k + 1) % 4], high[k]] for k in range(4))]


def house() -> dict[str, list]:
    """Material -> polygons, each a list of corners seen counter-clockwise from outside."""
    ell = [(0, -3), (6, -3), (6, -1), (10, -1), (10, 0), (0, 0)]
    n = len(ell)
    return {
        "walls": [
            [(0, 0, 0), (1, 0, 0), (1, 0, 2.2), (2, 0, 2.2), (2, 0, 0), (10, 0, 0), (10, 0, 3), (0, 0, 3)],   # South
            [(10, 6, 0), (0, 6, 0), (0, 6, 3), (10, 6, 3)],
            [(0, 6, 0), (0, 0, 0), (0, 0, 3), (0, 3, 5), (0, 6, 3)],
            [(10, 0, 0), (10, 2, 0), (10, 2, 3), (10, 0, 3)], [(10, 4, 0), (10, 6, 0), (10, 6, 3), (10, 4, 3)],
            [(10, 2, 0), (10, 4, 0), (10, 4, 1), (10, 2, 1)], [(10, 2, 2.5), (10, 4, 2.5), (10, 4, 3), (10, 2, 3)],
            [(10, 0, 3), (10, 6, 3), (10, 3, 5)]],
        "roof": [[(0, 0, 3), (10, 0, 3), (10, 3, 5), (0, 3, 5)], [(10, 6, 3), (0, 6, 3), (0, 3, 5), (10, 3, 5)]],
        "door": [[(1, 0, 0), (2, 0, 0), (2, 0, 2.2), (1, 0, 2.2)]],
        "glass": [[(10, 2, 1), (10, 4, 1), (10, 4, 2.5), (10, 2, 2.5)]],
        "box": _box(8, 2.5, 0.2, 9, 3.5, 2),
        "chimney": _box(8, 4.2, 3, 9, 5.2, 6.5),
        "terrace": [[(x, y, 0.1) for x, y in ell], [(x, y, 0) for x, y in ell[::-1]],
                    *([(*ell[k], 0), (*ell[(k + 1) % n], 0), (*ell[(k + 1) % n], 0.1), (*ell[k], 0.1)] for k in range(n))],
    }


def roof_uv(corner) -> tuple[float, float]:
    """v up: 1 at the ridge."""
    return corner[0] / 10, (corner[2] - 3) / 2


def picture() -> bytes:
    from PIL import Image
    rows = np.zeros((64, 64, 3), np.uint8)
    rows[:] = (130, 70, 30)
    rows[::8] = (100, 50, 20)
    rows[:12] = 255
    rows[:, :8], rows[:, -8:] = (30, 60, 220), (250, 210, 20)
    out = io.BytesIO()
    Image.fromarray(rows).save(out, "PNG")
    return out.getvalue()


def y_up(p):
    return p[0], p[2], -p[1]


def _soup(polygons):
    return np.array([p[k] for p in polygons for i in range(1, len(p) - 1) for k in (0, i, i + 1)], float)


def _linear(c):
    c = c / 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _convex():
    """The house for formats of triangles: the two hollow outlines cut in advance."""
    parts = house()
    parts["walls"][:1] = [[(0, 0, 0), (1, 0, 0), (1, 0, 3), (0, 0, 3)], [(1, 0, 2.2), (2, 0, 2.2), (2, 0, 3), (1, 0, 3)],
                          [(2, 0, 0), (10, 0, 0), (10, 0, 3), (2, 0, 3)]]
    parts["terrace"][:2] = [f for x0, y0, x1, y1 in ((0, -3, 6, 0), (6, -1, 10, 0))
                            for f in _box(x0, y0, 0, x1, y1, 0.1)[:2]]
    return parts


def write_gltf(path: Path, embedded: bool = False) -> list[Path]:
    """GLB, or glTF with its buffer and picture beside it (or ``embedded``, as data in the JSON). The house stands in
    a node of its own, turned and moved, over a mirrored half: what planning programs do with their groups."""
    blob, views, accessors, primitives, materials = b"", [], [], [], []

    def add(rows, component, kind):
        nonlocal blob
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": rows.nbytes})
        blob += rows.tobytes() + b"\0" * (-rows.nbytes % 4)
        accessors.append({"bufferView": len(views) - 1, "componentType": component, "count": len(rows), "type": kind})
        if component == 5126 and kind == "VEC3":
            accessors[-1].update(min=rows.min(axis=0).tolist(), max=rows.max(axis=0).tolist())
        return len(accessors) - 1
    for name, polygons in _convex().items():
        soup = _soup(polygons)
        # In the mesh's own axes, x is mirrored: the node's scale of -1 puts it right.
        at = {"POSITION": add(np.array([y_up((-x, y, z)) for x, y, z in soup], "<f4"), 5126, "VEC3")}
        rows = np.arange(len(soup), dtype="<u2").reshape(-1, 3)[:, ::-1].ravel()
        r, g, b, a = COLORS[name]
        looks = {"baseColorFactor": [_linear(r), _linear(g), _linear(b), a], "metallicFactor": 0}
        if name == "roof":
            uv = np.array([roof_uv(p) for p in soup])
            at["TEXCOORD_0"] = add(np.c_[uv[:, 0], 1 - uv[:, 1]].astype("<f4"), 5126, "VEC2")
            looks["baseColorTexture"] = {"index": 0}
        primitives.append({"attributes": at, "indices": add(rows.reshape(-1, 1), 5123, "SCALAR"),
                           "material": len(materials)})
        materials.append({"name": name, "pbrMetallicRoughness": looks, **({"alphaMode": "BLEND"} if a < 1 else {})})
    image, single = {"mimeType": "image/png"}, path.suffix == ".glb"
    if single:
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(picture())})
        blob += picture() + b"\0" * (-len(picture()) % 4)
        image["bufferView"] = len(views) - 1
    else:
        image["uri"] = "data:image/png;base64," + base64.b64encode(picture()).decode() if embedded else "tex%20tures/roof.png"
    buffer = {"byteLength": len(blob)}
    if not single:
        buffer["uri"] = ("data:application/octet-stream;base64," + base64.b64encode(blob).decode() if embedded
                         else f"{path.stem}.bin")
    tree = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
            "nodes": [{"translation": [100, 2, 50], "rotation": [0, 0.70710678, 0, 0.70710678], "children": [1]},
                      {"scale": [-1, 1, 1], "rotation": [0, -0.70710678, 0, 0.70710678], "mesh": 0}],
            "meshes": [{"primitives": primitives}], "materials": materials, "textures": [{"source": 0}],
            "images": [image], "buffers": [buffer], "bufferViews": views, "accessors": accessors}
    # The turns: R(90) * R(-90) is none, and the mirror comes first.
    text = json.dumps(tree).encode()
    if single:
        text += b" " * (-len(text) % 4)
        path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)) + struct.pack("<I4s", len(text), b"JSON")
                         + text + struct.pack("<I4s", len(blob), b"BIN\0") + blob)
        return [path]
    path.write_bytes(text)
    if embedded:
        return [path]
    path.with_suffix(".bin").write_bytes(blob)
    return [path, path.with_suffix(".bin"), _picture(path.parent / "tex tures" / "roof.png")]


def _picture(path: Path) -> Path:
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(picture())
    return path


def write_obj(path: Path, scale: float = 1.0, up: str = "y", head: str = "") -> list[Path]:
    lines, mtl = [head, f"mtllib {path.stem}.mtl"], []
    points = uvs = 0
    for name, polygons in house().items():
        lines += [f"g {name}", f"usemtl {name}"]
        r, g, b, a = COLORS[name]
        mtl += [f"newmtl {name}", f"Kd {r / 255:.5f} {g / 255:.5f} {b / 255:.5f}", f"d {a}",
                *(["map_Kd -s 1 1 1 roof tiles.png"] if name == "roof" else [])]
        for polygon in polygons:
            for p in polygon:
                q = y_up(p) if up == "y" else p
                lines.append("v " + " ".join(f"{v * scale:.6f}" for v in q))
            if name == "roof":
                lines += ["vt {:.5f} {:.5f}".format(*roof_uv(p)) for p in polygon]
                lines.append("f " + " ".join(f"{points + k + 1}/{uvs + k + 1}" for k in range(len(polygon))))
                uvs += len(polygon)
            else:                       # Counted from the end, as some programs do.
                lines.append("f " + " ".join(str(k - len(polygon)) for k in range(len(polygon))))
            points += len(polygon)
    path.write_text("\n".join(lines), encoding="utf-8")
    path.with_suffix(".mtl").write_text("\n".join(mtl), encoding="utf-8")
    return [path, path.with_suffix(".mtl"), _picture(path.parent / "roof tiles.png")]


def write_stl(path: Path, scale: float = 1.0, text: bool = False) -> list[Path]:
    soup = np.concatenate([_soup(p) for p in _convex().values()]).reshape(-1, 3, 3) * scale
    if text:
        path.write_text("solid house\n" + "".join(
            "facet normal 0 0 0\nouter loop\n" + "".join("vertex {:e} {:e} {:e}\n".format(*p) for p in t)
            + "endloop\nendfacet\n" for t in soup) + "endsolid house\n")
        return [path]
    rows = np.zeros(len(soup), [("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rows["v"] = soup
    path.write_bytes(b"solid but binary".ljust(80) + struct.pack("<I", len(soup)) + rows.tobytes())
    return [path]


def write_ply(path: Path) -> list[Path]:
    points, faces = [], []
    for name, polygons in house().items():
        for polygon in polygons:
            faces.append(f"{len(polygon)} " + " ".join(str(len(points) + k) for k in range(len(polygon))))
            points += ["{} {} {} {} {} {}".format(*p, *COLORS[name][:3]) for p in polygon]
    path.write_text("\n".join(["ply", "format ascii 1.0", f"element vertex {len(points)}", "property float x",
                               "property float y", "property float z", "property uchar red", "property uchar green",
                               "property uchar blue", f"element face {len(faces)}",
                               "property list uchar int vertex_indices", "end_header", *points, *faces]) + "\n")
    return [path]


def write_off(path: Path) -> list[Path]:
    polygons = [p for group in house().values() for p in group]
    points = [c for p in polygons for c in p]
    lines, at = ["OFF  # a house", f"{len(points)} {len(polygons)} 0", *("{} {} {}".format(*c) for c in points)], 0
    for p in polygons:
        lines.append(f"{len(p)} " + " ".join(str(at + k) for k in range(len(p))))
        at += len(p)
    path.write_text("\n".join(lines) + "\n")
    return [path]


def write_dae(path: Path) -> list[Path]:
    """In inches, z up, as SketchUp does it: the walls in a node that is used from the library."""
    inch, effects, materials, shapes, nodes = 0.0254, "", "", "", ""
    for name, polygons in house().items():
        r, g, b, a = COLORS[name]
        look = '<texture texture="roof-sampler" texcoord="UVSET0"/>' if name == "roof" else (
            f"<color>{r / 255} {g / 255} {b / 255} 1</color>")
        params = ('<newparam sid="roof-surface"><surface type="2D"><init_from>roof-image</init_from></surface></newparam>'
                  '<newparam sid="roof-sampler"><sampler2D><source>roof-surface</source></sampler2D></newparam>'
                  if name == "roof" else "")
        clear = (f'<transparent opaque="A_ONE"><color>1 1 1 1</color></transparent><transparency><float>{a}</float>'
                 "</transparency>" if a < 1 else "")
        effects += (f'<effect id="{name}-effect"><profile_COMMON>{params}<technique sid="COMMON"><lambert><diffuse>{look}'
                    f"</diffuse>{clear}</lambert></technique></profile_COMMON></effect>")
        materials += f'<material id="{name}-material"><instance_effect url="#{name}-effect"/></material>'
        corners = [c for p in polygons for c in p]

        def source(kind, rows, width):
            return (f'<source id="{name}-{kind}"><float_array id="{name}-{kind}-a" count="{len(rows) * width}">'
                    + " ".join(f"{v:.6f}" for row in rows for v in row) + "</float_array><technique_common>"
                    f'<accessor count="{len(rows)}" source="#{name}-{kind}-a" stride="{width}"/></technique_common></source>')
        sources = source("points", [[v / inch for v in c] for c in corners], 3)
        inputs, index = f'<input semantic="VERTEX" source="#{name}-v" offset="0"/>', [[k] for k in range(len(corners))]
        if name == "roof":
            sources += source("uv", [roof_uv(c) for c in corners], 2)
            inputs += f'<input semantic="TEXCOORD" source="#{name}-uv" offset="1" set="0"/>'
            index = [[k, k] for k in range(len(corners))]
        shapes += (f'<geometry id="{name}-shape"><mesh>{sources}<vertices id="{name}-v"><input semantic="POSITION" '
                   f'source="#{name}-points"/></vertices><polylist count="{len(polygons)}" material="paint">{inputs}<vcount>'
                   + " ".join(str(len(p)) for p in polygons) + "</vcount><p>"
                   + " ".join(str(v) for row in index for v in row) + "</p></polylist></mesh></geometry>")
        shape = (f'<instance_geometry url="#{name}-shape"><bind_material><technique_common><instance_material symbol="paint" '
                 f'target="#{name}-material"/></technique_common></bind_material></instance_geometry>')
        nodes += ('<node><instance_node url="#walls-node"/></node>' if name == "walls" else f"<node>{shape}</node>")
        if name == "walls":
            library = f'<library_nodes><node id="walls-node">{shape}</node></library_nodes>'
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?><COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">'
        f'<asset><unit meter="0.0254" name="inch"/><up_axis>Z_UP</up_axis></asset><library_images><image id="roof-image">'
        r"<init_from>C:\Users\someone\plans\roof.png</init_from></image></library_images>"
        f"<library_effects>{effects}</library_effects><library_materials>{materials}</library_materials>"
        f"<library_geometries>{shapes}</library_geometries>{library}<library_visual_scenes>"
        f'<visual_scene id="s"><node><translate>300 0 0</translate><rotate>0 0 1 90</rotate><rotate>0 0 1 -90</rotate>{nodes}'
        '</node></visual_scene></library_visual_scenes><scene><instance_visual_scene url="#s"/></scene></COLLADA>',
        encoding="utf-8")
    return [path, _picture(path.parent / "roof.png")]


def write_3mf(path: Path) -> list[Path]:
    """In millimetres, a colour for each triangle, moved by the build."""
    parts, names = _convex(), list(COLORS)
    points = np.concatenate([_soup(p) for p in parts.values()]) * 1000
    faces, at = "", 0
    for name, polygons in parts.items():
        for _ in range(len(_soup(polygons)) // 3):
            faces += f'<triangle v1="{at}" v2="{at + 1}" v3="{at + 2}" pid="1" p1="{names.index(name)}"/>'
            at += 3
    bases = "".join('<base name="{}" displaycolor="#{:02X}{:02X}{:02X}{:02X}"/>'.format(n, *c[:3], round(c[3] * 255))
                    for n, c in COLORS.items())
    corners = "".join('<vertex x="{:.3f}" y="{:.3f}" z="{:.3f}"/>'.format(*p) for p in points)
    model = ('<?xml version="1.0"?><model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<resources><basematerials id="1">{bases}</basematerials><object id="2" type="model"><mesh><vertices>{corners}'
             f'</vertices><triangles>{faces}</triangles></mesh></object><object id="3"><components><component objectid="2" '
             'transform="0 -1 0 1 0 0 0 0 1 0 0 0"/></components></object></resources><build>'
             '<item objectid="3" transform="0 1 0 -1 0 0 0 0 1 5000 0 0"/></build></model>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("3D/3dmodel.model", model)
    return [path]


WRITERS = {"glb": write_gltf, "gltf": write_gltf, "dae": write_dae, "obj": write_obj, "stl": write_stl, "ply": write_ply,
           "3mf": write_3mf, "off": write_off}
