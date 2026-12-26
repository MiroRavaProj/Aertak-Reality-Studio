"""3D models from other programs (#160), for example a planned house: read, brought to metres with z up, set on the
middle of their base and written as ``model.glb`` for the viewers. No GPU. The file formats themselves are in
:mod:`engine.mesh.model_readers`; where a placed model is kept is :mod:`engine.mesh.placed`.

The files may come from anywhere: what they refer to is only looked for in their own folder and below it, and there are
limits on their size, triangles and pictures. Whatever is wrong with one is a ValueError that says what to do."""
from __future__ import annotations

import io
import math
import re
import shutil
import struct
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote
from xml.etree.ElementTree import ParseError

import numpy as np

from engine.mesh import placed
from engine.mesh.files import write_model_glb

MAX_BYTES = 300_000_000         # Of a model's files together, also unpacked.
MAX_TRIANGLES = 2_000_000
MAX_PIXELS = 100_000_000        # Of a texture as it comes,
MAX_TEXTURE = 4096              # and its longest side as it is kept.
PICTURES = ("PNG", "JPEG", "WEBP", "BMP", "TGA", "TIFF", "GIF")

UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254, "ft": 0.3048}
SKP = ("SketchUp's own .skp files are closed: other programs cannot read them. In SketchUp, use File > Export > "
       "3D Model and choose GLB, DAE (COLLADA) or OBJ; STL works too, without colours")
OTHERS = {
    ".skp": SKP, ".skb": SKP,
    **dict.fromkeys((".step", ".stp", ".ifc", ".igs", ".iges", ".fcstd", ".brep"),
                    "{} files hold exact shapes, not triangles, and Aertak cannot read them. Open the file in a CAD "
                    "program, for example FreeCAD, and export it as glTF (GLB), DAE or OBJ"),
}


@dataclass
class Material:
    color: tuple = (0.8, 0.8, 0.8, 1.0)     # Linear red, green, blue, and alpha; times the texture.
    texture: bytes = b""                    # A JPEG or PNG file; row 0 at v = 0.
    alpha: str = "OPAQUE"                   # As in glTF: OPAQUE, MASK or BLEND.
    cutoff: float = 0.5
    wrap: tuple[int, int] = (10497, 10497)  # As in glTF: 10497 repeats, 33071 clamps, 33648 mirrors.


@dataclass
class Part:
    """Triangles of one material: every three rows are one, wound counter-clockwise seen from outside."""
    points: np.ndarray                      # (3 m, 3)
    material: Material
    normals: np.ndarray | None = None       # (3 m, 3)
    uv: np.ndarray | None = None            # (3 m, 2), v down as in glTF
    colors: np.ndarray | None = None        # (3 m, 4) linear, 0 to 1


@dataclass
class Model:
    parts: list[Part] = field(default_factory=list)
    units: str = ""                         # What the file says: a key of UNITS, or the metres in one unit; "": nothing.
    up: str = ""                            # "y" or "z"; "": the file does not say.
    likely_up: str = "z"                    # Then this, for its format.
    problems: list[str] = field(default_factory=list)

    def add(self, part: Part) -> None:
        if len(part.points):
            self.parts.append(part)
            check_triangles(sum(len(p.points) for p in self.parts) // 3)

    def problem(self, text: str) -> None:
        if text not in self.problems:
            self.problems.append(text)


def check_triangles(count: int) -> None:
    if count > MAX_TRIANGLES:
        raise ValueError(f"the model has more than {MAX_TRIANGLES:,} triangles: export it with less detail, or "
                         "without its plants and furniture")


class Files:
    """A model's file and the files next to it that it names. ``used``: those that were read."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path).resolve()
        self.folder = self.path.parent
        self.used: list[Path] = []
        self.size = 0

    def main(self) -> bytes:
        return self._read(self.path)

    def named(self, name: str) -> bytes | None:
        """The file that the model calls ``name``; None when it is not there. Names from another PC, with its folders,
        are looked for by their last part next to the model. Nothing outside the model's folder is ever read."""
        name = unquote(name.strip().strip('"')).replace("\\", "/")
        name = re.sub(r"^file:/*", "/", name)
        last = name.rsplit("/", 1)[-1]
        for relative in (name, last):
            if (not relative or relative.startswith("/") or "\0" in relative or ":" in relative
                    or ".." in relative.split("/")):
                continue
            try:
                path = (self.folder / relative).resolve()
                if self.folder in path.parents and path.is_file():
                    return self._read(path)
            except OSError:
                continue
        return None

    def _read(self, path: Path) -> bytes:
        if path not in self.used:
            self.used.append(path)
            self.size += path.stat().st_size
            if self.size > MAX_BYTES:
                raise ValueError(f"the model's files are larger than {MAX_BYTES // 1_000_000} MB: export it with less "
                                 "detail or smaller textures")
        return path.read_bytes()


def metres(units: str) -> float:
    """The metres in one of ``units``."""
    try:
        value = UNITS[units] if units in UNITS else float(units)
    except ValueError:
        value = 0.0
    if not 1e-6 <= value <= 1e6:
        raise ValueError(f"{units!r} is not a unit: use {', '.join(UNITS)}, or the metres in one unit")
    return value


def unit_name(value: float) -> str:
    """A unit of so many metres."""
    return next((k for k, v in UNITS.items() if math.isclose(v, value, rel_tol=1e-4)), f"{value:.9g}")


def guess_units(longest: float) -> str:
    """The likely unit of a model of a building or a garden whose longest side is this many units."""
    return "m" if longest < 200 else "cm" if longest < 4000 else "mm"


def linear(rgb) -> np.ndarray:
    """sRGB in 0 to 1 to linear."""
    c = np.clip(np.nan_to_num(np.asarray(rgb, np.float64)), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def paint(rgb, alpha: float = 1.0, texture: tuple[bytes, str] | None = None, by: str = "") -> Material:
    """A material from what OBJ, DAE and 3MF say: an sRGB colour and an opacity, or a texture. Some programs write 0
    for "not transparent"; nobody exports what cannot be seen. ``by``: the program, as the file names it: Blender's
    colours in OBJ and DAE are linear."""
    rgb = np.clip(rgb, 0.0, 1.0) if "blender" in by.lower() else linear(rgb)
    alpha = float(alpha) if 0.0 < alpha < 1.0 else 1.0
    data, mode = texture or (b"", "OPAQUE")
    return Material((*(float(v) for v in ([1.0, 1.0, 1.0] if data else rgb)), alpha), data,
                    "BLEND" if alpha < 1.0 else mode)


def picture(files: Files, model: Model, name: str) -> tuple[bytes, str] | None:
    """The texture the model calls ``name``, and its alpha mode; None, and a note, when it cannot be used."""
    data, short = files.named(name), re.split(r"[/\\]", name.strip())[-1][:80]
    if data is None:
        model.problem(f"the texture {short} is not next to the model, so it is shown without it")
        return None
    return embedded(model, data, short)


def embedded(model: Model, data: bytes, name: str = "") -> tuple[bytes, str] | None:
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data), formats=PICTURES) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("too large")
            clear = "A" in image.getbands() or "transparency" in image.info
            image = image.convert("RGBA" if clear else "RGB")
        mode = "OPAQUE"
        if clear:
            alpha = np.asarray(image.getchannel("A"))
            if alpha.min() < 250:       # Leaves and fences are all or nothing; glass is in between.
                mode = "BLEND" if ((alpha > 8) & (alpha < 247)).mean() > 0.02 else "MASK"
            else:
                image = image.convert("RGB")
        image.thumbnail((MAX_TEXTURE, MAX_TEXTURE), Image.LANCZOS)
        out = io.BytesIO()
        image.save(out, *(("PNG",) if image.mode == "RGBA" else ("JPEG",)), quality=92)
        return out.getvalue(), mode
    except (OSError, ValueError, SyntaxError, struct.error, Image.DecompressionBombError) as error:
        model.problem(f"the texture {name} cannot be used ({error}), so the model is shown without it")
        return None


def triangulate(points: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Polygons to triangles: ``points`` (n, 3), one polygon after the other, of ``sizes`` corners. Returns rows of
    ``points``, three for each triangle. Hollow (concave) polygons keep their shape."""
    sizes = np.asarray(sizes, np.int64)
    first = np.cumsum(sizes) - sizes
    check_triangles(int(np.maximum(sizes - 2, 0).sum()))
    out = [(first[sizes == 3][:, None] + [0, 1, 2]).ravel()]
    quads = first[sizes == 4]
    if len(quads):
        p = points[quads[:, None] + np.arange(4)]
        side = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])
        folded = (side[0] * side[1]).sum(axis=1) < 0
        out.append((quads[:, None] + np.where(folded[:, None], [1, 2, 3, 1, 3, 0], [0, 1, 2, 0, 2, 3])).ravel())
    for at, n in zip(first[sizes > 4].tolist(), sizes[sizes > 4].tolist()):
        out.append(at + _ears(points[at:at + n]))
    return np.concatenate(out).astype(np.int64)


def _ears(p: np.ndarray) -> np.ndarray:
    """One polygon of 5 corners or more cut into triangles, an ear at a time."""
    n = len(p)
    ahead = np.roll(p, -1, axis=0)
    normal = np.cross(p - p[0], ahead - p[0]).sum(axis=0)
    drop = int(np.argmax(np.abs(normal)))
    u, v = [(1, 2), (2, 0), (0, 1)][drop]
    flat = np.c_[p[:, u], p[:, v]] * [1.0 if normal[drop] >= 0 else -1.0, 1.0]

    def turn(a, b, c):
        return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
    fan = np.arange(1, n - 1)
    if n > 2000 or (turn(flat, np.roll(flat, -1, axis=0), np.roll(flat, -2, axis=0)) >= 0).all():
        return np.c_[np.zeros(n - 2, int), fan, fan + 1].ravel()
    left, out = list(range(n)), []
    while len(left) > 3:
        best = None
        for k in range(len(left)):
            a, b, c = left[k - 1], left[k], left[(k + 1) % len(left)]
            area = turn(flat[a], flat[b], flat[c])
            if area <= 0:
                continue
            rest = flat[[i for i in left if i not in (a, b, c)]]
            rest = rest[~((rest == flat[a]).all(1) | (rest == flat[b]).all(1) | (rest == flat[c]).all(1))]
            if not ((turn(flat[a], flat[b], rest) >= 0) & (turn(flat[b], flat[c], rest) >= 0)
                    & (turn(flat[c], flat[a], rest) >= 0)).any():
                best = k
                break
        if best is None:                # Corners in a line, or a polygon that crosses itself.
            best = min(range(len(left)), key=lambda k: abs(turn(flat[left[k - 1]], flat[left[k]],
                                                                flat[left[(k + 1) % len(left)]])))
        out += [left[best - 1], left[best], left[(best + 1) % len(left)]]
        left.pop(best)
    return np.array(out + left)


def moved(part: Part, matrix: np.ndarray) -> Part:
    """``part`` moved by a 4 x 4 matrix for column vectors; a mirrored one keeps its outside outside."""
    turn = matrix[:3, :3]
    points, normals = part.points @ turn.T + matrix[:3, 3], part.normals
    mirrored = np.linalg.det(turn) < 0
    if normals is not None:
        try:
            normals = normals @ np.linalg.inv(turn)
        except np.linalg.LinAlgError:   # Flattened: its normals are made anew.
            normals = None
    new = Part(points, part.material, normals, part.uv, part.colors)
    if mirrored:
        order = np.arange(len(points)).reshape(-1, 3)[:, ::-1].ravel()
        for name in ("points", "normals", "uv", "colors"):
            if getattr(new, name) is not None:
                setattr(new, name, getattr(new, name)[order])
    return new


def _finished(part: Part) -> Part:
    """With a normal of length 1 at every corner, the winding that agrees with them, and no empty triangles."""
    p = part.points.reshape(-1, 3, 3)
    flat = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    size = np.linalg.norm(flat, axis=1)
    keep = np.isfinite(size) & (size > 0)
    corners = (np.flatnonzero(keep)[:, None] * 3 + [0, 1, 2])
    flat = np.repeat(flat[keep] / size[keep, None], 3, axis=0).reshape(-1, 3, 3)
    normals = flat
    if part.normals is not None:
        given = part.normals[corners]
        length = np.linalg.norm(given, axis=2, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            normals = np.where(np.isfinite(length) & (length > 1e-12), given / length, flat)
        back = (normals * flat).sum(axis=(1, 2)) < 0
        corners[back], normals[back] = corners[back][:, ::-1], normals[back][:, ::-1]
    rows = corners.ravel()
    return Part(part.points[rows], part.material, normals.reshape(-1, 3),
                None if part.uv is None else np.nan_to_num(part.uv[rows]),
                None if part.colors is None else np.clip(np.nan_to_num(part.colors[rows]), 0.0, 1.0))


def _joined(parts: list[Part]) -> list[Part]:
    """One part for each material that looks the same."""
    groups: dict[tuple, list[Part]] = {}
    for part in parts:
        m = part.material
        key = (m.color, m.texture, m.alpha, m.cutoff, m.wrap, part.uv is None, part.colors is None)
        groups.setdefault(key, []).append(part)
    return [Part(*(np.concatenate([p.points for p in same]), same[0].material),
                 *(None if getattr(same[0], name) is None else np.concatenate([getattr(p, name) for p in same])
                   for name in ("normals", "uv", "colors"))) for same in groups.values()]


def read(files: Files) -> Model:
    """The model in a file, as it is there."""
    from engine.mesh.model_readers import READERS
    suffix = files.path.suffix.lower()
    if suffix not in READERS:
        raise ValueError(OTHERS.get(suffix, "{} files cannot be imported. Export the model as GLB, DAE or OBJ from the "
                                            "program that made it").format(suffix or "These")
                         + f". Aertak reads {', '.join(s[1:].upper() for s in READERS)}.")
    try:
        with np.errstate(all="ignore"):
            model = READERS[suffix](files)
    except ValueError as error:
        raise ValueError(f"{files.path.name}: {error}") from error
    except (KeyError, IndexError, TypeError, AttributeError, struct.error, OverflowError, RecursionError, MemoryError,
            NotImplementedError, RuntimeError, EOFError, ParseError, zipfile.BadZipFile) as error:
        raise ValueError(f"{files.path.name} is damaged or not a real {suffix[1:].upper()} file "
                         f"({type(error).__name__}: {error})") from error
    if not model.parts:
        raise ValueError(f"{files.path.name} has no surfaces in it: only lines, points or nothing at all")
    return model


def convert(files: Files, folder: Path, units: str = "", up: str = "") -> dict:
    """Write ``folder/model.glb`` from a model's file; what placed.json says about it, and ``problems``.
    ``units`` and ``up``: what the user says they are, over what the file says."""
    from engine.survey.engine import replace_file
    if up not in ("", "y", "z"):
        raise ValueError("the up axis is y or z")
    if units:
        metres(units)
    model = read(files)
    up_from = "user" if up else "file" if model.up else "guess"
    up = up or model.up or model.likely_up
    parts = [_finished(p) for p in _joined(model.parts)]
    parts = [p for p in parts if len(p.points)]
    if not parts:
        raise ValueError(f"{files.path.name} has only empty triangles")
    if up == "y":                       # (x, y up, z towards the viewer) is (east, up, -north).
        parts = [moved(p, np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])) for p in parts]
    low = np.min([p.points.min(axis=0) for p in parts], axis=0)
    high = np.max([p.points.max(axis=0) for p in parts], axis=0)
    units_from = "user" if units else "file" if model.units else "guess"
    units = units or model.units or guess_units(float((high - low).max()))
    size = (high - low) * metres(units)
    if not np.isfinite(size).all() or not 1e-3 <= size.max() <= 1e5:
        raise ValueError(f"{files.path.name} would be {size.max():.3g} m large: choose another unit "
                         f"({', '.join(UNITS)})")
    base = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
    for part in parts:
        part.points = (part.points - base) * metres(units)
    new = write_model_glb(Path(folder) / f"{placed.GLB}.part", parts)
    if not replace_file(new, Path(folder) / placed.GLB):
        new.unlink(missing_ok=True)
        raise PermissionError(f"{placed.GLB} is in use by another program")
    return {"units": units, "units_from": units_from, "up": up, "up_from": up_from,
            "size": [round(float(v), 4) for v in size], "triangles": sum(len(p.points) for p in parts) // 3,
            "problems": model.problems}


def import_model(path: Path, chunk_folder: Path, name: str = "", units: str = "", up: str = "",
                 **where) -> tuple[placed.Placed, list[str]]:
    """Bring the model in ``path`` into a chunk, with a copy of its files. ``where``: more fields of placed.json."""
    files = Files(path)
    if not files.path.is_file():
        raise ValueError(f"there is no file {path}")
    name = " ".join(name.split())[:80] or files.path.stem[:80]
    folder = placed.new_folder(chunk_folder, name)
    try:
        about = convert(files, folder, units, up)
        problems = about.pop("problems")
        for used in files.used:
            copy = folder / placed.ORIGINAL / used.relative_to(files.folder)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(used, copy)
        new = placed.Placed(id=folder.name, name=name, source=files.path.name,
                            format=files.path.suffix[1:].lower(), created=time.time(), **about, **where)
        placed.save(folder, new)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)       # Only our own copy.
        raise
    return new, problems


def convert_again(folder: Path, units: str = "", up: str = "") -> placed.Placed:
    """Another unit or up axis for a model that was imported; what is not given stays as it is."""
    was = placed.load(folder)
    source = Path(folder) / placed.ORIGINAL / was.source
    if was.source != Path(was.source).name or not source.is_file():
        raise ValueError(f"the original of {was.name} is not there any more")
    about = convert(Files(source), folder, units or was.units, up or was.up)
    about.pop("problems")
    if not units:
        about["units_from"] = was.units_from
    if not up:
        about["up_from"] = was.up_from
    return placed.change(folder, **about)
