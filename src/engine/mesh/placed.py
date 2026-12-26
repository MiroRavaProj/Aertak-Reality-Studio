"""3D models placed in a project (#160), for example a planned house: where their files are and what
``placed.json`` holds. No GPU, and no readers of 3D formats: those are in :mod:`engine.mesh.models`.

Each placed model has a folder of its own in the project's chunk, ``chunks/<chunk>/placed/<id>/``:

- ``original/``: the file it was imported from, as it was, with the materials and textures it names;
- ``model.glb``: the same model converted: glTF, y up as (east, up, -north), in metres, the middle of its base at
  (0, 0, 0). ``scale``, ``heading_deg`` and ``position`` are not in it;
- ``placed.json``: the fields of :class:`Placed`.

A point p of the model (east, north, up, in metres) stands at ``position + turn(heading_deg) * scale * p``: see
:func:`matrix`."""
from __future__ import annotations

import json
import math
import os
import re
import threading
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

FOLDER, FILE, GLB, ORIGINAL = "placed", "placed.json", "model.glb", "original"
LOCAL = "local"                 # The crs of a model whose photos had no GPS, as in survey.json.
_told: set[Path] = set()        # Files that cannot be read, said once: the list is asked for all the time.
CHANGEABLE = ("name", "position", "heading_deg", "scale", "visible")


@dataclass
class Placed:
    id: str                     # The folder's name.
    name: str
    source: str = ""            # The original's file name, in ``original/``.
    format: str = ""            # Its format, e.g. "obj".
    units: str = "m"            # The original's unit: a key of models.UNITS, or the metres in one.
    units_from: str = "file"    # Who said so: "file", "guess" or "user".
    up: str = "y"               # The original's up axis, "y" or "z",
    up_from: str = "file"       # and who said so.
    size: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])  # East, north, up in metres, before ``scale``.
    triangles: int = 0
    position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])  # Of the middle of its base, z up.
    heading_deg: float = 0.0    # Clockwise seen from above; at 0 the model's north is the scene's.
    scale: float = 1.0          # On top of ``units``. Without GPS: units of the scene to a metre of the model.
    visible: bool = True
    # What ``position`` is in. With GPS {"crs": "EPSG:32632"}: easting, northing and height in metres. Without,
    # {"crs": "local", "alignment": "alignment-1"}: the own units of the models trained on that alignment.
    frame: dict = field(default_factory=lambda: {"crs": LOCAL, "alignment": ""})
    created: float = 0.0
    version: int = 1


def placed_folder(chunk_folder: Path) -> Path:
    return Path(chunk_folder) / FOLDER


def folder_of(chunk_folder: Path, placed_id: str) -> Path:
    """The folder of a placed model; ValueError when there is none."""
    folder = placed_folder(chunk_folder) / placed_id
    if placed_id != Path(placed_id).name or not (folder / FILE).is_file():
        raise ValueError(f"no placed model {placed_id!r}")
    return folder


def load(folder: Path) -> Placed:
    """The placed model in ``folder``; ValueError when its placed.json cannot be used."""
    folder = Path(folder)
    try:
        data = json.loads((folder / FILE).read_text(encoding="utf-8-sig"))
        known = {f.name for f in fields(Placed)}
        placed = Placed(**{**{k: v for k, v in data.items() if k in known}, "id": folder.name})
        placed.frame = {"crs": str(placed.frame["crs"]), **placed.frame}
        _check(placed)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise ValueError(f"{folder / FILE} cannot be read: {error}") from None
    return placed


def save(folder: Path, placed: Placed) -> None:
    """Write placed.json so that a reader never sees half of it."""
    from engine.survey.engine import replace_file
    _check(placed)
    path = Path(folder) / FILE
    tmp = path.with_name(f"{FILE}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(asdict(placed), indent=1), encoding="utf-8")
    if not replace_file(tmp, path):
        tmp.unlink(missing_ok=True)
        raise PermissionError(f"{path} is in use by another program")


def change(folder: Path, **values) -> Placed:
    """Set some fields of a placed model as it is on disk now, so that two programs may change different ones."""
    placed = load(folder)
    for key, value in values.items():
        if key not in {f.name for f in fields(Placed)} - {"id", "version"}:
            raise ValueError(f"a placed model has no {key!r}")
        setattr(placed, key, value)
    save(folder, placed)
    return placed


def list_placed(chunk_folder: Path) -> list[Placed]:
    """The placed models of a chunk, the oldest first. One that cannot be read is left out, and said."""
    out = []
    for path in placed_folder(chunk_folder).glob(f"*/{FILE}"):
        try:
            out.append(load(path.parent))
        except ValueError as error:
            if path not in _told:
                _told.add(path)
                print(f"[placed] {error}", flush=True)
    return sorted(out, key=lambda p: (p.created, p.id))


def new_folder(chunk_folder: Path, name: str) -> Path:
    """An empty folder for a new placed model. Making it is what takes the id."""
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:30] or "model"
    if re.fullmatch(r"con|prn|aux|nul|com\d|lpt\d", base):
        base += "-model"
    n = 1
    while True:
        folder = placed_folder(chunk_folder) / (base if n == 1 else f"{base}-{n}")
        try:
            folder.mkdir(parents=True)
            return folder
        except FileExistsError:
            n += 1


def matrix(xyz, heading_deg: float, scale: float) -> np.ndarray:
    """4 x 4, for column vectors: from the model's (east, north, up) metres to the frame ``xyz`` is in."""
    a = math.radians(heading_deg)
    out = np.eye(4)
    out[:3, :3] = scale * np.array([[math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0],
                                    [0.0, 0.0, 1.0]])
    out[:3, 3] = xyz
    return out


def in_scene(placed: Placed, frame: dict, alignment: str) -> tuple[np.ndarray, float] | None:
    """Where the placed model stands, (x, y, z) and heading, in the scene of a model trained on ``alignment``, whose
    survey.json says ``frame``. None when that cannot be known: without GPS, another alignment has other units."""
    crs, here = placed.frame["crs"], (frame or {}).get("crs") or LOCAL
    if crs == LOCAL or here == LOCAL:
        same = crs == here and placed.frame.get("alignment") == alignment
        return (np.array(placed.position, float), placed.heading_deg) if same else None
    xyz, heading = np.array(placed.position, float), placed.heading_deg
    if crs != here:                       # The photos now lie mostly in the next UTM zone.
        from engine.frontend.geo import parse_utm, utm_to_wgs84, wgs84_to_utm
        was, now = parse_utm(crs), parse_utm(here)
        if was is None or now is None:
            return None
        a = math.radians(heading)
        ahead = xyz[:2] + 100.0 * np.array([math.sin(a), math.cos(a)])
        start, end = (np.array(wgs84_to_utm(*utm_to_wgs84(e, n, *was), *now)) for e, n in (xyz[:2], ahead))
        xyz[:2] = start
        heading = math.degrees(math.atan2(*(end - start))) % 360.0
    return xyz - np.asarray(frame["origin"], float), heading


def from_scene(xyz, frame: dict, alignment: str) -> dict:
    """The ``position`` and ``frame`` to save for a point (x, y, z) of such a scene."""
    crs = (frame or {}).get("crs") or LOCAL
    if crs == LOCAL:
        return {"position": [float(v) for v in xyz], "frame": {"crs": LOCAL, "alignment": alignment}}
    return {"position": [float(v) + float(o) for v, o in zip(xyz, frame["origin"])], "frame": {"crs": crs}}


def _check(placed: Placed) -> None:
    numbers = [*placed.position, placed.heading_deg, placed.scale]
    if len(placed.position) != 3 or not all(math.isfinite(float(v)) for v in numbers):
        raise ValueError("the position is three numbers, the heading and the scale one each")
    if not 1e-6 <= placed.scale <= 1e6:
        raise ValueError("the scale is between 0.000001 and 1000000")
    if not isinstance(placed.visible, bool):
        raise ValueError("visible is true or false")
    placed.position = [float(v) for v in placed.position]
    placed.heading_deg, placed.scale = float(placed.heading_deg) % 360.0, float(placed.scale)
    placed.name = " ".join(str(placed.name).split())[:80] or placed.id
