# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The faces of 360° panoramas, cut from the original files when training reads them (#57).

A survey writes no picture for a panorama's faces. Beside the training pictures, ``panoramas.json``
(:data:`engine.sfm.cube.BELOW_FILE`) says where each panorama's own file is and how large its faces
are; a face is cut from it, with one area filter and one cubic resample (:func:`engine.sfm.cube.cut`),
the first time it is asked for. All the faces of a panorama are cut at once, from one decode, and
each is handed out once and then forgotten: the training targets keep their own copies.

Projects from before, whose faces are files, read the files as always."""
from __future__ import annotations

import json
import threading
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from engine.sfm import cube


def _stamp(image_dir: Path) -> int:
    try:
        return (Path(image_dir) / cube.BELOW_FILE).stat().st_mtime_ns
    except OSError:
        return 0


@dataclass(frozen=True)
class Source:
    path: Path  # The panorama's own file.
    size: int  # Pixels of its faces, as its camera says.


def sources(image_dir: Path) -> dict[str, Source]:
    """The panoramas of a scene whose faces are cut when read, by working name (``a/b.360.jpg``)."""
    try:
        data = json.loads((Path(image_dir) / cube.BELOW_FILE).read_text(encoding="utf-8"))
        return {name: Source(Path(entry["path"]), int(entry["size"]))
                for name, entry in data.get("sources", {}).items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def parts(image_dir: Path) -> dict[str, cube.Place]:
    """The part-sphere panoramas of a scene, by working name: where each lies on the sphere."""
    return _parts(str(image_dir), _stamp(image_dir))


@lru_cache(maxsize=16)
def _parts(image_dir: str, stamp: int) -> dict[str, cube.Place]:
    try:
        data = json.loads((Path(image_dir) / cube.BELOW_FILE).read_text(encoding="utf-8"))
        return {name: cube.Place(int(v[0]), int(v[1]), tuple(int(x) for x in v[2:6]))
                for name, v in data.get("parts", {}).items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        return {}


@lru_cache(maxsize=64)
def _shown(where: cube.Place, size: int) -> np.ndarray:
    return cube.covered(where, size, size / 2, cube.turns(cube.MAX_SETS))


def shown_in(image_dir: Path, photo: str, size: int, face: int) -> np.ndarray | None:
    """(size, size): the pixels of a face of a part-sphere panorama that show it; None for one of the whole sphere."""
    where = parts(image_dir).get(photo)
    return None if where is None else _shown(where, size)[face]


def write(image_dir: Path, hide_below: float | None = None, add: dict[str, Source] | None = None,
          places: dict[str, cube.Place] | None = None) -> None:
    """Merge into a scene's ``panoramas.json``: the part hidden below, panoramas whose faces are cut when read,
    and where part-sphere panoramas lie (training ignores what they do not show)."""
    path = Path(image_dir) / cube.BELOW_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if hide_below is not None and hide_below > 0:
        data["hide_below"] = float(hide_below)
    if add:
        data.setdefault("sources", {}).update(
            {name: {"path": str(s.path), "size": int(s.size)} for name, s in add.items()})
    if places:
        data.setdefault("parts", {}).update(
            {name: [p.wide, p.high, *p.box] for name, p in places.items() if not p.whole})
    if data:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")


# Host memory of one cut beyond the faces it gives, per pixel of the whole sphere: measured 30-36 bytes on Big Sur's
# 7680 x 3840 panoramas (about 1 GB), with one face set and with two.
CUT_BYTES_PER_PIXEL = 40
# Cuts at the same time: OpenCV already spreads one over the cores, and two cut as fast as sixteen (Big Sur: 0.67 s a
# panorama against 0.74 s), so more only cost memory. One when the RAM free is short of four cuts.
MOST_CUTTING = 2
# Panoramas cut and not yet all handed out: training asks for a panorama's faces one after the other, the viewer for
# one face at a time; the oldest beyond these are dropped, and cut again if asked for.
MOST_KEPT = 4

_cutting: threading.Semaphore | None = None
_cutting_lock = threading.Lock()


def _cut_slot(sphere_pixels: int) -> threading.Semaphore:
    """Who may cut now: :data:`MOST_CUTTING` at a time, one when memory is short (decided at the first cut)."""
    global _cutting
    with _cutting_lock:
        if _cutting is None:
            from engine.common import ram
            free = ram.free_ram_bytes()
            short = free is not None and free < 4 * MOST_CUTTING * CUT_BYTES_PER_PIXEL * sphere_pixels
            _cutting = threading.Semaphore(1 if short else MOST_CUTTING)
        return _cutting


class _Cut:
    """One panorama's faces while some of them have not been handed out."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.faces: list[np.ndarray] | None = None
        self.taken: set[int] = set()


class FaceCutter:
    """Faces of a scene's panoramas, cut once per panorama for all its face sets (:func:`engine.sfm.cube.turns`)."""

    def __init__(self, image_dir: Path, sets: int = 1) -> None:
        self.stamp = _stamp(image_dir)
        self.found = sources(image_dir)
        self.sets = sets
        self._lock = threading.Lock()
        self._cuts: OrderedDict[str, _Cut] = OrderedDict()
        self._maps: dict = {}

    def face(self, name: str) -> np.ndarray | None:
        """The face ``name`` (``a/b.360.jpg/s1/front.jpg``) as BGR bytes, or None when it is no face of a
        panorama cut here."""
        photo, face = cube.split_name(name)
        source = self.found.get(photo)
        if face is None or source is None:
            return None
        with self._lock:
            if face >= 6 * self.sets:  # Asked for a set beyond those cut so far: cut them all from now on.
                self.sets = face // 6 + 1
                self._cuts.clear()
            sets = self.sets
            cut = self._cuts.setdefault(photo, _Cut())
            while len(self._cuts) > MOST_KEPT:
                self._cuts.popitem(last=False)
        with cut.lock:
            if cut.faces is None:
                where = cube.place(source.path)
                with _cut_slot(where.wide * where.high):
                    cut.faces = cube.cut(cube.read_sphere(source.path), source.size, source.size / 2, self._maps,
                                         sets)
            out = cut.faces[face]
            cut.taken.add(face)
            if len(cut.taken) == len(cut.faces):
                with self._lock:
                    if self._cuts.get(photo) is cut:
                        del self._cuts[photo]
        return out

    def forget(self) -> None:
        """Drop what was cut and not asked for."""
        with self._lock:
            self._cuts.clear()


_cutters: dict[str, FaceCutter] = {}
_cutters_lock = threading.Lock()


def cutter(image_dir: Path, sets: int = 1) -> FaceCutter:
    """The scene's cutter; ``sets``: the face sets training will ask for, all cut from one decode."""
    key = str(Path(image_dir).resolve())
    with _cutters_lock:
        found = _cutters.get(key)
        if found is None or found.stamp != _stamp(image_dir):  # A new alignment wrote the scene again.
            found = _cutters[key] = FaceCutter(Path(image_dir), sets)
        elif sets > found.sets:
            found.sets = sets
            found.forget()
        return found


def face(image_dir: Path, name: str) -> np.ndarray | None:
    """The face ``name`` of a panorama of this scene, cut from its file; None when it is not one."""
    if cube.split_name(name)[1] is None:
        return None
    return cutter(image_dir).face(name)


def forget(image_dir: Path) -> None:
    """Drop the faces cut and not asked for (after loading the targets)."""
    with _cutters_lock:
        found = _cutters.get(str(Path(image_dir).resolve()))
    if found is not None:
        found.forget()
