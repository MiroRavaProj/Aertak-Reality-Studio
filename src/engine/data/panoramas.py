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
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from engine.sfm import cube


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


def write(image_dir: Path, hide_below: float | None = None, add: dict[str, Source] | None = None) -> None:
    """Merge into a scene's ``panoramas.json``: the part hidden below, and panoramas whose faces are cut when read."""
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
    if data:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")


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
        self._cuts: dict[str, _Cut] = {}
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
        with cut.lock:
            if cut.faces is None:
                cut.faces = cube.cut(cube.read(source.path), source.size, source.size / 2, self._maps, sets)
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


def _stamp(image_dir: Path) -> int:
    try:
        return (Path(image_dir) / cube.BELOW_FILE).stat().st_mtime_ns
    except OSError:
        return 0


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
