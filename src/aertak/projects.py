"""Projects on disk.

A project is a folder: ``Name.aertak`` (a small JSON file), ``photos/``, and per chunk an
alignment or more and the models trained from them, each in a folder of its own with an
``item.json``. Alignments and models are found by looking, so none is lost with the file."""
from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
from functools import lru_cache
from pathlib import Path

from aertak import trash
from aertak.config import read_json, write_json

SUFFIX = ".aertak"
FORMAT = "aertak-project"
ALIGNMENT, MODEL = "alignment", "model"
QUEUED, RUNNING, DONE, FAILED, STOPPED = "queued", "running", "done", "failed", "stopped"
BUSY = (QUEUED, RUNNING)


def safe_name(name: str) -> str:
    """``name`` as a folder name."""
    clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", str(name))
    clean = re.sub(r"\s+", " ", clean).strip(" .")[:80]
    if re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)", clean):
        clean += " project"
    return clean


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:30]


def inside(folder: Path, relative: str) -> Path:
    """``folder/relative``; ValueError when it leads out of ``folder``.

    Windows forms (drive letters, ``\\`` separators) are refused on every platform: an archive
    or request made on one system is unpacked on another, so the check cannot follow the host's."""
    if re.match(r"^[a-zA-Z]:", relative) or re.search(r"(^|[/\\])\.\.([/\\]|$)", relative):
        raise ValueError("that path is outside the project")
    base = Path(folder).resolve()
    path = (base / relative).resolve()
    if path != base and base not in path.parents:
        raise ValueError("that path is outside the project")
    return path


class Project:
    def __init__(self, file: Path, data: dict) -> None:
        self.file, self.data = Path(file), data

    @property
    def folder(self) -> Path:
        return self.file.parent

    @property
    def id(self) -> str:
        return self.data["id"]

    @property
    def name(self) -> str:
        return self.data["name"]

    @property
    def chunks(self) -> list[dict]:
        return self.data["chunks"]

    @classmethod
    def _new(cls, file: Path, name: str, source: str) -> "Project":
        return cls(file, {"format": FORMAT, "version": 1, "id": uuid.uuid4().hex[:12], "name": name,
                          "source": source, "created": time.time(), "chunks": [], "labels": {}})

    @classmethod
    def create(cls, name: str, parent: Path, source: str = "studio") -> "Project":
        """A new project folder under ``parent``; a number is added when the name is taken."""
        name = safe_name(name)
        if not name:
            raise ValueError("the project needs a name")
        folder, n = Path(parent) / name, 1
        while folder.exists() and any(folder.iterdir()):
            n += 1
            folder = Path(parent) / f"{name} {n}"
        (folder / "photos").mkdir(parents=True, exist_ok=True)
        project = cls._new(folder / f"{folder.name}{SUFFIX}", folder.name, source)
        project.add_chunk()
        return project

    @classmethod
    def open(cls, path: Path) -> "Project":
        """The project in the file or folder ``path``."""
        path = Path(path)
        if path.is_dir():
            files = sorted(path.glob(f"*{SUFFIX}"))
            if not files:
                raise ValueError(f"no project in {path}")
            path = files[0]
        data = read_json(path)
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise ValueError(f"{path.name} is not an Aertak project")
        return cls(path.resolve(), data)

    @classmethod
    def adopt(cls, path: Path) -> "Project":
        """A project around a survey made before projects existed; its files stay where they are."""
        folder = Path(path) if Path(path).is_dir() else Path(path).parent
        if any(folder.glob(f"*{SUFFIX}")):
            return cls.open(folder)
        report = read_json(folder / "survey.json")
        if not isinstance(report, dict) or not (folder / "_survey" / "alignment.json").is_file():
            raise ValueError(f"{folder.name} holds no finished survey")
        folder = folder.resolve()
        name = folder.name.removesuffix("_survey")
        project = cls._new(folder / f"{safe_name(name)}{SUFFIX}", name, "import")
        chunk = project.add_chunk()
        sources = [f for f in report.get("folders") or [report.get("folder", "")] if f]
        chunk["photos"] = [{"folder": str(f), "kept": True,
                            "count": int(report.get("photos", 0)) if k == 0 else 0}
                           for k, f in enumerate(sources)]
        took = round(sum(v for v in (report.get("timings") or {}).values()
                         if isinstance(v, (int, float))), 1)
        align = project.new_item(chunk["id"], ALIGNMENT, "Alignment")
        align.update(state=DONE, place=str(folder), photos=report.get("photos", 0),
                     registered=report.get("registered", 0), tiles=len(report.get("tiles") or []),
                     crs=(report.get("frame") or {}).get("crs", ""),
                     steps=[{"step": "align", "tool": report.get("aligner", "global"), "state": DONE,
                             "settings": {}, "seconds": took}])
        project.save_item(align)
        tifs = sorted(p.name for p in folder.glob("*.tif"))
        for ply in sorted(folder.glob("*.model.ply")):
            model = project.new_item(chunk["id"], MODEL, "Imported")
            model.update(state=DONE, alignment=align["id"], model=str(ply), ortho=tifs,
                         splats=report.get("splats", 0), ortho_place=str(folder))
            project.save_item(model)
        project.save()
        return project

    def save(self) -> None:
        write_json(self.file, self.data)

    def add_chunk(self, name: str = "") -> dict:
        n = 1 + max((int(c["id"].split("-")[1]) for c in self.chunks), default=0)
        chunk = {"id": f"chunk-{n}", "name": name or f"Chunk {n}", "photos": []}
        self.chunks.append(chunk)
        self.chunk_folder(chunk["id"]).mkdir(parents=True, exist_ok=True)
        self.save()
        return chunk

    def chunk(self, chunk_id: str = "") -> dict:
        for chunk in self.chunks:
            if not chunk_id or chunk["id"] == chunk_id or chunk["name"].lower() == chunk_id.lower():
                return chunk
        raise ValueError(f"{self.name} has no chunk {chunk_id!r}")

    def chunk_folder(self, chunk_id: str) -> Path:
        return inside(self.folder / "chunks", chunk_id)

    def photo_folders(self, chunk_id: str) -> list[Path]:
        return [Path(p["folder"]) if p.get("kept") else inside(self.folder, p["folder"])
                for p in self.chunk(chunk_id)["photos"]]

    def photo_count(self, chunk_id: str) -> int:
        return sum(int(p.get("count", 0)) for p in self.chunk(chunk_id)["photos"])

    def new_item(self, chunk_id: str, kind: str, label: str = "") -> dict:
        """A folder for a new alignment or model, with a number no other ever had."""
        word = "alignment" if kind == ALIGNMENT else "gs"
        base, chunk = self.chunk_folder(chunk_id), self.chunk(chunk_id)
        taken = [int(m[1]) for p in (base.iterdir() if base.is_dir() else ())
                 if (m := re.match(rf"{word}-(\d+)", p.name))]
        n = max([*taken, int(chunk.get(f"last_{word}", 0))]) + 1
        chunk[f"last_{word}"] = n
        self.save()
        name = f"{word}-{n}" + (f"-{slug(label)}" if kind == MODEL and slug(label) else "")
        (base / name).mkdir(parents=True)
        item = {"id": name, "chunk": chunk_id, "kind": kind, "number": n, "label": label,
                "state": QUEUED, "created": time.time(), "steps": []}
        self.save_item(item)
        return item

    def item_folder(self, chunk_id: str, item_id: str) -> Path:
        return inside(self.chunk_folder(chunk_id), item_id)

    def save_item(self, item: dict) -> None:
        folder = self.item_folder(item["chunk"], item["id"])
        if folder.is_dir():
            write_json(folder / "item.json", {k: v for k, v in item.items()
                                              if k not in ("chunk", "name", "star")})

    def items(self, chunk_id: str = "") -> list[dict]:
        """The alignments, then the models, of a chunk (or of all)."""
        out = []
        for chunk in self.chunks:
            if chunk_id and chunk["id"] != chunk_id:
                continue
            for path in self.chunk_folder(chunk["id"]).glob("*/item.json"):
                item = read_json(path)
                if isinstance(item, dict) and item.get("id") == path.parent.name:
                    out.append(self._labelled(item, chunk["id"]))
        return sorted(out, key=lambda i: (i["chunk"], i["kind"] != ALIGNMENT, i["number"]))

    def _labelled(self, item: dict, chunk_id: str) -> dict:
        word = "Alignment" if item["kind"] == ALIGNMENT else "GS"
        label = self.data["labels"].get(f"{chunk_id}/{item['id']}", {})
        item["chunk"] = chunk_id
        item["name"] = label.get("name") or f"{word} {item['number']}"
        item["star"] = bool(label.get("star"))
        return item

    def item(self, chunk_id: str, item_id: str) -> dict:
        item = read_json(self.item_folder(chunk_id, item_id) / "item.json") if item_id else None
        if not isinstance(item, dict):
            raise ValueError(f"no {item_id!r} in {self.name}")
        return self._labelled(item, chunk_id)

    def label(self, chunk_id: str, item_id: str, **values) -> None:
        self.data["labels"].setdefault(f"{chunk_id}/{item_id}", {}).update(values)
        self.save()

    def alignment_folder(self, item: dict) -> Path:
        return Path(item["place"]) if item.get("place") else self.item_folder(item["chunk"], item["id"])

    def model_file(self, item: dict) -> Path:
        if item.get("model"):
            return Path(item["model"])
        return self.item_folder(item["chunk"], item["id"]) / "model.ply"

    def ortho_folder(self, item: dict) -> Path:
        """Where the item's orthophoto is: its own, else the one it was imported with."""
        own = self.item_folder(item["chunk"], item["id"]) / "ortho"
        return Path(item["ortho_place"]) if item.get("ortho_place") and not own.is_dir() else own

    def rasters(self, item: dict) -> dict[str, list[Path]]:
        """The GeoTIFFs of a model: its orthophoto (``ortho``) and its surface model (``dsm``),
        without one that is being made just now."""
        places = [self.item_folder(item["chunk"], item["id"]) / "ortho"]
        if item.get("ortho_place"):
            places.append(Path(item["ortho_place"]))
        out: dict[str, list[Path]] = {}
        for place in places:
            found: dict[str, list[Path]] = {"ortho": [], "dsm": []}
            for path in sorted(place.glob("*.tif")) if place.is_dir() else []:
                found["dsm" if path.stem.endswith("dsm") else "ortho"].append(path)
            for kind, paths in found.items():
                if paths:
                    out.setdefault(kind, paths)
        now = [s["step"] for s in item.get("steps", []) if s["state"] == RUNNING]
        return {kind: paths for kind, paths in out.items() if kind not in now}

    def mesh_folder(self, item: dict) -> Path:
        return self.item_folder(item["chunk"], item["id"]) / "mesh"

    def meshes(self, item: dict) -> dict:
        """The mesh.json of a model (#59, #64): its meshes, their tiles and files; empty when it has none, and
        while the mesh is being made."""
        if any(s["step"] == "mesh" and s["state"] == RUNNING for s in item.get("steps", [])):
            return {}
        try:
            index = json.loads((self.mesh_folder(item) / "mesh.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return index if isinstance(index, dict) and isinstance(index.get("files"), list) else {}

    def mesh_files(self, item: dict) -> list[Path]:
        """The mesh files of a model that are there, as its mesh.json lists them."""
        folder = self.mesh_folder(item)
        return [path for path in (folder / str(name) for name in self.meshes(item).get("files", []))
                if path.parent == folder and path.is_file()]

    def looks_down(self, alignment: dict) -> bool:
        """Whether nearly every photo of an alignment looks straight down: 90 % within 10 degrees of it.
        A volume mesh of such photos is the surface mesh, made slower."""
        path = self.alignment_folder(alignment) / "_survey" / "cameras.npz"
        try:
            return _looks_down(str(path), path.stat().st_mtime)
        except (OSError, KeyError, ValueError):
            return False

    def alignment_for(self, chunk_id: str) -> dict | None:
        """The newest alignment of the chunk's present photos."""
        now = [str(f) for f in self.photo_folders(chunk_id)], self.photo_count(chunk_id)
        for item in reversed(self.items(chunk_id)):
            if item["kind"] == ALIGNMENT and item["state"] == DONE and (
                    item.get("place") or (item.get("folders"), item.get("photo_count")) == now):
                return item
        return None


@lru_cache(maxsize=64)
def _looks_down(path: str, _changed: float) -> bool:
    import numpy as np
    with np.load(path) as data:
        down = -np.asarray(data["dirs"], np.float64).reshape(-1, 3)[:, 2]  # the view direction's downward part
    return bool(len(down)) and float(np.mean(down >= np.cos(np.radians(10.0)))) >= 0.9


def photo_files(folder: Path) -> list[Path]:
    from engine.survey.photos import list_photos
    return list_photos(folder)


def sources(path: Path, videos: bool | None = None) -> list[Path]:
    """What to add for a dropped or chosen ``path``: a folder of photos, and each video by itself.
    Photo folders often hold a few clips too: those are only taken when ``videos`` says so; None takes
    them when the folder has no photos."""
    from engine.survey.video import is_video, list_videos, recordings
    path = Path(path)
    if path.is_file():
        if not is_video(path):
            raise ValueError(f"{path.name} is not a photo or a video")
        return recordings([path])
    out = [path] if photo_files(path) else []
    if videos or (videos is None and not out):
        out += list_videos(path)
    if not out:
        raise ValueError(f"no photos or videos in {path}" if videos is not False else f"no photos in {path}")
    return out


def _new_folder(project: Project, name: str) -> Path:
    """A new, empty folder in the project's photos. Making it is what takes the name: two chunks may add at once."""
    name, n = safe_name(name) or "photos", 1
    target = project.folder / "photos" / name
    while True:
        try:
            target.mkdir(parents=True)
            return target
        except FileExistsError:
            n += 1
            target = project.folder / "photos" / f"{name} {n}"


def add_video(project: Project, video: Path, rate: float, progress=None, every: int = 0, start: float = 0.0,
              end: float = 0.0, blur: float = 0.0, repeat: int = 0, view: bool = False, photos: int = 0,
              colour: str = "") -> dict:
    """The entry for the photos taken from a video, ``rate`` per second (0 follows the camera) or one every ``every``
    frames, from ``start`` to ``end`` seconds (0: its end), without those blurred by more than ``blur`` pixels or
    differing from the last by fewer than ``repeat`` bits (0: none left out). They are always in the project; the video
    is only read."""
    from engine.survey.video import extract_apart
    video = Path(video).resolve()
    target = _new_folder(project, video.stem)
    try:
        count = extract_apart(video, target, rate, progress, every, start, end, blur, repeat, view, photos,
                              colour=colour)
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    return _video_entry(project, target, video, count)


def _video_entry(project: Project, target: Path, video: Path, count: int) -> dict:
    """The entry of a video's photos; ``track``: the file its GPS came from, when not the video itself."""
    from engine.survey.track import read_track
    entry = {"folder": target.relative_to(project.folder).as_posix(), "from": str(video), "kept": False,
             "count": count}
    found, _ = read_track(video)
    if found is not None and Path(found.source).suffix.lower() == ".srt":
        entry["track"] = str(Path(video).with_name(found.source))
    return entry


def add_planned(project: Project, videos: list[Path], photos: int, progress_for, start: float = 0.0,
                end: float = 0.0, blur: float = 0.0, repeat: int = 0, view: bool = False,
                colour: str = "") -> tuple[list[dict], list[str]]:
    """The entries for about ``photos`` taken from these videos together, and what went wrong with some of them. They
    are shared by length between ordinary and 360° videos, whose movements do not mean the same; the ordinary videos'
    share is spaced alike over all of them (:func:`engine.survey.video.plan`), the 360° videos' evenly in time."""
    from engine.survey.video import AUTO, MAX_RATE, MIN_RATE, extract_apart, plan, probe
    entries, problems, kinds = [], [], {}
    for video in videos:
        try:
            found = probe(video)
            kinds.setdefault(found.panorama, []).append((Path(video).resolve(), found.length(start, end)))
        except (OSError, ValueError) as error:
            problems.append(str(error))
    seconds = {kind: sum(s for _, s in them) for kind, them in kinds.items()}
    share = {kind: max(1, round(photos * s / max(sum(seconds.values()), 1e-6))) for kind, s in seconds.items()}

    for video, _ in kinds.get(True, []):  # 360°: evenly.
        rate = min(MAX_RATE, max(MIN_RATE, share[True] / max(seconds[True], 1e-6)))
        try:
            entries.append(add_video(project, video, rate, progress_for(video.name), 0, start, end, blur, repeat,
                                     colour=colour))
        except (OSError, ValueError) as error:
            problems.append(str(error))
    measured = []
    for video, _ in kinds.get(False, []):
        target = _new_folder(project, video.stem)
        try:
            measured.append((video, target, extract_apart(video, target, AUTO, progress_for(video.name), 0, start, end,
                                                          blur, repeat, view, share[False], measure=True,
                                                          colour=colour)))
        except BaseException as error:
            shutil.rmtree(target, ignore_errors=True)
            if not isinstance(error, (OSError, ValueError)):
                raise
            problems.append(str(error))
    chosen = plan([m for _, _, m in measured], share[False]) if measured else []
    for (video, target, _), keep in zip(measured, chosen):
        try:
            entries.append(_video_entry(project, target, video, extract_apart(video, target, AUTO, progress_for(video.name), 0, start,
                                                              end, blur, repeat, view, share[False], chosen=keep,
                                                              colour=colour)))
        except BaseException as error:
            shutil.rmtree(target, ignore_errors=True)
            if not isinstance(error, (OSError, ValueError)):
                raise
            problems.append(str(error))
    return entries, problems


def add_photos(project: Project, chunk_id: str, folder: Path, keep: bool = False,
               progress=None, only: list[Path] | None = None) -> dict:
    """The entry for a folder's photos, hard-linked or copied into the project, or left in place
    with ``keep``. With ``only``, just these photos directly in it, always in the project. The originals are
    never changed. The caller adds the entry to the chunk."""
    folder = Path(folder).resolve()
    files = photo_files(folder) if only is None else [folder / p.name for p in only]
    if not files:
        raise ValueError(f"no photos in {folder}")
    if keep and only is None:
        return {"folder": str(folder), "kept": True, "count": len(files)}
    target = _new_folder(project, folder.name)
    try:
        if folder.drive != project.folder.resolve().drive:
            need = sum(f.stat().st_size for f in files)
            if need > shutil.disk_usage(project.folder).free * 0.95:
                raise ValueError(f"not enough space on {project.folder.drive}: {need / 1e9:.1f} GB needed")
        for k, src in enumerate(files):
            dst = target / (src.resolve().relative_to(folder) if only is None else src.name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src, dst)
            except FileExistsError:
                raise  # Never write into a file that is there: it may be a link to an original.
            except OSError:
                shutil.copy2(src, dst)
            if progress:
                progress(k + 1, len(files))
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)  # Only the project's own copies.
        raise
    return {"folder": target.relative_to(project.folder).as_posix(), "from": str(folder),
            "kept": False, "count": len(files)}


def recycle(path: Path) -> None:
    """Move a file or folder to the Recycle Bin (the trash, on Linux and Mac)."""
    if os.name != "nt":
        trash.move(path)
        return
    path = Path(path).resolve()
    import ctypes
    from ctypes import wintypes

    class Op(ctypes.Structure):
        _fields_ = [("hwnd", wintypes.HWND), ("func", wintypes.UINT), ("src", wintypes.LPCWSTR),
                    ("dst", wintypes.LPCWSTR), ("flags", ctypes.c_uint16), ("aborted", wintypes.BOOL),
                    ("maps", ctypes.c_void_p), ("title", wintypes.LPCWSTR)]

    undo, quiet, silent, no_errors, warn_if_lost = 0x40, 0x10, 0x4, 0x400, 0x4000
    op = Op(None, 3, str(path) + "\0", None, undo | quiet | silent | no_errors | warn_if_lost,
            False, None, None)
    if ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op)) or op.aborted or path.exists():
        raise OSError(f"{path.name} could not be moved to the Recycle Bin; is it open in a program?")


def read_report(project: Project, item: dict) -> dict:
    try:
        return json.loads((project.alignment_folder(item) / "survey.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
