"""Placed models in a project (#160), for example a planned house: importing, listing, placing and removing them.
Where they are kept is :mod:`engine.mesh.placed`; how their files are read, :mod:`engine.mesh.models`."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from aertak.projects import ALIGNMENT, DONE, Project, read_report, recycle
from engine.mesh import models, placed


def _alignment(project: Project, chunk: str, item: str = "") -> dict:
    """The alignment that positions are given in: ``item``, or the one the chunk uses now."""
    if item:
        found = project.item(chunk, item)
        if found["kind"] != ALIGNMENT or found["state"] != DONE:
            raise ValueError(f"{found['name']} is not a finished alignment")
        return found
    done = [i for i in project.items(chunk) if i["kind"] == ALIGNMENT and i["state"] == DONE]
    found = project.alignment_for(chunk) or (done[-1] if done else None)
    if found is None:
        raise ValueError("align the photos first: a model is placed on the ground they show")
    return found


def _where(project: Project, alignment: dict, position: list[float] | None) -> dict:
    """``position`` (with GPS: easting, northing, height) in the frame of an alignment; None: the middle of the site,
    on the ground."""
    from aertak.views import look
    frame = read_report(project, alignment).get("frame") or {}
    if position is None:
        seen = look(project, alignment)
        return placed.from_scene(seen["center"] if seen else [0.0, 0.0, 0.0], frame, alignment["id"])
    new = placed.from_scene([0.0, 0.0, 0.0], frame, alignment["id"])
    return {**new, "position": position}


def models_of(project: Project, chunk: str) -> list[dict]:
    """The placed models of a chunk, as in their placed.json."""
    return [asdict(p) for p in placed.list_placed(project.chunk_folder(project.chunk(chunk)["id"]))]


def add(project: Project, chunk: str, path: Path, name: str = "", units: str = "", up: str = "",
        position: list[float] | None = None, heading_deg: float = 0.0, scale: float = 1.0) -> dict:
    """Import a model's file into a chunk; its placed.json, and ``problems``: what could not be used."""
    chunk = project.chunk(chunk)["id"]
    where = _where(project, _alignment(project, chunk), position)
    new, problems = models.import_model(path, project.chunk_folder(chunk), name, units, up, **where,
                                        heading_deg=heading_deg, scale=scale)
    if new.frame["crs"] == placed.LOCAL:
        problems.append("the photos have no GPS, so the scene has units of its own, not metres: set the model's scale "
                        "until a length you know is right")
    return {**asdict(new), "problems": problems}


def change(project: Project, chunk: str, placed_id: str, units: str = "", up: str = "",
           position: list[float] | None = None, alignment: str = "", **values) -> dict:
    """Move, turn, scale, name, show or hide a placed model, or say again what unit and up axis its file has.
    ``alignment``: the one whose frame ``position`` is in, unless it is the one the chunk uses now."""
    chunk = project.chunk(chunk)["id"]
    folder = placed.folder_of(project.chunk_folder(chunk), placed_id)
    if position is not None:
        values.update(_where(project, _alignment(project, chunk, alignment), position))
    for key in values:
        if key not in (*placed.CHANGEABLE, "frame"):
            raise ValueError(f"{key} of a placed model cannot be changed")
    if values:
        placed.change(folder, **values)
    if units or up:
        models.convert_again(folder, units, up)
    return asdict(placed.load(folder))


def remove(project: Project, chunk: str, placed_id: str) -> None:
    """A placed model to the Recycle Bin."""
    recycle(placed.folder_of(project.chunk_folder(project.chunk(chunk)["id"]), placed_id))
