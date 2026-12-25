"""3D models placed in a project (#160): their storage, the readers and the ways to them. No GPU."""
from __future__ import annotations

import json

import numpy as np
import pytest

from engine.mesh import placed

UTM = {"zone": 32, "south": False, "origin": [645800.0, 4950300.0, 184.0], "crs": "EPSG:32632"}


def _saved(tmp_path, **values):
    folder = placed.new_folder(tmp_path, "My house")
    placed.save(folder, placed.Placed(id=folder.name, name="My house", **values))
    return folder


def test_a_placed_model_is_saved_changed_and_listed(tmp_path):
    first, second = _saved(tmp_path, created=1.0), _saved(tmp_path, created=2.0)
    assert (first.name, second.name) == ("my-house", "my-house-2")
    placed.change(first, heading_deg=-90, visible=False)
    broken = placed.new_folder(tmp_path, "broken")
    (broken / placed.FILE).write_text("{")
    listed = placed.list_placed(tmp_path)
    assert [p.id for p in listed] == ["my-house", "my-house-2"]
    assert listed[0].heading_deg == 270.0 and not listed[0].visible
    for wrong in ({"scale": 0}, {"position": [1, 2]}, {"position": [0, 0, float("nan")]}, {"colour": "red"}):
        with pytest.raises(ValueError):
            placed.change(first, **wrong)
    with pytest.raises(ValueError):
        placed.folder_of(tmp_path, "../placed/my-house")


def test_with_gps_the_place_survives_another_origin(tmp_path):
    where = placed.from_scene([10.0, 20.0, -80.0], UTM, "alignment-1")
    assert where == {"position": [645810.0, 4950320.0, 104.0], "frame": {"crs": "EPSG:32632"}}
    model = placed.load(_saved(tmp_path, **where, heading_deg=30.0))
    xyz, heading = placed.in_scene(model, {**UTM, "origin": [645700.0, 4950300.0, 180.0]}, "alignment-2")
    assert xyz.tolist() == [110.0, 20.0, -76.0] and heading == 30.0
    # In the next zone too: the same point of the ground, and the grid's north turned.
    from engine.frontend.geo import utm_to_wgs84, wgs84_to_utm
    next_zone = {"origin": [0.0, 0.0, 0.0], "crs": "EPSG:32633"}
    xyz, heading = placed.in_scene(model, next_zone, "alignment-2")
    assert np.allclose(xyz[:2], wgs84_to_utm(*utm_to_wgs84(645810.0, 4950320.0, 32, False), 33, False))
    assert 1.0 < abs(heading - 30.0) < 6.0


def test_without_gps_the_place_belongs_to_one_alignment(tmp_path):
    frame = {"zone": 0, "south": False, "origin": [0.0, 0.0, 0.0], "crs": "local"}
    folder = _saved(tmp_path, **placed.from_scene([1.0, 2.0, 3.0], frame, "alignment-1"))
    assert json.loads((folder / placed.FILE).read_text())["frame"] == {"crs": "local", "alignment": "alignment-1"}
    model = placed.load(folder)
    assert placed.in_scene(model, frame, "alignment-1")[0].tolist() == [1.0, 2.0, 3.0]
    assert placed.in_scene(model, frame, "alignment-2") is None
    assert placed.in_scene(model, UTM, "alignment-1") is None


def test_the_heading_is_clockwise_from_north():
    ahead = placed.matrix([5.0, 5.0, 0.0], 90.0, 2.0) @ [0.0, 1.0, 0.0, 1.0]
    assert np.allclose(ahead, [7.0, 5.0, 0.0, 1.0])
