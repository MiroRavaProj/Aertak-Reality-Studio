# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The viewer's "In this photo's colours" (#75): where the record is found, when the choice is offered,
how the records of a survey's tiles merge, and the GPU pass against the numpy ISP."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from engine.common import isp
from engine.frontend.appearance import FILE, beside_model, copy_next_to_model, merge_appearance, read_appearance
from engine.frontend.viewer import photo_colours as pc
from engine.frontend.viewer.workspace import PhotoHit, Workspace


def _record(photos, *, gauge="gain", colour="chroma") -> dict:
    return {"version": 1, "gauge": gauge, "colour": colour, "response": True,
            "photos": [{"name": name, "params": [float(value)] * isp.PARAMS, "visits": visits}
                       for name, value, visits in photos],
            "summary": {}}


def _write(folder, record, name: str = FILE) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(record), encoding="utf-8")


def _beside(model, record) -> None:
    _write(model.parent, record, beside_model(model).name)


def test_merge_keeps_each_photo_from_the_tile_that_visited_it_most() -> None:
    a = _record([("a.jpg", 0.1, 50), ("b.jpg", 0.2, 10), ("c.jpg", 0.3, 7)])
    b = _record([("b.jpg", -0.2, 30), ("c.jpg", -0.3, 7), ("d.jpg", 0.4, 5)])
    merged = merge_appearance([a, b])
    by_name = {p["name"]: p for p in merged["photos"]}
    assert [p["name"] for p in merged["photos"]] == ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
    assert by_name["b.jpg"]["params"][0] == -0.2 and by_name["b.jpg"]["visits"] == 30
    assert by_name["c.jpg"]["params"][0] == 0.3          # A tie keeps the first tile's.
    assert merged["tiles"] == 2 and "mixed" not in merged
    assert merged["summary"]["exposure_max_stops"] == pytest.approx(0.4)
    assert merged["summary"]["exposure_min_stops"] == pytest.approx(-0.2)
    assert merged["summary"]["largest_chroma"][0] == "d.jpg"
    assert a["photos"][1]["params"][0] == 0.2            # The inputs are left as they were.


def test_tiles_of_different_gauge_or_colour_keep_the_first_record_marked_mixed() -> None:
    a = _record([("a.jpg", 0.1, 5)])
    for other in (_record([("b.jpg", 0.2, 9)], gauge="stops"), _record([("b.jpg", 0.2, 9)], colour="white_balance")):
        merged = merge_appearance([a, other])
        assert merged["mixed"] is True
        assert [p["name"] for p in merged["photos"]] == ["a.jpg"]
        assert "mixed" not in a


def test_merge_of_one_record_is_that_record_and_of_none_is_none() -> None:
    a = _record([("a.jpg", 0.1, 5)])
    assert merge_appearance([None, a, {"photos": "not a list"}]) is a
    assert merge_appearance([]) is None
    assert merge_appearance([None]) is None


def test_copy_next_to_model_merges_the_runs_and_replaces_an_older_record(tmp_path) -> None:
    runs = [tmp_path / "run1", tmp_path / "run2", tmp_path / "run3"]
    _write(runs[0], _record([("a.jpg", 0.1, 5)]))
    _write(runs[1], _record([("a.jpg", 0.5, 9), ("b.jpg", 0.2, 3)]))
    runs[2].mkdir()                                       # A tile without a record.
    model = tmp_path / "project" / "site.model.ply"
    _beside(model, _record([("old.jpg", 1.0, 1)]))
    written = copy_next_to_model(runs, model)
    assert written == model.parent / "site.model.appearance.json"
    record = read_appearance(written)
    assert {p["name"]: p["params"][0] for p in record["photos"]} == {"a.jpg": 0.5, "b.jpg": 0.2}
    assert not list(model.parent.glob("*.saving"))
    one = copy_next_to_model(runs[0], model)
    assert [p["name"] for p in read_appearance(one)["photos"]] == ["a.jpg"]
    assert copy_next_to_model(runs[2], tmp_path / "other" / "m.ply") is None
    assert not (tmp_path / "other").exists()


def test_the_record_is_found_in_the_run_folder_first_else_beside_the_model(tmp_path) -> None:
    run, models = tmp_path / "run", tmp_path / "models"
    _write(run, _record([("a.jpg", 0.25, 5)]))
    model = str(models / "site.model.ply")
    _beside(models / "site.model.ply", _record([("a.jpg", -0.5, 5)]))
    _write(models, _record([("a.jpg", 9.0, 5)]))         # Another model's in the same folder: not this one's.
    assert pc.record_path("", "") is None
    assert pc.record_path(str(run), model) == run / FILE
    assert pc.record_path("", model) == models / "site.model.appearance.json"
    look = pc.PhotoColours().look("a.jpg", model_path=model)
    assert look.why == "" and look.colour == "chroma"
    np.testing.assert_array_equal(look.params, np.full(isp.PARAMS, -0.5, np.float32))
    assert pc.PhotoColours().look("a.jpg", run_dir=str(run), model_path=model).params[0] == 0.25
    # A run without a record does not fall back on an older file beside the project's model.
    assert pc.PhotoColours().look("a.jpg", run_dir=str(tmp_path / "bare"), model_path=model).why == pc.NO_RECORD


def test_the_choice_is_offered_only_for_a_photo_the_record_has(tmp_path) -> None:
    _beside(tmp_path / "m.ply", _record([("a.jpg", 0.1, 5)], colour="white_balance"))
    model = str(tmp_path / "m.ply")
    colours = pc.PhotoColours()
    assert colours.on is False                           # Canonical colours by default.
    assert colours.look("a.jpg", model_path=model).colour == "white_balance"
    assert colours.look("z.jpg", model_path=model) == pc.Look(why=pc.NOT_TRAINED)
    assert colours.look("a.jpg", model_path=model, training=True) == pc.Look(why=pc.TRAINING)
    assert pc.PhotoColours().look("a.jpg", model_path=str(tmp_path / "none" / "m.ply")).why == pc.NO_RECORD
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "m.appearance.json").write_text("{ not json", encoding="utf-8")
    assert pc.PhotoColours().look("a.jpg", model_path=str(tmp_path / "broken" / "m.ply")).why == pc.NO_RECORD
    assert pc.Look(why=pc.NOT_TRAINED).key is None
    assert colours.look("a.jpg", model_path=model).key is not None


def test_the_record_is_read_again_only_when_its_file_changes(tmp_path, monkeypatch) -> None:
    now = [0.0]
    reads = []
    real = pc.read_appearance
    monkeypatch.setattr(pc, "read_appearance", lambda path: reads.append(path) or real(path))
    colours = pc.PhotoColours(clock=lambda: now[0])
    model = str(tmp_path / "m.ply")
    assert colours.look("a.jpg", model_path=model).why == pc.NO_RECORD      # Not written yet.
    _beside(tmp_path / "m.ply", _record([("a.jpg", 0.1, 5)]))
    assert colours.look("a.jpg", model_path=model).why == pc.NO_RECORD      # Not looked at again so soon.
    now[0] += pc.RECHECK_S
    assert colours.look("a.jpg", model_path=model).params[0] == pytest.approx(0.1)
    for _ in range(5):
        now[0] += pc.RECHECK_S
        colours.look("a.jpg", model_path=model)
    assert len(reads) == 1
    _beside(tmp_path / "m.ply", _record([("a.jpg", 0.7, 5)]))
    kept = beside_model(tmp_path / "m.ply")
    stamp = kept.stat().st_mtime_ns + 10**9
    os.utime(kept, ns=(stamp, stamp))
    now[0] += pc.RECHECK_S
    assert colours.look("a.jpg", model_path=model).params[0] == pytest.approx(0.7)
    assert len(reads) == 2


def test_the_workspace_offers_the_colours_of_the_photo_looked_through(tmp_path) -> None:
    _beside(tmp_path / "m.ply", _record([("a.jpg", 0.1, 5)]))
    ws = Workspace(SimpleNamespace())
    ws.model_path = str(tmp_path / "m.ply")
    assert ws.overlay_look() is None                     # No photo looked through.
    ws.overlay = PhotoHit(0, 0, "a.jpg", 0.5, 0.5, 0.0, 0.0)
    assert ws.overlay_look().params is not None
    assert ws.overlay_look(training=True).why == pc.TRAINING
    ws.photo_colours.on = True
    ws.reset()
    assert ws.photo_colours.on is False and ws.overlay is None


@pytest.mark.parametrize("colour", ["chroma", "white_balance"])
def test_photo_colours_pass_matches_the_numpy_isp(gpu_device, colour) -> None:
    import slangpy as spy

    from engine.backend.compute.gpu import CommandRecorder, GpuRuntime
    from engine.backend.compute.kernels import KernelLibrary

    width, height, shown = 37, 29, (31, 23)
    image = gpu_device.create_texture(
        format=spy.Format.rgba32_float, width=width, height=height,
        usage=(spy.TextureUsage.unordered_access | spy.TextureUsage.shader_resource
               | spy.TextureUsage.copy_source | spy.TextureUsage.copy_destination),
        label="photo_colours_test")
    rng = np.random.default_rng(75)
    rgba = rng.uniform(0.0, 1.0, (height, width, 4)).astype(np.float32)
    image.copy_from_numpy(rgba)
    params = np.array([0.4, 0.12, -0.02, 0.4, -0.3, 0.2, 0.5, -0.6, 0.3, 0.05, 0.04, -0.10], np.float32)
    if colour == "white_balance":
        params[3:9] = 0.0
    applied = pc.PhotoColoursPass(CommandRecorder(GpuRuntime(gpu_device)), KernelLibrary(gpu_device))
    applied.record(image, shown, pc.Look(params, colour))
    out = image.to_numpy()
    w, h = shown
    expected = np.clip(isp.apply_isp(rgba[:h, :w, :3], params, colour), 0.0, 1.0)
    np.testing.assert_allclose(out[:h, :w, :3], expected, atol=2e-5)
    np.testing.assert_array_equal(out[..., 3], rgba[..., 3])
    np.testing.assert_array_equal(out[h:], rgba[h:])                  # Outside the frame: untouched.
    np.testing.assert_array_equal(out[:, w:], rgba[:, w:])
    assert not np.allclose(out[:h, :w, :3], rgba[:h, :w, :3], atol=1e-3)
