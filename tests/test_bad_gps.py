"""Photos whose GPS is wrong: none where there was no fix, metres off indoors, or far off in a few."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from test_some_gps import _photos, _survey

from engine.sfm import mapper
from engine.survey import align as A
from engine.survey import aligner as K
from engine.survey import engine as E
from engine.survey.engine import EngineProcess, SurveyEngine, SurveyOptions
from engine.survey.photos import read_photo

LAT, LON = (45.0, 30.0, 0.0), (10.0, 0.0, 0.0)


def _read(tmp_path, **gps):
    tags = {1: "N", 2: LAT, 3: "E", 4: LON, 5: b"\0", 6: 100.0} | {int(k[1:]): v for k, v in gps.items()}
    im = Image.new("RGB", (8, 8))
    exif = im.getexif()
    exif.get_ifd(0x8825).update(tags)
    im.save(tmp_path / "a.jpg", exif=exif)
    return read_photo(tmp_path / "a.jpg", need_gps=False)


@pytest.mark.parametrize("gps", [
    dict(_2=(0.0, 0.0, 0.0), _4=(0.0, 0.0, 0.0)), dict(_2=(91.0, 0.0, 0.0)), dict(_4=(181.0, 0.0, 0.0)), dict(_9="V")])
def test_gps_that_names_no_place_is_none(tmp_path, gps):
    photo = _read(tmp_path, **gps)
    assert not photo.located and math.isnan(photo.lon) and math.isnan(photo.alt)


@pytest.mark.parametrize("gps, where", [
    (dict(), (45.5, 10.0, 100.0)), (dict(_9="A", _1="S", _3="W", _5=b"\1"), (-45.5, -10.0, -100.0)),
    (dict(_2=(0.0, 0.0, 0.0)), (0.0, 10.0, 100.0))])
def test_gps_that_names_a_place_is_kept(tmp_path, gps, where):
    photo = _read(tmp_path, **gps)
    assert (photo.lat, photo.lon, photo.alt) == pytest.approx(where)


def _start(monkeypatch, gps):
    sv, R, centres, edges = _survey()
    monkeypatch.setattr(mapper, "relative_poses", lambda *_a: edges)
    return sv, mapper.start(sv, gps(centres), lambda _line: None)


@pytest.mark.parametrize("gps", [
    lambda c: np.zeros_like(c),                                                   # the same fix for every photo
    lambda c: c / 20 + np.random.default_rng(0).normal(0, 5, c.shape),            # a room
    lambda c: np.where(np.arange(len(c))[:, None] < 8, np.nan, c / 20 + np.random.default_rng(0).normal(0, 5, c.shape))])
def test_gps_that_does_not_show_how_the_photos_moved_is_refused(monkeypatch, gps):
    with pytest.raises(mapper.BadGps) as refused:
        _start(monkeypatch, gps)
    known = np.isfinite(gps(np.zeros((24, 3)))).all(1)
    assert refused.value.photos == np.flatnonzero(known).tolist()


@pytest.mark.parametrize("bad", [[5], [2, 9, 17], [0, 3, 5, 8, 11, 13, 16, 19, 22]])
def test_only_the_wrong_gps_among_good_is_refused(monkeypatch, bad):
    def gps(centres):
        out = centres + np.random.default_rng(1).normal(0, 0.5, centres.shape)
        out[bad] += np.random.default_rng(2).choice([-1, 1], (len(bad), 3)) * [40.0, 60.0, 5.0]
        return out
    with pytest.raises(mapper.BadGps) as refused:
        _start(monkeypatch, gps)
    assert refused.value.photos and set(refused.value.photos) <= set(bad)
    if len(bad) == 3:
        assert refused.value.photos == bad


def test_good_gps_is_where_the_photos_start(monkeypatch):
    def gps(centres):
        return centres + np.random.default_rng(1).normal(0, 1.0, centres.shape)
    sv, (_, pos, ok) = _start(monkeypatch, gps)
    assert ok.all() and np.array_equal(pos, gps(_survey()[2]))
    assert sv.gps_off[0] < 15 and sv.gps_off[1] < 3


def test_a_model_cannot_agree_with_gps_that_stays_in_place():
    _, R, centres, _ = _survey()
    for gps in (np.zeros_like(centres), np.random.default_rng(0).normal(0, 2, centres.shape)):
        assert not A.fit(centres, R, gps).trusted  # within the tolerance, but it says nothing
    assert A.fit(centres, R, centres / 10).trusted


def test_a_few_fixes_from_far_away_do_not_make_everything_agree():
    _, _, centres, _ = _survey()
    usual = A.tolerance_of(centres)
    centres[:3] += 1e6
    assert A.tolerance_of(centres) == usual == 4.0


def _placing(tmp_path, monkeypatch, model, gps, off):
    """An engine whose one aligned model has its cameras at ``model``, the photos' GPS being ``gps``."""
    e = SurveyEngine([tmp_path], tmp_path / "out", SurveyOptions(aligner="global"), lambda _m: None)
    photos = _photos(len(model))
    for p, at in zip(photos, gps):
        p.xyz = tuple(at)
    e.photos.add(photos)
    e.frame, e.adjuster.gps_off = SimpleNamespace(local=False), off
    (tmp_path / "sparse" / "0").mkdir(parents=True)
    (tmp_path / "sparse" / "0" / "images.bin").touch()
    found = SimpleNamespace(names=e.photos.kept, centres=model, rotations=_survey()[1], points=np.zeros((0, 3)))
    monkeypatch.setattr(E.io, "read_model", lambda _d: found)
    return lambda: e._place(tmp_path / "sparse")


def test_a_wrong_alignment_is_not_blamed_on_good_gps(tmp_path, monkeypatch):
    gps = _survey()[2] * 4
    bent = gps + np.c_[gps[:, 1] ** 2 / 100, np.zeros((len(gps), 2))]
    with pytest.raises(RuntimeError, match="does not agree") as error:
        _placing(tmp_path, monkeypatch, bent, gps, off=(3.0, 2.0))()
    assert not isinstance(error.value, K.BadGps)


def test_a_good_alignment_is_not_blamed_for_poor_gps(tmp_path, monkeypatch):
    centres = _survey()[2] * 4
    gps = centres + np.random.default_rng(0).normal(0, 9, centres.shape)
    with pytest.raises(K.BadGps):  # As far off between neighbours as from the model.
        _placing(tmp_path, monkeypatch, centres, gps, off=(12.0, 10.0))()


@pytest.mark.parametrize("degrees, blamed", [(3.0, False), (40.0, True)])
def test_a_failed_adjustment_is_tried_again_only_when_the_gps_is_poor(tmp_path, monkeypatch, degrees, blamed):
    e = SurveyEngine([tmp_path], tmp_path / "out", SurveyOptions(), lambda _m: None)
    e.photos.add(_photos(5))
    names, e.adjuster.gps_off = e.photos.kept, (degrees, 5.0)
    monkeypatch.setattr(e.adjuster, "start_from_matches", lambda n, _g: (n, np.zeros((5, 3, 3)), np.zeros((5, 3))))

    def fail(*_a):
        raise K.AlignError("the adjustment diverged")
    monkeypatch.setattr(e.adjuster, "refine", fail)
    with pytest.raises(K.AlignError) as error:
        e._align_global(names, tmp_path / "sparse")
    assert isinstance(error.value, K.BadGps) == blamed


@pytest.mark.parametrize("wrong", [2, 6])
def test_the_wrong_gps_is_forgotten_and_all_of_it_when_most_is_wrong(tmp_path, wrong):
    log = []
    e = SurveyEngine([tmp_path], tmp_path / "out", SurveyOptions(), log.append)
    e.photos.add(_photos(10))
    e._locate(list(e.photos.photos.values()))
    names = e.photos.kept
    e._forget_gps(K.BadGps(names[:wrong], "it does not fit"))
    assert e.frame.local == (wrong == 6)
    assert e._unlocated(names) == set(names if wrong == 6 else names[:2])
    assert set(e.photos.look) == (set(names) if wrong == 6 else set(names[2:]))
    assert ("no coordinate system" in log[-1]) == (wrong == 6) and "is not used" in log[-1]
    if wrong == 2:  # Found bit by bit, until most is.
        e._forget_gps(K.BadGps(names[2:5], "it does not fit"))
        assert e.frame.local and len(e.photos.pairs()) == 45


def test_the_studio_follows_a_change_of_frame(tmp_path):
    e = EngineProcess([tmp_path], tmp_path / "out", SurveyOptions(), lambda _m: None)
    state = dict(stage="", timings={}, photo_count=0, unusable=0, used=0, pair_count=0, result={}, aligner="global",
                 count=(0, 0), error="", cameras=0)
    e._apply(state | {"frame": E.SiteFrame.around(45.0, 10.0, 100.0).to_json()})
    assert not e.frame.local
    e._apply(state | {"frame": E.SiteFrame.unplaced().to_json()})
    assert e.frame.local
