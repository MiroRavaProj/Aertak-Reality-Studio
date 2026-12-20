"""Photos whose GPS is wrong: aligned again without it, instead of stopping."""
import math

import numpy as np
import pytest
from PIL import Image
from test_some_gps import _photos

from engine.survey import engine as E
from engine.survey.engine import EngineProcess, SurveyEngine, SurveyOptions
from engine.survey.photos import read_photo


@pytest.mark.parametrize("lat, located", [((0.0, 0.0, 0.0), False), ((45.0, 30.0, 0.0), True)])
def test_gps_of_exactly_zero_is_none(tmp_path, lat, located):
    im = Image.new("RGB", (8, 8))
    exif = im.getexif()
    exif.get_ifd(0x8825).update({1: "N", 2: lat, 3: "E", 4: (0.0, 0.0, 0.0), 5: b"\0", 6: 0.0})
    im.save(tmp_path / "a.jpg", exif=exif)
    assert read_photo(tmp_path / "a.jpg", need_gps=False).located is located


def _engine(tmp_path, monkeypatch, models, log):
    """An engine that has read 12 photos with GPS, whose alignment is ``models``."""
    class Found:
        matcher = type("M", (), {"route": "cpu", "probe": None})

        def __init__(self, *_a, **_k): ...
        def extract(self, *_a): ...
        def missing(self, _names): return []

    e = SurveyEngine([tmp_path], tmp_path / "out", SurveyOptions(sky=""), log)

    def read():
        photos = _photos(12)
        e.frame = E.SiteFrame.around(photos[0].lat, photos[0].lon, 0.0)
        for p in photos:
            p.xyz = e.frame.to_site(p.lat, p.lon, p.alt)
        e.photos.add(photos)
    monkeypatch.setattr(E, "Correspondences", Found)
    for name, work in {"_read": read, "_shrink": lambda *_a: None, "_undistort": lambda *_a: None,
                       "_tile": lambda: ([], {}), "_describe": dict, "_models": lambda names: models(e, names),
                       "_match_pairs": lambda *_a: None}.items():
        monkeypatch.setattr(e, name, work)
    return e


def test_photos_that_do_not_fit_their_gps_are_aligned_without_it(tmp_path, monkeypatch):
    tries, log = [], []

    def models(e, names):
        tries.append((e.frame.local, len(e._unlocated(names)), len(e.photos.pairs())))
        assert not e.sites
        if not e.frame.local:
            e.sites.append({})
            raise RuntimeError("the alignment does not agree with the photos' GPS")
        return []
    e = _engine(tmp_path, monkeypatch, models, log.append)
    e._align(None)
    assert [t[:2] for t in tries] == [(False, 0), (True, 12)]
    assert tries[1][2] == 12 * 11 / 2  # No position says which photos are near each other.
    assert all(math.isnan(p.lat) for p in e.photos.photos.values()) and np.isfinite(e.photos._xy()).all()
    assert any("aligning again without GPS" in str(line) for line in log)


def test_good_gps_is_never_given_up_and_a_second_failure_stops(tmp_path, monkeypatch):
    tries = []

    def models(e, _names, fails):
        tries.append(e.frame.local)
        if fails:
            raise RuntimeError("no")
        return []
    e = _engine(tmp_path, monkeypatch, lambda e, n: models(e, n, False), lambda _line: None)
    e._align(None)
    assert tries == [False] and not e.frame.local
    tries.clear()
    e = _engine(tmp_path, monkeypatch, lambda e, n: models(e, n, True), lambda _line: None)
    with pytest.raises(RuntimeError):
        e._align(None)
    assert tries == [False, True]


def test_cancelling_does_not_start_again(tmp_path, monkeypatch):
    tries = []

    def models(e, _names):
        tries.append(1)
        e._cancel.set()
        raise RuntimeError("stopped")
    with pytest.raises(RuntimeError, match="stopped"):
        _engine(tmp_path, monkeypatch, models, lambda _line: None)._align(None)
    assert len(tries) == 1


def test_the_studio_follows_a_change_of_frame(tmp_path):
    p = EngineProcess([tmp_path], tmp_path / "out", SurveyOptions(), lambda _line: None)
    state = dict.fromkeys(("stage", "timings", "photo_count", "unusable", "used", "pair_count", "result", "aligner",
                           "count", "error")) | {"cameras": p._cams}
    for frame in (E.SiteFrame.around(45.0, 10.0, 0.0), E.SiteFrame.unplaced()):
        p._apply(state | {"frame": frame.to_json()})
        assert p.frame.local is frame.local


def test_a_failure_before_the_alignment_does_not_cost_the_gps(tmp_path, monkeypatch):
    def fails(*_a):
        raise RuntimeError("out of memory")
    e = _engine(tmp_path, monkeypatch, lambda _e, _names: [], lambda _line: None)
    monkeypatch.setattr(e, "_match_pairs", fails)
    with pytest.raises(RuntimeError, match="out of memory"):
        e._align(None)
    assert not e.frame.local
