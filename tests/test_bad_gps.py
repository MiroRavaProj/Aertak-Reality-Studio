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
    dict(_2=(0.0, 0.0, 0.0), _4=(0.0, 0.0, 0.0)), dict(_2=(91.0, 0.0, 0.0)), dict(_4=(181.0, 0.0, 0.0))])
def test_gps_that_names_no_place_is_none(tmp_path, gps):
    photo = _read(tmp_path, **gps)
    assert not photo.located and math.isnan(photo.lon) and math.isnan(photo.alt)


@pytest.mark.parametrize("gps, where", [
    (dict(), (45.5, 10.0, 100.0)), (dict(_9="V"), (45.5, 10.0, 100.0)), (dict(_9="A", _1="S", _3="W", _5=b"\1"), (-45.5, -10.0, -100.0)),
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
    (group, degrees, metres), = sv.gps_off
    assert len(group) == 24 and degrees < 15 and metres < 3


def _two_sites():
    """Two sites 1 km apart that share no photo, the second smaller."""
    sv, R, centres, edges = _survey()
    _, R2, centres2, edges2 = _survey(n=16, seed=3)
    sv2 = _survey(n=16, seed=3)[0]
    moved = [mapper.Edge(e.i + 24, e.j + 24, e.rotation, e.direction, e.inliers, e.matches) for e in edges2]
    kp = sv.kp + sv2.kp
    both = SimpleNamespace(names=[f"{k}.jpg" for k in range(40)], kp=kp, groups=[np.arange(24), np.arange(24, 40)],
                           pairs=sv.pairs + [(i + 24, j + 24, m) for i, j, m in sv2.pairs],
                           cameras=np.zeros(40, int), params=sv.params, cubes=sv.cubes, faces=[None] * 40,
                           bearings=lambda k: np.c_[kp[k], np.ones(len(kp[k]))])
    return both, np.r_[centres, centres2 + [1000.0, 0, 0]], lambda _sv, photos, *_a: edges if photos[0] == 0 else moved


@pytest.mark.parametrize("wrong, fits", [(range(24), True), (range(40), False)])
def test_the_gps_is_judged_for_each_site(monkeypatch, wrong, fits):
    sv, gps, relative = _two_sites()
    monkeypatch.setattr(mapper, "relative_poses", relative)
    gps[list(wrong)] = np.random.default_rng(0).normal(0, 5, (len(wrong), 3))
    with pytest.raises(mapper.BadGps) as refused:
        mapper.start(sv, gps, lambda _line: None)
    assert refused.value.photos == list(wrong) and refused.value.fits == fits
    assert [len(g) for g in refused.value.groups] == ([24] if fits else [24, 16])
    assert [len(g) for g, _, _ in sv.gps_off] == [24, 16] and (sv.gps_off[1][1] < 5) == fits


@pytest.mark.parametrize("noise, refused", [(10.0, False), (14.0, True)])
def test_gps_is_refused_by_how_far_its_directions_are_off(monkeypatch, noise, refused):
    """26 degrees is still taken as it is, 34 is not."""
    def gps(centres):
        return centres + np.random.default_rng(0).normal(0, noise, centres.shape)
    sv, _, centres, edges = _survey()
    tried = []
    monkeypatch.setattr(mapper, "place_among", lambda *a: tried.append(1) or (a[1], a[2][a[1]], a[5][a[1]]))
    monkeypatch.setattr(mapper, "relative_poses", lambda *_a: edges)
    monkeypatch.setattr(mapper, "lone_strays", lambda *_a: [])
    mapper.start(sv, gps(centres), lambda _line: None)
    assert 20 < sv.gps_off[0][1] < 40
    assert bool(tried) == refused


def test_a_model_cannot_agree_with_gps_that_stays_in_place():
    _, R, centres, _ = _survey()
    for gps in (np.zeros_like(centres), np.random.default_rng(0).normal(0, 2, centres.shape)):
        assert not A.fit(centres, R, gps).trusted  # within the tolerance, but it says nothing
    assert A.fit(centres, R, centres / 10).trusted
    for seed in range(20):
        noise = np.random.default_rng(seed).normal(0, 1, centres.shape)
        assert not A.fit(centres, R, 2 * noise).trusted
        assert A.fit(centres, R, centres / 10 + 0.8 * noise).trusted  # poor, but it moves with the photos


def test_a_few_fixes_from_far_away_do_not_make_everything_agree():
    _, _, centres, _ = _survey()
    usual = A.tolerance_of(centres)
    centres[:3] += 1e6
    assert A.tolerance_of(centres) == usual == 4.0


def _off(gps):
    """How far off ``gps`` is between neighbours, as the start measures it: (degrees, metres)."""
    _, R, _, edges = _survey()
    return mapper.compare_with_gps(R, edges, np.ones(len(edges), bool), gps)[1]


def _engine(tmp_path, gps, log=None):
    e = SurveyEngine([tmp_path], tmp_path / "out", SurveyOptions(aligner="global"), (log if log is not None else []).append)
    photos = _photos(len(gps))
    for p, at in zip(photos, gps):
        p.xyz = tuple(at)
    e.photos.add(photos)
    e.frame = SimpleNamespace(local=False)
    return e


def _models(tmp_path, monkeypatch, models):
    """The adjustment's result: (names, centres) of each model."""
    read = {}
    for k, (names, centres) in enumerate(models):
        d = tmp_path / "sparse" / str(k)
        d.mkdir(parents=True)
        (d / "images.bin").touch()
        read[str(k)] = SimpleNamespace(names=names, centres=centres, rotations=_survey()[1][:len(names)],
                                       points=np.zeros((0, 3)))
    monkeypatch.setattr(E.io, "read_model", lambda d: read[d.name])
    monkeypatch.setattr(E.io, "subset", lambda m, _keep: m)
    monkeypatch.setattr(E.io, "transformed", lambda m, *_a: m)
    return tmp_path / "sparse"


@pytest.mark.parametrize("metres, noise, seed", [(60.0, 0.5, 0), (20.0, 2.0, 9), (20.0, 2.5, 3)])
def test_a_wrong_alignment_is_not_blamed_on_good_gps(tmp_path, monkeypatch, metres, noise, seed):
    centres = _survey()[2] * 4
    gps = centres + np.random.default_rng(seed).normal(0, noise, centres.shape)
    across = centres[:, 1] - centres[:, 1].mean()
    bent = centres + np.c_[metres * (across / np.abs(across).max()) ** 2, np.zeros((len(gps), 2))]
    e = _engine(tmp_path, gps)
    e.adjuster.gps_off = [(e.photos.kept, *_off(gps))]
    with pytest.raises(RuntimeError, match="does not agree") as error:
        e._place(_models(tmp_path, monkeypatch, [(e.photos.kept, bent)]))
    assert not isinstance(error.value, K.BadGps)


@pytest.mark.parametrize("seed", range(5))
def test_a_good_alignment_is_not_blamed_for_poor_gps(tmp_path, monkeypatch, seed):
    centres = _survey()[2] * 4
    gps = centres + np.random.default_rng(seed).normal(0, 9, centres.shape)
    e = _engine(tmp_path, gps)
    e.adjuster.gps_off = [(e.photos.kept, *_off(gps))]
    assert e.adjuster.gps_off[0][1] < mapper.GPS_DEGREES
    with pytest.raises(K.BadGps):  # As far off between neighbours as from the model.
        e._place(_models(tmp_path, monkeypatch, [(e.photos.kept, centres)]))


@pytest.mark.parametrize("good", [True, False])
def test_a_site_with_good_gps_keeps_it_beside_a_larger_one_with_poor_gps(tmp_path, monkeypatch, good):
    centres = _survey()[2] * 4
    poor = centres + np.random.default_rng(0).normal(0, 9, centres.shape)
    small = centres[:12] + [5000.0, 0, 0]
    log = []
    e = _engine(tmp_path, np.r_[poor, small], log)
    names = e.photos.kept
    e.adjuster.gps_off = [(names[:24], *_off(poor)), (names[24:], 2.0 if good else 60.0, 1.0)]
    sparse = _models(tmp_path, monkeypatch, [(names[:24], centres), (names[24:], small)])
    if good:
        (model, fit), = e._place(sparse)
        assert model.name == "1" and e.placed_names == names[24:] and "a chunk of their own" in log[-1]
    else:  # It fits its GPS by chance.
        with pytest.raises(K.BadGps):
            e._place(sparse)


@pytest.mark.parametrize("degrees, blamed", [([3.0], []), ([14.0], []), ([16.0], [0]), ([3.0, 40.0], [1])])
def test_a_failed_adjustment_is_tried_again_only_when_the_gps_is_poor(tmp_path, monkeypatch, degrees, blamed):
    e = _engine(tmp_path, np.zeros((20, 3)))
    names = e.photos.kept
    groups = [names] if len(degrees) == 1 else [names[:12], names[12:]]
    e.adjuster.gps_off = [(g, d, 5.0) for g, d in zip(groups, degrees)]
    monkeypatch.setattr(e.adjuster, "start_from_matches", lambda n, _g: (n, np.zeros((20, 3, 3)), np.zeros((20, 3))))

    def fail(*_a):
        raise K.AlignError("the adjustment diverged")
    monkeypatch.setattr(e.adjuster, "refine", fail)
    with pytest.raises(K.AlignError) as error:
        e._align_global(names, tmp_path / "sparse")
    assert isinstance(error.value, K.BadGps) == bool(blamed)
    if blamed:
        assert error.value.names == sum((groups[k] for k in blamed), []) and error.value.fits == (len(degrees) == 2)


def _guided(tmp_path, monkeypatch, strayed, again):
    """An engine whose GPS-guided alignment leaves ``strayed`` of 40 photos far from their GPS. The one from
    the matches then is ``again``."""
    e = SurveyEngine([tmp_path], tmp_path / "out", SurveyOptions(), lambda _m: None)
    photos = _photos(40)
    for p in photos:
        p.yaw = p.pitch = 0.0
    e.photos.add(photos)
    e._locate(photos)
    names, gps = e.photos.kept, np.array([p.xyz for p in photos])
    flown = np.c_[10.0 * (np.arange(40) % 7), gps[:, 1:]]
    for p, at in zip(photos, flown):
        p.xyz = tuple(at)
    e.photos.find_looks()
    found = flown.copy()
    found[:strayed] += [0.0, 0.0, 500.0]
    model = SimpleNamespace(names=names, centres=found, rotations=np.tile(_survey()[1][:20], (2, 1, 1)),
                            points=np.zeros((0, 3)))

    def refine(_n, _r, _c, _l, sparse):
        (sparse / "0").mkdir(parents=True)
        (sparse / "0" / "images.bin").touch()
    monkeypatch.setattr(e.adjuster, "refine", refine)
    for name, value in (("read_model", lambda _d: model), ("subset", lambda m, _k: m), ("transformed", lambda m, *_a: m)):
        monkeypatch.setattr(E.io, name, value)
    monkeypatch.setattr(e, "_choose_pairs", lambda _n: [])
    monkeypatch.setattr(e, "_match", lambda *_a: None)
    monkeypatch.setattr(e, "_align_global", lambda n, _s: again(e, n))
    monkeypatch.setattr(e, "_align_local", lambda n, _s: again(e, n))
    return e, lambda: e._align_rounds(SimpleNamespace(close=lambda: None), names)


def test_a_guided_alignment_far_from_some_gps_starts_again_from_the_matches(tmp_path, monkeypatch):
    def again(e, names):
        e.placed_names = list(names)
        return "from the matches"
    for strayed in (0, 2, 3, 8):
        e, align = _guided(tmp_path / str(strayed), monkeypatch, strayed, again)
        assert (align() == "from the matches") == (e.aligner == "global") == (strayed >= 3)


def _fails(_e, _names):
    raise K.AlignError("their matches do not join enough of them")


def _forgets_and_fails(e, names):
    if e.frame.local:
        _fails(e, names)
    raise K.BadGps(names, "it does not fit")


def _places_few(e, names):
    e.placed_names = names[:20]
    return "from the matches"


@pytest.mark.parametrize("again", [_fails, _forgets_and_fails, _places_few])
def test_the_guided_alignment_is_kept_when_the_one_from_the_matches_fails(tmp_path, monkeypatch, again):
    e, align = _guided(tmp_path, monkeypatch, 8, again)
    look, at = dict(e.photos.look), e.photos.photos["005.jpg"].lat
    (model, fit), = align()
    assert (model / "images.bin").is_file() and fit.trusted
    assert e.placed_names == e.photos.kept and len(e.sites) == 1 and len(e.placed_looks()) == len(e.eyes) == 40
    assert e.aligner == "gps" and not e.frame.local and not e.forgotten
    assert e.photos.look == look and e.photos.photos["005.jpg"].lat == at


def test_cancelling_the_second_start_stops_the_alignment(tmp_path, monkeypatch):
    def cancel(e, names):
        e.stop()
        _fails(e, names)
    with pytest.raises(K.AlignError):
        _guided(tmp_path, monkeypatch, 8, cancel)[1]()


def _located(tmp_path, n, log=None):
    e = SurveyEngine([tmp_path], tmp_path / "out", SurveyOptions(), (log if log is not None else []).append)
    e.photos.add(_photos(n))
    e._locate(list(e.photos.photos.values()))
    return e, e.photos.kept


@pytest.mark.parametrize("wrong", [2, 6])
def test_the_wrong_gps_is_forgotten_and_all_of_it_when_most_is_wrong(tmp_path, wrong):
    log = []
    e, names = _located(tmp_path, 10, log)
    e._forget_gps(K.BadGps(names[:wrong], "it does not fit", [names]))
    assert e.frame.local == (wrong == 6)
    assert e._unlocated(names) == set(names if wrong == 6 else names[:2])
    assert set(e.photos.look) == (set(names) if wrong == 6 else set(names[2:]))
    assert ("no coordinate system" in log[-1]) == (wrong == 6) and "is not used" in log[-1]
    if wrong == 2:  # Found bit by bit, until most is.
        e._forget_gps(K.BadGps(names[2:5], "it does not fit", [names]))
        assert e.frame.local and len(e.photos.pairs()) == 45


@pytest.mark.parametrize("fits", [True, False])
def test_another_site_keeps_its_gps_only_when_it_is_good(tmp_path, fits):
    log = []
    e, names = _located(tmp_path, 30, log)
    e._forget_gps(K.BadGps(names[:12], "it does not fit", [names[:20]], fits))
    assert e.frame.local != fits and e._unlocated(names) == set(names[:20] if fits else names)
    assert ("a chunk of their own" in log[-1]) == fits


def test_photos_with_good_gps_that_make_no_site_do_not_stop_the_others(tmp_path, monkeypatch):
    e, names = _located(tmp_path, 30)
    e.aligner = "global"
    for name in ("_choose_pairs", "_match"):
        monkeypatch.setattr(e, name, lambda *_a: None)

    def globally(_names, _sparse):
        if not e.forgotten:
            raise K.BadGps(names[:20], "it does not fit", [names[:20]], True)
        raise RuntimeError("too few photos could be aligned together")
    monkeypatch.setattr(e, "_align_global", globally)
    monkeypatch.setattr(e, "_align_local", lambda *_a: "without GPS")
    assert e._align_rounds(SimpleNamespace(close=lambda: None), names) == "without GPS" and len(e.forgotten) == 30


def test_the_studio_follows_a_change_of_frame(tmp_path):
    e = EngineProcess([tmp_path], tmp_path / "out", SurveyOptions(), lambda _m: None)
    state = dict(stage="", timings={}, photo_count=0, unusable=0, used=0, pair_count=0, result={}, aligner="global",
                 count=(0, 0), error="", cameras=0)
    e._apply(state | {"frame": E.SiteFrame.around(45.0, 10.0, 100.0).to_json()})
    assert not e.frame.local
    e._apply(state | {"frame": E.SiteFrame.unplaced().to_json()})
    assert e.frame.local
