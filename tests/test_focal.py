"""The focal length of cameras that do not record it, and the groups of photos matches leave apart."""
import numpy as np
import pytest

from engine.sfm import focal as F
from engine.sfm import reference as ref

WIDTH, HEIGHT = 2000.0, 1125.0
CENTRE = np.array([WIDTH, HEIGHT]) / 2


def _frames(f, rotations, centres, points, wrong=0.0, k1=0.0, seed=0):
    """(keypoints, pairs) of a camera of focal length ``f`` (image widths) with 0.3 px of noise;
    ``wrong``: the share of false matches, ``k1``: barrel distortion."""
    rng = np.random.default_rng(seed)
    kp, seen = [], []
    for R, c in zip(rotations, centres):
        x = (points - c) @ R.T
        u = x[:, :2] / np.maximum(x[:, 2:], 1e-6)
        u = u * (1 + k1 * (u ** 2).sum(1, keepdims=True))
        u = f * WIDTH * u + CENTRE + rng.normal(0, 0.3, u.shape)
        kp.append(u)
        seen.append((x[:, 2] > 0.1) & (u > 0).all(1) & (u < [WIDTH, HEIGHT]).all(1))
    pairs = []
    for i in range(len(kp)):
        for j in range(i + 1, len(kp)):
            both = np.flatnonzero(seen[i] & seen[j])[:400]
            other = both.copy()
            some = rng.random(len(both)) < wrong
            other[some] = rng.permutation(other[some])
            if len(both) >= 15:
                pairs.append((i, j, np.column_stack([both, other])))
    return kp, pairs


def _around(f, n=12, seed=3, **kw):
    """Frames from all around a scene with depth."""
    rng = np.random.default_rng(seed)
    spread = 1 / max(1.0, f)
    rotations = ref.so3_exp(rng.normal(0, 0.15 * spread, (n, 3)))
    half = 15 * np.array([1, HEIGHT / WIDTH, 0.8]) / f
    points = rng.uniform(-1, 1, (1500, 3)) * half + [0, 0, 30]
    return _frames(f, rotations, rng.uniform(-6, 6, (n, 3)) * spread, points, **kw)


def _strip(f, n=24, relief=0.0, seed=5):
    """A straight, steady flight looking straight down on ground with ``relief`` (share of the height)."""
    rng = np.random.default_rng(seed)
    points = np.column_stack([rng.uniform(-1.5, 4, 9000), rng.uniform(-0.6, 0.6, 9000), 1 + relief * rng.normal(size=9000)])
    centres = np.column_stack([np.arange(n) * 0.1, np.zeros(n), np.zeros(n)]) + rng.normal(0, 0.002, (n, 3))
    return _frames(f, ref.so3_exp(rng.normal(0, 0.004, (n, 3))), centres, points, wrong=0.1)


def _distance(E, a, b):
    """The matches' Sampson distance from ``E``."""
    to_b, to_a = a @ E.T, b @ E
    return (b * to_b).sum(1) / np.sqrt((to_b[:, :2] ** 2).sum(1) + (to_a[:, :2] ** 2).sum(1))


def _estimate(kp, pairs):
    f, _ = F.estimate(kp, pairs, np.ones(len(kp), bool), CENTRE, WIDTH)
    return None if f is None else f / WIDTH


@pytest.mark.parametrize("f", [0.42, 0.5, 0.6, 0.73, 1.2, 2.5])
def test_the_focal_length_the_matches_agree_on(f):
    assert _estimate(*_around(f, wrong=0.25)) == pytest.approx(f, rel=0.03)


def test_the_fundamental_matrix_fits_its_matches_among_false_ones():
    """It was sought in image widths, where MAGSAC is tens of pixels off once some matches are false."""
    kp, pairs = _around(0.73, wrong=0.25)
    for i, j, m in pairs[:20]:
        a, b = (kp[i][m[:, 0]] - CENTRE) / WIDTH, (kp[j][m[:, 1]] - CENTRE) / WIDTH
        ahead = [np.column_stack([x, np.ones(len(x))])[m[:, 0] == m[:, 1]] for x in (a, b)]
        off = np.abs(_distance(F._fundamental(a * WIDTH, b * WIDTH, WIDTH), *ahead)) * WIDTH
        assert np.median(off) < 0.5


@pytest.mark.parametrize("relief", [0.0, 0.01, 0.03])
def test_a_steady_flight_over_flat_ground_gives_no_wrong_focal_length(relief):
    """Issue 34: such matches fit nearly every length, and once told 0.31 image widths for 0.79."""
    for seed in range(4):
        f = _estimate(*_strip(0.79, relief=relief, seed=seed))
        assert f is None or f == pytest.approx(0.79, rel=0.15)


def test_no_focal_length_from_false_matches_too_few_pairs_or_an_impossible_lens():
    rng = np.random.default_rng(0)
    kp = [rng.uniform(0, 1, (300, 2)) * [WIDTH, HEIGHT] for _ in range(8)]
    same = np.column_stack([np.arange(300)] * 2)
    assert _estimate(kp, [(i, j, same) for i in range(8) for j in range(i + 1, 8)]) is None
    kp, pairs = _around(0.73)
    assert _estimate(kp, pairs[:5]) is None
    assert _estimate(*_around(0.31)) is None


def test_groups_the_matches_leave_apart_are_paired():
    from engine.survey.retrieval import apart, between
    names = [f"p{k:02d}" for k in range(12)]
    groups = apart(names, [(names[k], names[k + 1]) for k in range(11) if k not in (6, 10)])
    assert [len(g) for g in groups] == [7, 4, 1]
    pairs = between(groups)
    assert len(pairs) == 7 * 4 + 7 + 4 and ("p00", "p11") in pairs and ("p00", "p01") not in pairs
    big = [[f"a{k:04d}" for k in range(900)], [f"b{k:04d}" for k in range(100)]]
    assert 1000 < len(between(big, 5000)) <= 5000
    assert not between([names])


def _fundamentals(f, n=40, wrong=0, seed=1, cameras=None):
    """F (for centred points, in image widths) of ``n`` random pairs of cameras of focal lengths ``f``
    (per camera; ``cameras`` (n, 2) says whose), ``wrong`` of them random."""
    rng = np.random.default_rng(seed)
    f = np.atleast_1d(np.asarray(f, float))
    cameras = np.zeros((n, 2), int) if cameras is None else np.asarray(cameras)
    out = []
    for k, (a, b) in enumerate(cameras):
        R = ref.so3_exp(rng.normal(0, 0.3, (1, 3)))[0]
        t = rng.normal(size=3)
        tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
        Fk = np.diag([1 / f[b], 1 / f[b], 1.0]) @ tx @ R @ np.diag([1 / f[a], 1 / f[a], 1.0])
        if k < wrong:
            Fk = rng.normal(size=(3, 3))
        out.append(Fk / np.linalg.norm(Fk))
    return np.array(out), cameras


@pytest.mark.parametrize("f", [0.45, 0.7, 1.5])
def test_the_view_graph_fits_the_focal_length_all_pairs_share(f):
    Fs, cameras = _fundamentals(f, wrong=6)
    got, done, _ = F.calibrate(Fs, cameras, np.array([1.2]), np.array([True]))
    assert done[0] and got[0] == pytest.approx(f, rel=1e-3)


def test_the_view_graph_fits_two_cameras_through_the_pairs_between_them():
    cameras = np.array([[0, 0]] * 20 + [[1, 1]] * 20 + [[0, 1]] * 20)
    Fs, _ = _fundamentals([0.8, 1.6], n=60, cameras=cameras)
    got, done, _ = F.calibrate(Fs, cameras, np.array([1.2, 1.2]), np.array([True, True]))
    assert done.all() and np.allclose(got, [0.8, 1.6], rtol=1e-3)
    got, done, _ = F.calibrate(Fs, cameras, np.array([0.8, 1.2]), np.array([False, True]))  # One known.
    assert done.tolist() == [False, True] and np.allclose(got, [0.8, 1.6], rtol=1e-3)
    got, done, _ = F.calibrate(Fs[:2], cameras[:2], np.array([1.2, 1.2]), np.array([True, True]))
    assert not done.any() and np.allclose(got, 1.2)  # Too few pairs: left at the start.


def test_where_the_vote_abstains_the_view_graph_tells_the_focal_length(monkeypatch):
    """#86: one camera's pairs fitted at once, from several starts, kept when most random halves agree."""
    kp, pairs = _around(0.73, wrong=0.25)
    monkeypatch.setattr(F, "vote", lambda *a: None)
    f, how = F.estimate(kp, pairs, np.ones(len(kp), bool), CENTRE, WIDTH)
    assert how == "graph" and f / WIDTH == pytest.approx(0.73, rel=0.03)
    f, how = F.estimate(kp, pairs, np.ones(len(kp), bool), CENTRE, WIDTH, graph=False)
    assert (f, how) == (None, "")
