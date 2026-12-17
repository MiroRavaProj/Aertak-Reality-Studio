"""The focal length of cameras that do not record it, and the groups of photos matches leave apart."""
import numpy as np
import pytest

from engine.sfm import focal as F
from engine.sfm import reference as ref
from engine.survey import aligner as K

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


def _estimate(kp, pairs):
    f = F.estimate(kp, pairs, np.ones(len(kp), bool), CENTRE, WIDTH)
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
        off = np.abs(F._distance(F._fundamental(a, b, WIDTH), *ahead)[0]) * WIDTH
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


def test_no_focal_length_when_halves_of_the_photos_disagree():
    lengths = np.geomspace(*F.RANGE, F.LENGTHS)
    pairs = np.array([(i, j) for i in range(12) for j in range(i + 1, 12)])

    def cost(of):
        return np.array([200 * np.log(lengths / f) ** 2 for f in of])
    assert F.choose(cost(np.full(len(pairs), 0.7)), pairs, lengths) == pytest.approx(0.7, rel=0.02)
    first = pairs[:, 0] < 4
    assert F.choose(cost(np.where(first, 0.45, 1.4)), pairs, lengths) is None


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


class _Adjuster(K.Aligner):
    """An aligner whose adjustment ends as told: focal length started from -> (found, stretch, simpler)."""

    def __init__(self, tmp_path, told, ends, unrecorded=True):
        self.said, self.starts, self.told, self.ends = [], [], told, ends
        super().__init__(tmp_path, tmp_path, tmp_path / "database.db", self.said.append)
        self.recorded = not unrecorded

    def start_from_matches(self, names, gps=None):
        self.unrecorded, self.estimate = not self.recorded, 0.0 if self.focal else self.told
        self.starts.append(self.focal or self.told or K.DEFAULT_FOCAL)
        return names, np.zeros((len(names), 3, 3)), np.zeros((len(names), 3))

    def refine(self, names, rotations, centres, looks, sparse):
        end = self.ends[self.starts[-1]]
        if isinstance(end, Exception):
            raise end
        f, stretch, self.simpler = end
        self.lenses = np.array([[f, stretch]])
        sparse.mkdir()
        (sparse / "from").write_text(str(self.starts[-1]))

    def align(self, tmp_path):
        got = self.align_from_matches(["a", "b", "c"], None, lambda _, r, c: (r, c, c), tmp_path / "sparse")
        assert got == ["a", "b", "c"] and not list(tmp_path.glob("tried*")) and self.focal is None
        return float((tmp_path / "sparse" / "from").read_text())


GOOD = (0.74, 0.005, False)


def _uncertain(said):
    return any("uncertain" in line for line in said)


def test_a_lens_that_confirms_the_matches_is_taken_at_once(tmp_path):
    for k, end in enumerate([GOOD, (0.74, 0.005, True)]):
        a = _Adjuster(tmp_path / str(k), 0.72, {0.72: end})
        (tmp_path / str(k)).mkdir()
        assert a.align(tmp_path / str(k)) == 0.72 and a.starts == [0.72] and not a.said


@pytest.mark.parametrize("end", [(0.69, 0.046, True), (0.56, 0.51, True), (0.71, 0.005, False),
                                 K.LensError("the adjustment diverged"), K.AlignError("too little overlap")])
def test_a_wrong_focal_length_is_not_taken_over(tmp_path, end):
    """Issue 34 began from 0.31 image widths and ended with focal lengths 4.6% apart."""
    a = _Adjuster(tmp_path, 0.5, {0.5: end, 1.2: GOOD, 0.7: GOOD})
    a.align(tmp_path)
    assert a.starts[:2] == [0.5, 1.2] and not _uncertain(a.said)


def test_where_the_matches_do_not_tell_two_starts_must_agree(tmp_path):
    a = _Adjuster(tmp_path, 0.0, {1.2: GOOD, 0.7: (0.75, 0.004, False)})
    assert a.align(tmp_path) == 0.7 and a.starts == [1.2, 0.7]
    assert "hardly tell" in a.said[-1]


def test_an_uncertain_focal_length_is_said_and_the_usual_one_kept(tmp_path):
    a = _Adjuster(tmp_path, 0.0, {1.2: (0.8, 0.001, False), 0.7: (0.4, 0.001, False)})
    assert a.align(tmp_path) == 1.2 and _uncertain(a.said)


def test_photos_that_record_their_focal_length_are_aligned_once(tmp_path):
    a = _Adjuster(tmp_path, 0.0, {1.2: (0.4, 0.2, True)}, unrecorded=False)
    a.align(tmp_path)
    assert len(a.starts) == 1 and not a.said
    failing = _Adjuster(tmp_path, 0.0, {1.2: K.LensError("the adjustment diverged")}, unrecorded=False)
    with pytest.raises(K.LensError):
        failing.align(tmp_path)
    assert len(failing.starts) == 1


def test_photos_that_do_not_overlap_are_not_tried_again(tmp_path):
    a = _Adjuster(tmp_path, 0.0, {1.2: K.AlignError("the photos do not overlap enough")})
    with pytest.raises(K.AlignError):
        a.align(tmp_path)
    assert a.starts == [1.2]
