"""Pairs of photos without GPS chosen by what they show (#79): a count of how many of one photo's
largest-scale descriptors pass the ratio test against another's, on the GPU as on the CPU, and each
photo's best partners kept by score, with ties to the lower index."""
from __future__ import annotations

import numpy as np
import pytest

from engine.sfm.matching import Matcher, count_cpu


@pytest.fixture
def gpu(gpu_device):
    from engine.backend.compute.gpu import CommandRecorder, GpuRuntime
    from engine.backend.compute.kernels import KernelLibrary
    from engine.sfm.gpu import Gpu
    return Gpu(gpu_device, CommandRecorder(GpuRuntime(gpu_device)), KernelLibrary(gpu_device))


def _descriptors(rng, n: int, like: np.ndarray | None = None, noise: float = 0.0) -> np.ndarray:
    """SIFT-like rows: non-negative, of norm 512 as bytes; near ``like``'s rows with ``noise``."""
    x = rng.random((n, 128)) ** 3 if like is None else like.astype(float) / 512 + noise * rng.random((n, 128))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return np.minimum(np.round(512 * x), 255).astype(np.uint8)


def _buffer(gpu, rows: np.ndarray):
    from engine.sfm.state import _USAGE
    b = gpu.device.create_buffer(size=max(rows.nbytes, 4), usage=_USAGE)
    b.copy_from_numpy(np.ascontiguousarray(rows))
    return b


@pytest.mark.parametrize("route", ["dp4a", "bytes"])
def test_the_counts_on_the_gpu_are_those_of_the_cpu(gpu, monkeypatch, route):
    import engine.sfm.matching as M
    monkeypatch.setitem(M._ROUTE, (gpu.device.info.adapter_name, str(gpu.device.info.type)), route)
    rng = np.random.default_rng(1)
    photos = [_descriptors(rng, n) for n in (700, 513, 64, 1, 300)]
    photos.append(_descriptors(rng, 600, photos[0][:600], 0.05))  # Shares most of photo 0.
    query = np.concatenate([p[:512] for p in photos])
    offset = np.concatenate([[0], np.cumsum([min(len(p), 512) for p in photos])])
    jobs, expected = [], []
    for q in range(len(photos)):
        for t in range(len(photos)):
            if q != t:
                n = min(len(photos[q]), 512)
                jobs.append((offset[q], n, offset[t], min(len(photos[t]), 512)))
                expected.append(count_cpu(photos[q][:512], photos[t][:512]))
    got = Matcher(gpu.commands, gpu.kernels).count(_buffer(gpu, query), _buffer(gpu, query), np.array(jobs), 512)
    assert got.tolist() == expected
    assert max(expected) > 300 and min(expected) < 20  # Real overlap and none, both counted.
    # Against one photo's full rows as the train side, offset 0.
    full = _buffer(gpu, photos[0])
    jobs = [(offset[q], min(len(photos[q]), 512), 0, len(photos[0])) for q in range(1, len(photos))]
    got = Matcher(gpu.commands, gpu.kernels).count(_buffer(gpu, query), full, np.array(jobs), 512)
    assert got.tolist() == [count_cpu(p[:512], photos[0]) for p in photos[1:]]


def test_top_partners_keeps_the_best_k_ties_to_the_lower_index():
    from engine.survey.retrieval import TopPartners
    top = TopPartners(6, 2, 4)
    for i, j, s in [(0, 1, 10), (0, 2, 10), (0, 3, 10), (0, 4, 3), (4, 5, 4), (1, 2, 50)]:
        top.add(i, j, s)
    # Photo 0: 1, 2 and 3 tie at 10, so 1 and 2. Below 4: never. Photo 3 keeps its one partner, 0.
    assert top.pairs() == [(0, 1), (0, 2), (0, 3), (1, 2), (4, 5)]
    assert sorted(-b for _, b in top.heaps[0]) == [1, 2]
    assert TopPartners(3, 0, 1).pairs() == []


class _Counts:
    """A stand-in for Correspondences: the counts of both stages on the CPU."""

    def __init__(self, photos):
        from engine.sfm.correspondences import largest_scale
        self.full = photos
        self.largest = {n: largest_scale(k, d) for n, (k, d) in photos.items()}
        self.shortlisted = self.scored = 0

    def shortlist(self, names, pairs, rows=256):
        self.shortlisted += len(pairs)
        return np.array([count_cpu(self.largest[names[i]][:rows], self.largest[names[j]][:rows]) for i, j in pairs])

    def score(self, names, pairs, rows=512):
        self.scored += len(pairs)
        return np.array([count_cpu(self.largest[names[q]][:rows], self.full[names[t]][1]) for q, t in pairs])


def _scene(rng, places: int, per_place: int, features: int = 600):
    """Photos of ``places`` unrelated places, ``per_place`` views of each that share most features."""
    photos = {}
    for p in range(places):
        base = _descriptors(rng, features)
        for v in range(per_place):
            keypoints = np.zeros((features, 6))
            keypoints[:, 2] = keypoints[:, 5] = rng.random(features) + 1
            photos[f"p{p}_v{v}.jpg"] = (keypoints, _descriptors(rng, features, base, 0.04))
    return photos


def test_photos_are_paired_with_the_views_of_their_own_place():
    from engine.survey.retrieval import by_content
    photos = _scene(np.random.default_rng(2), places=4, per_place=5)
    names = sorted(photos)
    found = _Counts(photos)
    choice = by_content(found, names, k=4)
    place = [n.split("_")[0] for n in names]
    assert choice.pairs and all(place[i] == place[j] for i, j in choice.pairs)
    assert len(choice.pairs) == 4 * 10  # Each view with its 4 others: every pair of a place, once.
    assert found.shortlisted == 0 and found.scored == 2 * 190  # Below SHORTLIST_FROM: every pair, both ways.
    shortlisted = _Counts(photos)
    again = by_content(shortlisted, names, k=4, shortlist_from=10, coarse=6)
    assert again.pairs == choice.pairs and shortlisted.shortlisted == 190 and shortlisted.scored < 2 * 190


def test_a_group_left_apart_gets_its_best_partners_outside_it_not_every_pair():
    from engine.survey.retrieval import ContentChoice, outside_partners
    photos = _scene(np.random.default_rng(3), places=2, per_place=6)
    names = sorted(photos)
    found = _Counts(photos)
    choice = ContentChoice(names, [])
    groups = [names[:9], names[9:]]  # p1_v3..v5 left apart from the other views of p1.
    more = outside_partners(found, choice, groups, k=2)
    assert len(more) <= 3 * 2 and all(any(n in names[9:] for n in p) for p in more)
    assert all(a.split("_")[0] == b.split("_")[0] for a, b in more)  # Their own place's other views.
    assert len(more) >= 3


def _photos(tmp_path, names):
    from engine.survey.photos import Photo
    nan = float("nan")
    return [Photo(name=n, path=tmp_path / n, lat=nan, lon=nan, alt=nan, width=8, height=8, stream=n.split("/")[0],
                  order=k) for k, n in enumerate(names)]


def test_clips_are_read_from_the_names_in_frame_order(tmp_path):
    from engine.survey.pairs import PhotoSet
    s = PhotoSet(video_stride=1)
    s.add(_photos(tmp_path, [f"a/frame_{i:06d}.jpg" for i in (3, 1, 2, 0)] + ["b/x_1.jpg", "b/x_2.jpg", "c/one.jpg"]))
    assert s.clips_of(s.kept) == [[f"a/frame_{i:06d}.jpg" for i in range(4)]]  # b has 2 frames, c none.


def test_window_pairs_are_the_next_frames_and_powers_of_two_ahead():
    from engine.survey.pairs import window_pairs
    seq = [f"f{i:03d}" for i in range(40)]
    pairs = window_pairs(seq, window=8, powers=6)
    ahead = {int(b[1:]) - int(a[1:]) for a, b in pairs}
    assert ahead == set(range(1, 9)) | {16, 32}
    assert ("f000", "f032") in pairs and ("f008", "f040") not in pairs
    assert len(pairs) == sum(min(8, 39 - i) for i in range(40)) + (40 - 16) + (40 - 32)


def test_a_clip_is_a_sequence_only_when_its_next_frames_match():
    from engine.survey.pairs import is_sequence, next_pairs
    seq = [f"f{i}" for i in range(11)]
    links = next_pairs(seq)
    assert is_sequence(seq, {p: 40 for p in links[:7]})       # 7 of 10
    assert not is_sequence(seq, {p: 40 for p in links[:6]})   # 6 of 10: photos sorted by name
    assert not is_sequence(seq, {p: 14 for p in links})       # too few inliers each
    assert not is_sequence(["one"], {})


def test_loops_come_from_content_partners_far_along_or_off_the_sequence():
    from engine.survey.retrieval import ContentChoice, loop_partners
    names = [f"f{i:03d}" for i in range(100)] + ["still"]
    place = {n: (0, i) for i, n in enumerate(names[:100])}
    scores = {(0, 1): 90, (0, 40): 30, (0, 80): 20, (0, 100): 10, (5, 50): 3, (10, 60): 50}
    pairs = loop_partners(ContentChoice(names, [], scores), place, k=2, gap=32)
    assert ("f000", "f001") not in pairs and ("f005", "f050") not in pairs  # Too near; below MIN_SCORE.
    assert pairs == {("f000", "f040"), ("f000", "f080"), ("f010", "f060")}  # f000 keeps its 2 best: 30 and 20.


def _edges(R, pairs, wrong=(), rng=None):
    from scipy.spatial.transform import Rotation
    from engine.sfm.mapper import Edge
    out = []
    for i, j in pairs:
        rel = R[j] @ R[i].T
        if (i, j) in wrong:
            rel = Rotation.from_rotvec(rng.normal(size=3) * 0.8).as_matrix() @ rel
        out.append(Edge(i, j, rel, np.array([1.0, 0, 0]), 100, np.zeros((0, 2), int)))
    return out


def _err(R, truth):
    from engine.sfm.mapper import _log
    turn = truth[0].T @ R[0]  # The averaged rotations are up to one world rotation.
    return np.degrees(np.linalg.norm(_log(np.einsum("nab,bc,ndc->nad", R, turn.T, truth)), axis=1)).max()


def test_pairs_whose_triangles_do_not_close_are_dropped_before_the_tree():
    from scipy.spatial.transform import Rotation
    from engine.sfm.mapper import average_rotations, closed_triangles
    rng = np.random.default_rng(4)
    n = 30
    truth = Rotation.random(n, random_state=rng).as_matrix()
    pairs = [(i, j) for i in range(n) for j in range(i + 1, min(n, i + 6))]
    wrong = {pairs[k] for k in rng.choice(len(pairs), len(pairs) // 10, replace=False)}
    edges = _edges(truth, pairs, wrong, rng)
    closed, total = closed_triangles(n, edges)
    bad = np.array([p in wrong for p in pairs])
    assert (closed[bad] < 0.5 * total[bad]).all()
    assert (closed[~bad] < 0.5 * total[~bad]).sum() <= 0.05 * (~bad).sum()  # A right pair beside two wrong ones.
    R, reached, kept = average_rotations(n, edges)
    assert reached.all() and not kept[bad].any() and _err(R, truth) < 0.01


def test_a_right_pair_its_triangles_set_aside_is_kept_for_the_positions():
    from scipy.spatial.transform import Rotation
    from engine.sfm.mapper import average_rotations, closed_triangles
    rng = np.random.default_rng(8)
    n = 30
    truth = Rotation.random(n, random_state=rng).as_matrix()
    pairs = [(i, j) for i in range(n) for j in range(i + 1, min(n, i + 6))]
    wrong = {pairs[k] for k in rng.choice(len(pairs), len(pairs) // 10, replace=False)}
    edges = _edges(truth, pairs, wrong, rng)
    closed, total = closed_triangles(n, edges)
    bad = np.array([p in wrong for p in pairs])
    aside = ~bad & (closed < 0.5 * total)  # Right pairs beside two wrong ones.
    assert aside.any()
    _, _, kept = average_rotations(n, edges)
    assert kept[aside].all() and not kept[bad].any()


def test_video_order_keeps_a_wrong_loop_pair_from_bending_the_chain():
    from scipy.spatial.transform import Rotation
    from engine.sfm.mapper import average_rotations
    rng = np.random.default_rng(5)
    n = 60
    steps = Rotation.from_rotvec(rng.normal(size=(n, 3)) * 0.03).as_matrix()
    truth = [np.eye(3)]
    for k in range(1, n):
        truth.append(steps[k] @ truth[-1])
    truth = np.array(truth)
    chain = [(i, i + 1) for i in range(n - 1)]
    loops = [(i, i + 40) for i in range(0, n - 40, 4)]
    wrong = {loops[1]}
    edges = _edges(truth, chain + loops, wrong, rng)
    for e in edges:
        if (e.i, e.j) in wrong:
            e.inliers = 10_000  # Strong enough to be taken first without the order.
    frames = np.stack([np.zeros(n, int), np.arange(n)], 1)
    R, _, kept = average_rotations(n, edges, frames=frames, triangles=False)
    k = (chain + loops).index(loops[1])
    assert not kept[k] and _err(R, truth) < 0.01


def test_a_pair_taken_from_one_place_only_turns():
    from scipy.spatial.transform import Rotation
    from engine.sfm.mapper import ROTATION_ONLY, parallax
    rng = np.random.default_rng(6)
    R = Rotation.from_rotvec([0.0, 0.3, 0.05]).as_matrix()
    X = rng.uniform([-5, -5, 8], [5, 5, 20], (300, 3))
    a = X[:, :2] / X[:, 2:]
    for shift, only in ((np.zeros(3), True), (np.array([1.0, 0, 0]), False)):
        Y = X @ R.T + shift
        b = Y[:, :2] / Y[:, 2:]
        assert (parallax(a, b, R) < ROTATION_ONLY) == only


def test_the_top_pairs_at_once_are_those_of_the_heaps():
    from engine.survey.retrieval import TopPartners, all_pairs, top_pairs
    rng = np.random.default_rng(7)
    n = 60
    pairs = all_pairs(n)
    scores = rng.integers(0, 12, len(pairs))  # Many ties.
    for k, least in ((1, 0), (5, 4), (24, 4), (100, 1)):
        top = TopPartners(n, k, least)
        top.add_all(pairs, scores)
        assert [tuple(p) for p in top_pairs(n, pairs, scores, k, least).tolist()] == top.pairs()


def test_the_shortlist_in_blocks_is_the_shortlist_at_once(monkeypatch):
    """Stage one keeps each photo's best partners block by block; the result is that of all pairs at once."""
    import engine.survey.retrieval as R

    class Random:
        def __init__(self):
            self.rng = np.random.default_rng(8)
            self.seen = {}

        def shortlist(self, names, pairs, rows=256):
            return np.array([self.seen.setdefault(tuple(p), int(self.rng.integers(0, 30))) for p in pairs.tolist()])

        def score(self, names, pairs, rows=512):
            return np.array([self.seen[tuple(sorted(p))] + 5 for p in pairs.tolist()])

    names = [f"p{i:03d}" for i in range(90)]
    found = Random()
    whole = R.by_content(found, names, k=5, shortlist_from=10, coarse=7)
    monkeypatch.setattr(R, "SHORTLIST_PAIRS", 3 * 90)  # Blocks of 3 photos' pairs.
    small = R.by_content(found, names, k=5, shortlist_from=10, coarse=7)
    assert small.candidates == whole.candidates and small.pairs == whole.pairs
    expected = R.top_pairs(90, R.all_pairs(90), [found.seen[tuple(p)] for p in R.all_pairs(90).tolist()], 7, 1)
    assert small.candidates == len(expected)
