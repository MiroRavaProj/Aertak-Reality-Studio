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


def test_video_frames_pair_with_the_next_frames_of_their_video(tmp_path):
    from engine.survey.pairs import PhotoSet
    from engine.survey.photos import Photo
    photos = [Photo(name=f"{clip}/frame_{i:06d}.jpg", path=tmp_path / clip / f"frame_{i:06d}.jpg", lat=float("nan"),
                    lon=float("nan"), alt=float("nan"), width=8, height=8, stream=clip, order=i)
              for clip in ("a", "b") for i in range(5)]
    photos.append(Photo(name="x/IMG_1.jpg", path=tmp_path / "x" / "IMG_1.jpg", lat=float("nan"), lon=float("nan"),
                        alt=float("nan"), width=8, height=8, stream="x", order=0))
    s = PhotoSet(video_stride=1)
    s.add(photos)
    pairs = s.sequence_pairs(s.kept, following=2)
    assert ("a/frame_000000.jpg", "a/frame_000002.jpg") in pairs and len(pairs) == 2 * (2 + 2 + 2 + 1)
    assert not any("IMG" in a or "IMG" in b or a[0] != b[0] for a, b in pairs)
