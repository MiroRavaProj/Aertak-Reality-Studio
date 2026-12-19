# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Pairs of photos that look alike, for photos without GPS: their sequence only pairs neighbours,
so separate clips (or far parts of one) showing the same place are never matched. Each photo's
SIFT descriptors are summed into a VLAD signature (residuals to WORDS visual words, a codebook
learned from the photos themselves); each photo is then paired with its NEAREST most alike.
Groups of photos the matches still leave apart are then paired in full (:func:`pairs_between`)."""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from engine.sfm.database import MAX_IMAGE_ID, Database

WORDS = 64
SAMPLE = 100  # descriptors of each photo the codebook learns from
NEAREST = 10
TIED = 50        # inliers of a pair that ties its two photos together
MOST_BETWEEN = 20_000  # pairs tried between the groups left apart
PARTNERS = 24      # each photo's best partners by content (#79)
MIN_SCORE = 4      # descriptors that must pass the ratio test for a pair to count
SHORTLIST_FROM = 200  # photos from which every pair is first scored on 256 descriptors a side
SHORTLIST = 128    # each photo's partners kept by that first stage
SHORTLIST_PAIRS = 1 << 22  # pairs counted in one block of it
OUTSIDE = 8        # partners outside its group for each photo of a group the matches leave apart


def codebook(sample: np.ndarray, words: int = WORDS, rounds: int = 10, seed: int = 0) -> np.ndarray:
    """``words`` centres of the rows of ``sample`` by k-means."""
    rng = np.random.default_rng(seed)
    centres = sample[rng.choice(len(sample), min(words, len(sample)), replace=False)].copy()
    for _ in range(rounds):
        word = _nearest(sample, centres)
        for k in range(len(centres)):
            mine = sample[word == k]
            if len(mine):
                centres[k] = mine.mean(0)
    return centres


def _nearest(x: np.ndarray, centres: np.ndarray) -> np.ndarray:
    return (x @ centres.T - 0.5 * (centres * centres).sum(1)).argmax(1)


def signature(descriptors: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """The VLAD of a photo: per word the sum of its descriptors' residuals, each word's part
    and then the whole (after a square root of each value) of unit length."""
    v = np.zeros_like(centres)
    if len(descriptors):
        x = descriptors.astype(np.float32)
        word = _nearest(x, centres)
        np.add.at(v, word, x - centres[word])
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    v = np.sign(v) * np.sqrt(np.abs(v))
    v = v.reshape(-1)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def alike(descriptors: list[np.ndarray], nearest: int = NEAREST, seed: int = 0) -> set[tuple[int, int]]:
    """(i, j), i < j: each photo with the ``nearest`` others most alike."""
    rng = np.random.default_rng(seed)
    sample = np.concatenate([d[rng.choice(len(d), min(SAMPLE, len(d)), replace=False)] for d in descriptors
                             if len(d)]).astype(np.float32)
    centres = codebook(sample, seed=seed)
    sig = np.stack([signature(d, centres) for d in descriptors])
    score = sig @ sig.T
    np.fill_diagonal(score, -np.inf)
    best = np.argsort(-score, axis=1)[:, :nearest]
    return {(min(i, int(j)), max(i, int(j))) for i, row in enumerate(best) for j in row}


def similar_pairs(database: Path, names: list[str], nearest: int = NEAREST) -> set[tuple[str, str]]:
    """Name pairs (a < b) of the photos most alike, from their descriptors in the database."""
    with Database(database) as db:
        ids = db.image_ids()
        found = [n for n in names if n in ids]
        descriptors = [np.asarray(db.read_features(ids[n])[1]) for n in found]
    if len(found) < 3:
        return set()
    return {tuple(sorted((found[i], found[j]))) for i, j in alike(descriptors, nearest)}


def apart(names: list[str], tied: list[tuple[str, str]]) -> list[list[str]]:
    """The groups of ``names`` that the ``tied`` pairs connect, largest first."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    at = {n: k for k, n in enumerate(names)}
    ij = np.array([(at[a], at[b]) for a, b in tied if a in at and b in at], int).reshape(-1, 2)
    _, label = connected_components(coo_matrix((np.ones(len(ij)), (ij[:, 0], ij[:, 1])),
                                               shape=(len(names), len(names))), directed=False)
    groups: dict[int, list[str]] = {}
    for n, k in zip(names, label):
        groups.setdefault(int(k), []).append(n)
    return sorted(groups.values(), key=len, reverse=True)


def between(groups: list[list[str]], most: int = MOST_BETWEEN) -> set[tuple[str, str]]:
    """Every pair (a < b) of photos of different groups; of evenly spaced photos of each group
    when that is more than ``most``."""
    step = 1
    while True:
        some = [g[::step] for g in groups]
        sizes = np.array([len(g) for g in some])
        if (sizes.sum() ** 2 - (sizes ** 2).sum()) // 2 <= most or step >= max(map(len, groups)):
            break
        step += 1
    out = {tuple(sorted((a, b))) for k, g in enumerate(some) for h in some[k + 1:] for a in g for b in h}
    return out if len(out) <= most else set(sorted(out)[::len(out) // most + 1])


def inlier_counts(database: Path) -> dict[tuple[str, str], int]:
    """The verified inliers of every pair matched so far, by names (a < b)."""
    with Database(database) as db:
        name = {i: n for n, i in db.image_ids().items()}
        out = {}
        for pair, rows in db.db.execute("select pair_id, rows from two_view_geometries"):
            a, b = divmod(pair, MAX_IMAGE_ID)
            if a in name and b in name:
                out[tuple(sorted((name[a], name[b])))] = int(rows)
        return out


def loop_partners(choice: ContentChoice, place: dict[str, tuple[int, int]], k: int, gap: int,
                  min_score: int = MIN_SCORE) -> set[tuple[str, str]]:
    """Each frame of a sequence (``place``: (sequence, position)) with its ``k`` best-scoring
    content partners at least ``gap`` frames away or in another sequence or none: the pairs that
    close a video's loops."""
    names = choice.names
    best: dict[int, list[tuple[int, int]]] = {}
    for (i, j), c in choice.scores.items():
        if c < min_score:
            continue
        a, b = place.get(names[i]), place.get(names[j])
        if a is not None and b is not None and a[0] == b[0] and abs(a[1] - b[1]) < gap:
            continue
        for p, q in ((i, j), (j, i)):
            if names[p] in place:
                best.setdefault(p, []).append((c, -q))
    return {tuple(sorted((names[p], names[-q]))) for p, scored in best.items() for _, q in heapq.nlargest(k, scored)}


def tied_pairs(database: Path) -> list[tuple[str, str]]:
    """The pairs of photos that the matches so far tie together."""
    with Database(database) as db:
        name = {i: n for n, i in db.image_ids().items()}
        return [(name[a], name[b]) for a, b in (divmod(row[0], MAX_IMAGE_ID) for row in db.db.execute(
            "select pair_id from two_view_geometries where rows >= ?", (TIED,))) if a in name and b in name]


def groups_apart(database: Path, names: list[str], located: set[str] = frozenset()) -> list[list[str]]:
    """The groups of photos that the matches so far leave apart, largest first (one when all hang
    together). With ``located`` photos, only the groups without any of them count, after one of all
    the rest: GPS already says which of the others lie apart."""
    groups = apart(names, tied_pairs(database))
    if not located:
        return groups
    loose = [g for g in groups if not located.intersection(g)]
    alone = {n for g in loose for n in g}
    rest = [n for n in names if n not in alone]
    return [rest, *loose] if loose and rest else [names]


def pairs_between(database: Path, names: list[str], located: set[str] = frozenset()) -> tuple[int, set[tuple[str, str]]]:
    """(groups, pairs): the groups of photos that the matches so far leave apart, and the pairs
    to try between them; none when all hang together. With ``located`` photos, only the groups
    without any of them count: GPS already says which of the others lie apart."""
    groups = groups_apart(database, names, located)
    loose = len(groups) - 1 if located else len(groups)
    return loose, between(groups) if len(groups) > 1 else set()


def matched_with(database: Path, names: list[str], these: list[str]) -> list[str]:
    """``these`` and the photos of ``names`` that the matches tie to them."""
    some, wanted = set(these), set(these)
    for a, b in tied_pairs(database):
        if a in some or b in some:
            wanted |= {a, b}
    return [n for n in names if n in wanted]


class TopPartners:
    """Each photo's k best partners by (score descending, partner ascending), kept while unordered
    (i, j, score) edges arrive: a bounded heap per photo. The order is total, so the k kept are those
    a full sort would put first."""

    def __init__(self, n: int, k: int, min_score: int) -> None:
        self.k, self.min_score, self.heaps = k, min_score, [[] for _ in range(n)]

    def add(self, i: int, j: int, score: int) -> None:
        if score < self.min_score or self.k == 0:
            return
        for a, b in ((i, j), (j, i)):
            entry = (score, -b)  # heapq keeps the worst at [0]
            heap = self.heaps[a]
            if len(heap) < self.k:
                heapq.heappush(heap, entry)
            elif entry > heap[0]:
                heapq.heapreplace(heap, entry)

    def add_all(self, pairs: np.ndarray, scores: np.ndarray) -> None:
        for (i, j), score in zip(np.asarray(pairs).tolist(), np.asarray(scores).tolist()):
            self.add(i, j, score)

    def pairs(self) -> list[tuple[int, int]]:
        return sorted({(min(i, -b), max(i, -b)) for i, h in enumerate(self.heaps) for _, b in h})


def top_pairs(n: int, pairs: np.ndarray, scores: np.ndarray, k: int, min_score: int) -> np.ndarray:
    """The pairs (i < j) that are among the ``k`` best of i or of j, by score descending and partner
    ascending, scores below ``min_score`` never: :class:`TopPartners` at once, in NumPy."""
    pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
    scores = np.asarray(scores, np.int64)
    ok = scores >= min_score
    pairs, scores = pairs[ok], scores[ok]
    if not len(pairs) or k <= 0:
        return np.zeros((0, 2), np.int64)
    own = np.concatenate([pairs[:, 0], pairs[:, 1]])
    other = np.concatenate([pairs[:, 1], pairs[:, 0]])
    both = np.concatenate([scores, scores])
    order = np.lexsort((other, -both, own))
    own, other = own[order], other[order]
    first = np.searchsorted(own, own, side="left")
    keep = np.arange(len(own)) - first < k
    kept = np.stack([np.minimum(own, other), np.maximum(own, other)], 1)[keep]
    return np.unique(kept, axis=0)


@dataclass
class ContentChoice:
    """Pairs chosen by content: (i, j) indices of ``names``, and the score of every pair scored."""
    names: list[str]
    pairs: list[tuple[int, int]]
    scores: dict[tuple[int, int], int] = field(default_factory=dict)
    candidates: int = 0
    seconds: float = 0.0

    def named(self) -> set[tuple[str, str]]:
        return {tuple(sorted((self.names[i], self.names[j]))) for i, j in self.pairs}

    def describe(self, k: int) -> str:
        n = len(self.names)
        return (f"{len(self.pairs):,} of {n * (n - 1) // 2:,} pairs chosen by content "
                f"(k {k}, {self.candidates:,} scored, {self.seconds:.1f} s)")


def all_pairs(n: int) -> np.ndarray:
    i, j = np.triu_indices(n, 1)
    return np.stack([i, j], 1)


def by_content(found, names: list[str], k: int = PARTNERS, min_score: int = MIN_SCORE,
               shortlist_from: int = SHORTLIST_FROM, coarse: int = SHORTLIST) -> ContentChoice:
    """Each photo with its ``k`` partners whose largest-scale features match most of theirs (#79):
    from ``shortlist_from`` photos up every pair first on 256 against 256 descriptors, one way,
    keeping each photo's ``coarse`` best; then the shortlist (every pair below) on 512 against all
    of the other's, both ways, the larger counting. ``found``: a Correspondences."""
    started = time.perf_counter()
    n = len(names)
    if n < 2:
        return ContentChoice(names, [])
    if n >= shortlist_from:
        # Each photo's best partners kept block by block: the pairs of all at once grow as n².
        rows = max(1, SHORTLIST_PAIRS // n)
        kept_pairs, kept_scores = np.zeros((0, 2), np.int64), np.zeros(0, np.int64)
        for a in range(0, n - 1, rows):
            i = np.concatenate([np.full(n - 1 - r, r) for r in range(a, min(a + rows, n - 1))])
            j = np.concatenate([np.arange(r + 1, n) for r in range(a, min(a + rows, n - 1))])
            block = np.stack([i, j], 1)
            pairs = np.concatenate([kept_pairs, block])
            scores = np.concatenate([kept_scores, found.shortlist(names, block)])
            kept_pairs = top_pairs(n, pairs, scores, coarse, 1)  # No min_score: not yet a reliable score.
            key = pairs[:, 0] * n + pairs[:, 1]
            order = np.argsort(key)
            kept_scores = scores[order[np.searchsorted(key[order], kept_pairs[:, 0] * n + kept_pairs[:, 1])]]
        candidates = kept_pairs
    else:
        candidates = all_pairs(n)
    both = found.score(names, np.concatenate([candidates, candidates[:, ::-1]]))
    score = np.maximum(both[:len(candidates)], both[len(candidates):])
    chosen = [tuple(p) for p in top_pairs(n, candidates, score, k, min_score).tolist()]
    return ContentChoice(names, chosen, {(int(i), int(j)): int(c) for (i, j), c in zip(candidates, score)},
                         len(candidates), time.perf_counter() - started)


def outside_partners(found, choice: ContentChoice, groups: list[list[str]], k: int = OUTSIDE,
                     min_score: int = MIN_SCORE) -> set[tuple[str, str]]:
    """The safety net when the matches leave groups: each photo of every group but the largest with
    its ``k`` best-scoring partners outside its group, never every pair. Pairs not scored yet are
    scored for those photos only."""
    if len(groups) < 2:
        return set()
    at = {n: i for i, n in enumerate(choice.names)}
    group_of = {at[n]: g for g, members in enumerate(groups) for n in members if n in at}
    loose = [at[n] for members in groups[1:] for n in members if n in at]
    todo = np.array([(min(p, q), max(p, q)) for p in loose for q in range(len(choice.names))
                     if group_of.get(q, -1) != group_of[p] and (min(p, q), max(p, q)) not in choice.scores],
                    np.int64).reshape(-1, 2)
    todo = np.unique(todo, axis=0)
    if len(todo):
        both = found.score(choice.names, np.concatenate([todo, todo[:, ::-1]]))
        for (i, j), c in zip(todo.tolist(), np.maximum(both[:len(todo)], both[len(todo):]).tolist()):
            choice.scores[(i, j)] = c
    wanted = set(loose)
    scored: dict[int, list[tuple[int, int]]] = {p: [] for p in loose}
    for (i, j), c in choice.scores.items():
        if c >= min_score and group_of.get(i, -1) != group_of.get(j, -2):
            if i in wanted:
                scored[i].append((c, -j))
            if j in wanted:
                scored[j].append((c, -i))
    return {tuple(sorted((choice.names[p], choice.names[-q]))) for p in loose
            for _, q in heapq.nlargest(k, scored[p])}
