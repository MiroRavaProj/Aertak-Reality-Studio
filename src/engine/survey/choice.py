"""Which of a video's candidates become photos, decided while they are still coming.

A candidate is the sharpest frame of one short stretch of the video. Following the camera (``auto``), the walk keeps
one and then, of those still within ``shift`` and ``1 / rate`` seconds of it, the sharpest of the later half; or the
next one when none is. It looks no further ahead than that window, so a worker that reads a part of the video can
decide as it reads, and write only the photos that stay: only the window's frames are held. At a fixed rate, every
candidate is a photo.

Two rules may leave photos out, both off unless asked for:

- **Blur** (:class:`engine.survey.blur.BlurRule`): a photo blurred by more than so many pixels is left out, and in its
  place the sharp one nearest to it in the window is kept, if there is one. When a whole window is blurred, the
  first sharp one after it is kept, not the sharpest of the next window, so the gap is no wider than the blur. Never
  more than ``blur.RUN`` in a row are left out, so each one left out keeps a neighbour the alignment can reach.
- **Repeats** (:func:`frame_hash`): standing still, the time rule would add a copy of the same view every ``1 / rate``
  seconds. A candidate that differs from the last photo kept by fewer than ``repeat`` of its 64 bits, and whose
  picture moved less than ``STILL`` of a step from it, does not count as time going on; the movement rule is
  untouched. A plain wall changes few bits as the camera pans along it: the movement tells the two apart. A repeat
  does not count as blurred for the run.

:class:`Walk` is the rule, fed one candidate at a time; :func:`engine.survey.video.choose` is it over a whole list."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterator

import cv2
import numpy as np

from engine.survey.blur import RUN, BlurRule

STEP = 1.0 + 1e-6  # A part of the window above this is outside it.
STILL = 0.1  # A repeat moved less than this part of a step from the last photo: 1% of a flat picture.


def frame_hash(small: np.ndarray) -> int:
    """64 bits of a small grey picture: whether each of 8 × 8 cells is brighter than the one to its right (a
    difference hash, Krawetz 2013). The same view differs by a few bits; noise and light change few, a new view about
    half."""
    cells = cv2.resize(small, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (cells[:, :-1] > cells[:, 1:]).ravel()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def differ(a: int, b: int) -> int:
    return (a ^ b).bit_count()


@dataclass
class Candidate:
    """The sharpest frame of one stretch: its time, sharpness, edge width (NaN: not measured) and hash. ``frame``: the
    frame itself, while it may still be written."""

    stretch: int
    time: float
    score: float
    width: float = math.nan
    hash: int = 0
    frame: object = field(default=None, repr=False)
    blurred: bool = False


class Walk:
    """The photos kept from candidates fed in order; :meth:`feed` and :meth:`finish` yield each when it is decided,
    with whether it is a photo (False: it is left out for blur, and the walk goes on from the last photo kept).

    ``far(a, b)``: how far the picture moved from the a-th candidate fed to the b-th, in ``shift``'s unit; asked only
    from the walk's last candidate to later ones."""

    def __init__(self, auto: bool = True, far: Callable[[int, int], float] | None = None, shift: float = 1.0,
                 rate: float = 1.0, blur: BlurRule | None = None, repeat: int = 0) -> None:
        self.auto, self.far, self.shift, self.rate = auto, far, shift, rate
        self.blur, self.repeat = blur or BlurRule(), repeat
        self.all: list[Candidate] = []
        self.here: int | None = None  # The last kept, or left out for blur in its place.
        self.seen: int | None = None  # The last photo kept, which repeats are measured from.
        self.run = 0  # Left out for blur in a row.
        self.waiting: list[int] = []  # Those after ``here``: its window, and the one that closes it.
        self.parts: list[tuple[float, float]] = []  # How far each waiting one is (moved, time), as parts of a window.
        self.left_blurred = 0  # Photos left out for blur.
        self.left_repeated = 0  # At a fixed rate: photos left out as repeats.
        self.still = 0.0  # Following the camera: seconds the time rule waited for the picture to change, in all,
        self.stillest = 0.0  # and the longest wait.

    def is_repeat(self, k: int) -> bool:
        return (self.repeat > 0 and self.seen is not None
                and differ(self.all[k].hash, self.all[self.seen].hash) < self.repeat and self._moved(k) < STILL)

    def _moved(self, k: int) -> float:
        """How far the picture moved from the last photo to the k-th candidate, in steps; 0 when not measured."""
        if self.here == self.seen and k in self.waiting:
            return self.parts[self.waiting.index(k)][0]  # Measured already.
        return self.far(self.seen, k) / self.shift if self.far and self.seen < k else 0.0

    def feed(self, c: Candidate) -> Iterator[tuple[Candidate, bool]]:
        c.blurred = self.blur.blurred(c.width)
        self.all.append(c)
        k = len(self.all) - 1
        if not self.auto:
            yield from self._one(k)
        elif self.here is None:
            yield from self._decide([], k, True)
        else:
            self.waiting.append(k)
            self.parts.append(self._part(k))
            if self._closes(len(self.waiting) - 1):  # Only the newest can: the others did not.
                yield from self._close()

    def finish(self) -> Iterator[tuple[Candidate, bool]]:
        """The end of the video closes the last windows."""
        while self.auto and self.waiting:
            before = self.here
            yield from self._decide(self.waiting, None, False)
            if self.here == before:
                break  # Only repeats are left.
            yield from self._close()

    def _one(self, k: int) -> Iterator[tuple[Candidate, bool]]:
        c = self.all[k]
        if self.is_repeat(k):
            self.left_repeated += 1
            return
        photo = not (c.blurred and self.run < RUN)
        self.run = 0 if photo else self.run + 1
        self.left_blurred += not photo
        if photo:
            self.seen = k
        yield c, photo

    def _part(self, k: int) -> tuple[float, float]:
        moved = self.far(self.here, k) / self.shift if self.far else 0.0
        return moved, (self.all[k].time - self.all[self.here].time) * self.rate

    def _closes(self, n: int) -> bool:
        moved, time = self.parts[n]
        return moved > STEP or (time > STEP and not self.is_repeat(self.waiting[n]))

    def _close(self) -> Iterator[tuple[Candidate, bool]]:
        """Decide every window that is closed."""
        while True:
            n = next((n for n in range(len(self.waiting)) if self._closes(n)), None)
            if n is None:
                return
            yield from self._decide(self.waiting[:n], self.waiting[n], self.parts[n][0] > STEP)

    def _decide(self, window: list[int], closer: int | None, by_move: bool) -> Iterator[tuple[Candidate, bool]]:
        """Keep the sharpest of the later half of the window, else the one that closed it; or leave it out for
        blur."""
        part = {k: max(p) for k, p in zip(self.waiting, self.parts)}
        pool = window or ([closer] if closer is not None else [])
        later = [k for k in pool if part.get(k, 0.0) >= 0.5 * part.get(pool[-1], 0.0)]
        new = {k for k in pool if by_move or not self.is_repeat(k)}
        then = [closer] if window and closer is not None and (by_move or not self.is_repeat(closer)) else []
        if closer is not None and not by_move and pool and self.here is not None:
            waited = self.all[closer].time - self.all[self.here].time - 1.0 / self.rate
            if waited > 0 and not new:
                self.still += waited
                self.stillest = max(self.stillest, waited)
        sharp = [k for k in pool if k in new and not self.all[k].blurred]
        if self.run:  # The last was left out for blur: the nearest sharp one.
            pick = _first(next(iter(sharp), None), next((k for k in then if not self.all[k].blurred), None))
        else:
            pick = _first(_best(self.all, [k for k in later if k in sharp]), _best(self.all, sharp),
                          next((k for k in then if not self.all[k].blurred), None))
        photo = pick is not None
        if pick is None:
            pick = _first(_best(self.all, [k for k in later if k in new]),
                          _best(self.all, [k for k in pool if k in new]), next(iter(then), None))
            if pick is None:  # Only repeats, at the end of the video.
                self.waiting, self.parts = [], []
                return
            photo = self.run >= RUN
        self.run = 0 if photo else self.run + 1
        self.left_blurred += not photo
        if photo:
            self.seen = pick
        self.here = pick
        self.waiting = [k for k in self.waiting if k > pick]
        self.parts = [self._part(k) for k in self.waiting]
        yield self.all[pick], photo


def _best(candidates: list[Candidate], ks: list[int]) -> int | None:
    """The sharpest; of equals, the first."""
    best = None
    for k in ks:
        if best is None or candidates[k].score > candidates[best].score:
            best = k
    return best


def _first(*ks: int | None) -> int | None:
    return next((k for k in ks if k is not None), None)


class Flat:
    """How far a flat picture moved from one candidate to a later one: the movements from each to the next, added in
    order (``moves[k]``: into the k-th from the one before)."""

    def __init__(self, moves: list[float] | None = None) -> None:
        self.moves = list(moves or [])
        self._from, self._to, self._sum = -1, -1, 0.0

    def add(self, move: float) -> None:
        self.moves.append(move)

    def far(self, a: int, b: int) -> float:
        if self._from != a or self._to > b:
            self._from, self._to, self._sum = a, a, 0.0
        while self._to < b:
            self._to += 1
            self._sum += self.moves[self._to]
        return self._sum
