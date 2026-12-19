"""How blurred a frame is, in pixels: how wide its strongest edges are.

Sharpness (the variance of the Laplacian, :func:`engine.survey.video.sharpness`) ranks the frames of one stretch, but
its value depends on the scene, so it cannot say whether a frame is sharp enough. Blur spreads every edge over more
pixels, motion blur along the motion and defocus in every direction, so the width of the edges is a number in pixels
that means the same in every scene (Marziliano, Dufaux, Winkler and Ebrahimi, "A no-reference perceptual blur metric",
ICIP 2002):

1. The grey picture at half size, smoothed a little so that noise does not stop the walk below.
2. A pixel is an edge across x when its x gradient is among the strongest hundredth of all and more than twice its y
   gradient; the same for y.
3. From each edge, the walk goes both ways while the brightness keeps rising (or falling), at most ``REACH`` pixels:
   the steps are its width. A rise of less than ``RISE`` levels is a ripple, not an edge.
4. Of the widths along one axis the mean of the sharpest fifth, less the narrowest twentieth: blur widens every edge,
   while a sharp picture of softly shaded things still has narrow edges among wide ones.
5. Twice (back to full size) the wider of the two axes: motion blur shows in one direction only.

Every lens and sensor leaves edges a few pixels wide even when nothing moves, so a frame is judged by what is left
once the capture's own width (:func:`lens_width`, from frames of the whole video) is taken off in quadrature
(:class:`BlurRule`). Both reductions are histograms, as a compute shader would build them."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

REACH, RISE = 60, 12.0  # Half-size pixels walked each way; levels an edge must climb.
MAG_BINS, MAG_PER_LEVEL = 4096, 4.0  # |Sobel| of 8-bit grey stays under 1024 levels; a bin is a quarter level.
WIDTH_BINS = 2 * REACH + 1
LEAST_EDGES = 30  # Fewer on an axis: no answer.
LENS_MARGIN = 1.08  # Above the 10th percentile of a video's widths, what its lens alone leaves.
RUN = 2  # Never more photos in a row are left out for blur.


def strong_from_hist(hist: np.ndarray) -> float:
    """The lower edge of the bin that holds the 99th percentile: an edge is a gradient above it. The lower edge, not
    the upper: a picture of one ramp puts all its edges in one bin, and the upper edge would leave none."""
    at = int(hist.sum()) * 99 // 100
    return float(np.searchsorted(np.cumsum(hist), at, side="right")) / MAG_PER_LEVEL


def width_from_hist(hist: np.ndarray) -> float:
    """The mean of the sharpest fifth of the widths, less the narrowest twentieth; NaN under ``LEAST_EDGES``."""
    n = int(hist.sum())
    if n < LEAST_EDGES:
        return math.nan
    lo, hi = n // 20, n // 4
    below = np.concatenate([[0], np.cumsum(hist)[:-1]])  # Edges narrower than each width.
    take = np.clip(np.minimum(below + hist, hi) - np.maximum(below, lo), 0, None)
    return float((np.arange(len(hist)) * take).sum()) / (hi - lo)


def _widths(g: np.ndarray, across: np.ndarray, other: np.ndarray) -> np.ndarray:
    """A histogram of the widths of the strong edges that the rows of ``g`` cross, in half-size pixels."""
    sampled = np.abs(across[1:-1:4, 1:-1:4]).ravel()
    hist = np.bincount(np.minimum((sampled * MAG_PER_LEVEL).astype(np.int64), MAG_BINS - 1), minlength=MAG_BINS)
    strong = strong_from_hist(hist)
    a, o = np.abs(across[::2, ::2]), np.abs(other[::2, ::2])
    edge = (a > strong) & (a > 2 * o)
    edge[:2] = edge[-2:] = False  # Three pixels of the full grid.
    edge[:, :2] = edge[:, -2:] = False
    y, x = np.nonzero(edge)
    y, x = 2 * y, 2 * x
    way = np.sign(across[y, x])
    lo, hi = np.zeros_like(x), np.zeros_like(x)
    left, right = np.ones(len(x), bool), np.ones(len(x), bool)
    last = g.shape[1] - 1
    for _ in range(REACH):
        if not (left.any() or right.any()):
            break
        a, b = x - lo, x + hi
        left &= (a > 0) & (way * (g[y, a] - g[y, np.maximum(a - 1, 0)]) > 0)
        right &= (b < last) & (way * (g[y, np.minimum(b + 1, last)] - g[y, b]) > 0)
        lo, hi = lo + left, hi + right
    real = np.abs(g[y, x + hi] - g[y, x - lo]) > RISE
    return np.bincount(np.minimum(lo + hi, WIDTH_BINS - 1)[real], minlength=WIDTH_BINS)


def edge_width(grey: np.ndarray) -> float:
    """How wide the strongest edges of a grey picture are, in its own pixels; NaN when it shows too few to tell (fog,
    a clear sky, a white wall)."""
    half = cv2.resize(grey, (max(1, grey.shape[1] // 2), max(1, grey.shape[0] // 2)), interpolation=cv2.INTER_AREA)
    if min(half.shape) < 16:
        return math.nan
    g = cv2.GaussianBlur(half.astype(np.float32), (5, 5), 0.8)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    sides = [width_from_hist(_widths(g, gx, gy)), width_from_hist(_widths(g.T.copy(), gy.T.copy(), gx.T.copy()))]
    if not all(math.isfinite(w) for w in sides):
        return math.nan
    return 2.0 * max(sides)


def lens_width(widths) -> float:
    """What the lens alone leaves on an edge: the 10th percentile of the measured widths, plus 8 %; NaN without any."""
    known = np.sort([w for w in widths if math.isfinite(w)])
    return LENS_MARGIN * float(known[len(known) // 10]) if len(known) else math.nan


@dataclass
class BlurRule:
    """Which photos are left out for blur. ``most``: pixels of blur a photo may have, 0 for no limit; ``lens``: from
    :func:`lens_width`."""

    most: float = 0.0
    lens: float = math.nan

    def blur(self, width: float) -> float:
        if not math.isfinite(width):
            return math.nan
        base = self.lens if math.isfinite(self.lens) else 0.0
        return math.sqrt(max(width * width - base * base, 0.0))

    def blurred(self, width: float) -> bool:
        """Whether a frame of this edge width is more blurred than allowed; a frame that cannot be judged is not."""
        return self.most > 0 and self.blur(width) > self.most


def blurred(widths: list[float], most: float, lens: float | None = None) -> list[bool]:
    """Which of these photos, in order, are left out: those blurred by more than ``most`` pixels, never more than
    ``RUN`` in a row, so that each one left out keeps a neighbour. ``lens``: else from these widths."""
    rule = BlurRule(most, lens_width(widths) if lens is None else lens)
    out, run = [], 0
    for width in widths:
        left = rule.blurred(width) and run < RUN
        run = run + 1 if left else 0
        out.append(left)
    return out
