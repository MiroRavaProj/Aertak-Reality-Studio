"""Photos the start leaves out, placed against the adjusted model (#85).

A photo whose pairs all failed the rotation gate, or that lies outside the largest group those pairs
join, gets no pose from the start. Once the others are adjusted, the points its keypoints see are
known: PnP finds its pose from them. A pose is kept when at least MIN_INLIERS points agree and at least
MIN_RATIO of the points it could see do; the points behind the camera or outside the frame are not
counted, as a view of one wall matches views looking back at it. A wrong pose in a look-alike place
still sees its rival's points in front of it, so they stay in the count and the gate refuses it."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from engine.sfm.survey import is_fisheye

MIN_INLIERS = 15
MIN_RATIO = 0.25
MARGIN = 0.05  # of the frame: a point just outside it would be seen by a pose a pixel away
PNP_PX = 4.0
TRIALS = 3000
TRIES = 3  # rounds a photo is tried in
GRID = 8  # cells across and down the frame, for the spread of a photo's points
FISHEYE_PNP = np.radians(70.0)  # A fisheye's keypoints within so many degrees of its axis are placed by.


@dataclass
class Pose:
    rotation: np.ndarray  # world to camera
    centre: np.ndarray
    inliers: int
    pool: int

    @property
    def ratio(self) -> float:
        return self.inliers / max(self.pool, 1)


def matrix(params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(K, distortion) of OPENCV or FULL_OPENCV parameters, in OpenCV's order."""
    p = np.asarray(params, float)
    K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]])
    return K, p[4:12] if len(p) > 4 else np.zeros(4)


def visible(X: np.ndarray, R: np.ndarray, t: np.ndarray, params: np.ndarray, size: tuple[int, int],
            margin: float = MARGIN) -> np.ndarray:
    """Which of the points ``X`` this pose could see at all: in front of the camera and projecting
    inside the frame (``size``: height, width) with a ``margin``."""
    pc = X @ R.T + t
    front = pc[:, 2] > 1e-8
    out = np.zeros(len(X), bool)
    if not front.any():
        return out
    K, dist = matrix(params)
    px = cv2.projectPoints(pc[front], np.zeros(3), np.zeros(3), K, dist)[0].reshape(-1, 2)
    h, w = size
    inside = (np.isfinite(px).all(1) & (px[:, 0] >= -margin * w) & (px[:, 1] >= -margin * h)
              & (px[:, 0] <= w * (1 + margin)) & (px[:, 1] <= h * (1 + margin)))
    out[np.flatnonzero(front)[inside]] = True
    return out


def gated(inliers: int, pool: int, min_inliers: int = MIN_INLIERS, min_ratio: float = MIN_RATIO) -> bool:
    return inliers >= min_inliers and inliers >= min_ratio * pool


def _consensus(X, x, rvec, tvec, K, dist, px: float) -> np.ndarray:
    proj = cv2.projectPoints(X, rvec, tvec, K, dist)[0].reshape(-1, 2)
    R = cv2.Rodrigues(rvec)[0]
    front = (X @ R.T + tvec.reshape(3))[:, 2] > 0
    return front & (np.linalg.norm(proj - x, axis=1) <= px)


def find_pose(X: np.ndarray, x: np.ndarray, params: np.ndarray, size: tuple[int, int],
              min_inliers: int = MIN_INLIERS, min_ratio: float = MIN_RATIO,
              px: float = PNP_PX) -> tuple[Pose | None, str]:
    """(pose, "") of a photo whose keypoints ``x`` see the points ``X``, or (None, why not): RANSAC
    on AP3P, then a pose-only refinement on the consensus, gated before and after it."""
    if len(X) < max(min_inliers, 4):
        return None, "too few points"
    K, dist = matrix(params)
    X = np.ascontiguousarray(X, np.float64)
    x = np.ascontiguousarray(x, np.float64)
    try:
        ok, rvec, tvec, found = cv2.solvePnPRansac(X, x, K, dist, iterationsCount=TRIALS, reprojectionError=px,
                                                   confidence=0.9999, flags=cv2.SOLVEPNP_AP3P)
    except cv2.error:
        ok = False
    if not ok or found is None:
        return None, "too few points"
    pose = None
    for refine in (False, True):
        if refine:
            keep = _consensus(X, x, rvec, tvec, K, dist, px)
            rvec, tvec = cv2.solvePnPRefineLM(X[keep], x[keep], K, dist, rvec, tvec)
        keep = _consensus(X, x, rvec, tvec, K, dist, px)
        R = cv2.Rodrigues(rvec)[0]
        t = tvec.reshape(3)
        pool = int(visible(X, R, t, params, size).sum())
        pose = Pose(R, -R.T @ t, int(keep.sum()), pool)
        if pose.inliers < min_inliers:
            return None, "too few points"
        if not gated(pose.inliers, pose.pool, min_inliers, min_ratio):
            return None, f"ratio {pose.ratio:.2f}"
    return pose, ""


def spread(x: np.ndarray, size: tuple[int, int], grid: int = GRID) -> float:
    """How much of the frame the keypoints ``x`` cover: the share of a ``grid`` x ``grid`` of cells
    they fall in, times their number; photos well covered are placed first."""
    if not len(x):
        return 0.0
    h, w = size
    cells = (np.clip((x[:, 0] / w * grid).astype(int), 0, grid - 1) * grid
             + np.clip((x[:, 1] / h * grid).astype(int), 0, grid - 1))
    return len(np.unique(cells)) / grid ** 2 * len(x)


def points_of_tracks(n_tracks: int, track: np.ndarray, xyz: np.ndarray, at: np.ndarray) -> np.ndarray:
    """(n_tracks, 3) the adjusted point of each track (NaN for none): ``at`` one keypoint of each point."""
    out = np.full((n_tracks, 3), np.nan)
    out[track[at]] = xyz
    return out


def correspondences(sv, photo: int, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(points, keypoints) of the adjusted points a photo's keypoints see."""
    X = points[sv.tracks_of(photo)]
    ok = np.isfinite(X).all(1)
    return X[ok], sv.kp[photo][ok]


def as_pinhole(x: np.ndarray, params: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    """A fisheye's keypoints ``x`` as a pinhole of its focal length would see them, within FISHEYE_PNP of
    its axis: (which, their pixels, the pinhole's OPENCV parameters, its size)."""
    from engine.sfm.reference import fisheye_rays
    p = np.asarray(params, np.float64)
    rays, ok = fisheye_rays(np.repeat(p[None, :8], len(x), 0), np.asarray(x, np.float64))
    keep = ok & (rays[:, 2] > np.cos(FISHEYE_PNP))
    f = float(np.sqrt(p[0] * p[1]))
    half = f * np.tan(FISHEYE_PNP)
    pixels = f * rays[keep, :2] / rays[keep, 2:3] + half
    side = int(np.ceil(2 * half))
    return keep, pixels, np.array([f, f, half, half, 0, 0, 0, 0]), (side, side)


def place(sv, todo: list[int], points: np.ndarray, params_of, min_inliers: int = MIN_INLIERS,
          min_ratio: float = MIN_RATIO) -> tuple[dict[int, Pose], dict[int, str]]:
    """({photo: pose}, {photo: why not}) of the ``todo`` photos, best spread first.
    ``params_of(photo)``: its camera's adjusted parameters."""
    found, why = {}, {}
    data = {p: correspondences(sv, p, points) for p in todo}
    for p in sorted(todo, key=lambda p: (-spread(data[p][1], tuple(sv.sizes[p])), p)):
        fisheye = is_fisheye(sv, p)
        if sv.faces[p] is not None and not fisheye:
            why[p] = "a panorama"
            continue
        if fisheye:  # Through a pinhole of its focal length, near its axis.
            X, x = data[p]
            keep, x, params, size = as_pinhole(x, params_of(p))
            pose, reason = find_pose(X[keep], x, params, size, min_inliers, min_ratio)
        else:
            pose, reason = find_pose(*data[p], params_of(p), tuple(sv.sizes[p]), min_inliers, min_ratio)
        if pose is None:
            why[p] = reason
        else:
            found[p] = pose
    return found, why


def summary(placed: int, left: int, why: dict[int, str]) -> str:
    """The log line: how many were placed and why the others were not."""
    reasons: dict[str, int] = {}
    for r in why.values():
        key = "ratio below 0.25" if r.startswith("ratio") else r
        reasons[key] = reasons.get(key, 0) + 1
    rest = left - placed
    tail = "" if not rest else f"; {rest:,} not (" + ", ".join(f"{k}: {v}" for k, v in sorted(reasons.items())) + ")"
    return f"{placed:,} of {left:,} photos left out by the start placed from the points they see{tail}"
