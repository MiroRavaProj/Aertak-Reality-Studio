# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The lens of a training camera, kept instead of removed (#54).

The camera keeps the distortion the alignment measured, in COLMAP's OpenCV form on normalised
coordinates: ``d(x) = x (1 + k1 r² + k2 r⁴ + k3 r⁶) / (1 + k4 r² + k5 r⁴ + k6 r⁶)`` plus the
tangential terms of p1 and p2. The rasterizer projects every splat through it
(``shaders/primitives/gaussian/lens.slang``), so the training picture is the photo itself, only
reduced. Normalised coordinates do not depend on the picture's size: a lens holds for every
size its camera is trained at.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np

from engine.sfm import reference as ref

# COLMAP models whose distortion the rasterizer draws: radial ones are zero-extended into OpenCV.
LENS_MODELS = ("SIMPLE_RADIAL", "RADIAL", "OPENCV", "FULL_OPENCV")
# Past this normalised radius (about 76° from the axis) a perspective lens is not trusted at all.
LARGEST_RADIUS = 4.0
# Points sampled around the picture's border for its undistorted field.
BORDER_POINTS = 32


@dataclass(frozen=True)
class Lens:
    """OpenCV distortion of a camera: ``k`` = k1..k6 (k1 k2 k3 over k4 k5 k6), ``p`` = p1 p2.

    ``r2_max``: the squared normalised radius up to which the polynomial is a lens (past it, it
    folds points back into the picture), and ``half_extent``: the undistorted half width and
    height of the picture in normalised coordinates, about the optical axis, which the
    cluster cull and the Jacobian clamp use instead of the pinhole field.
    """
    k: tuple[float, float, float, float, float, float]
    p: tuple[float, float]
    r2_max: float
    half_extent: tuple[float, float]
    model: str = "opencv"      # "fisheye": Kannala-Brandt, k1..k4 in ``k``, trusted up to ``theta_max`` (#55)
    theta_max: float = 0.0     # "mei": the unified model of a two-lens 360 camera, k1..k5 in ``k`` (#56)
    xi: float = 0.0

    def distort(self, xy: np.ndarray) -> np.ndarray:
        """Distorted normalised coordinates of undistorted ``xy`` (n, 2)."""
        return ref.distort(np.repeat(np.asarray([self.opencv8()]), len(xy), 0), np.asarray(xy, np.float64))[0]

    def opencv8(self) -> list[float]:
        """The coefficients in COLMAP's FULL_OPENCV order: k1 k2 p1 p2 k3 k4 k5 k6."""
        k1, k2, k3, k4, k5, k6 = self.k
        return [k1, k2, self.p[0], self.p[1], k3, k4, k5, k6]


def coefficients(model: str, params) -> list[float] | None:
    """FULL_OPENCV coefficients (k1 k2 p1 p2 k3 k4 k5 k6) of a COLMAP camera, None for a pinhole."""
    if model in ("SIMPLE_PINHOLE", "PINHOLE"):
        return None
    if model not in LENS_MODELS:
        raise ValueError(f"unsupported COLMAP camera model {model}")
    _f, _c, k = ref.full_params(model, np.asarray(params, np.float64)[None])
    return [float(v) for v in k[0]]


def trust_radius2(k8) -> float:
    """The squared radius where ``r · radial(r)`` stops growing (the first fold), at most
    :data:`LARGEST_RADIUS`: sampled finely, then bisected."""
    k1, k2, _p1, _p2, k3, k4, k5, k6 = (float(v) for v in k8)

    def growth(r):
        r2 = r * r
        num = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        den = 1 + r2 * (k4 + r2 * (k5 + r2 * k6))
        dnum = r2 * (2 * k1 + r2 * (4 * k2 + r2 * 6 * k3))      # r · d(num)/dr
        dden = r2 * (2 * k4 + r2 * (4 * k5 + r2 * 6 * k6))
        # d(r num / den)/dr = (num + r num' - r num den'/den) / den; a pole of den is a fold too.
        return np.where(den > 0, (num + dnum - num * dden / np.where(den > 0, den, 1)) / np.where(den > 0, den, 1),
                        -1.0)

    radii = np.linspace(0.0, LARGEST_RADIUS, 8193)[1:]
    bad = np.flatnonzero(growth(radii) <= 0)
    if not len(bad):
        return LARGEST_RADIUS ** 2
    hi = float(radii[bad[0]])
    lo = float(radii[bad[0] - 1]) if bad[0] > 0 else 0.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if growth(np.array(mid)) > 0 else (lo, mid)
    return lo * lo


def lens_of(model: str, params, width: int, height: int, theta_max: float | None = None) -> Lens | None:
    """The lens of a COLMAP camera with ``params`` at ``width`` x ``height``; None for a pinhole or a
    lens with every coefficient zero (it is a pinhole). A fisheye always has one; ``theta_max``, the widest
    angle its photos show (the aligner's fisheye.json), else that of the picture's furthest corner."""
    if model in FISHEYE_MODELS:
        return fisheye_lens(params, width, height, theta_max)
    if model in MEI_MODELS:
        return mei_lens(params, width, height, theta_max)
    k8 = coefficients(model, params)
    if k8 is None or not any(k8):
        return None
    r2_max = trust_radius2(k8)
    # The picture's border, undistorted: the field the photo covers.
    t = (np.arange(BORDER_POINTS) + 0.5) / BORDER_POINTS
    border = np.concatenate([
        np.column_stack([t * width, np.zeros_like(t)]), np.column_stack([t * width, np.full_like(t, height)]),
        np.column_stack([np.zeros_like(t), t * height]), np.column_stack([np.full_like(t, width), t * height]),
        [[0, 0], [width, 0], [0, height], [width, height]]])
    rows = np.repeat(np.asarray(params, np.float64)[None], len(border), 0)
    normalised, converged = ref.undistort(model, rows, border)
    normalised = normalised[converged & np.isfinite(normalised).all(1)]
    limit = np.sqrt(r2_max)
    if len(normalised):
        radius = np.linalg.norm(normalised, axis=1, keepdims=True)
        normalised = normalised * np.minimum(1.0, limit / np.maximum(radius, 1e-30))
        half = np.abs(normalised).max(0)
    else:
        half = np.array([limit, limit])
    k1, k2, p1, p2, k3, k4, k5, k6 = k8
    return Lens(k=(k1, k2, k3, k4, k5, k6), p=(p1, p2), r2_max=float(r2_max),
                half_extent=(float(half[0]), float(half[1])))


# Kannala-Brandt fisheye (COLMAP OPENCV_FISHEYE, OpenCV's cv2.fisheye): theta_d = theta (1 + k1 theta^2 + ...
# + k4 theta^8), with theta the angle from the axis, so that points beside and behind the lens project (#55).
FISHEYE_MODELS = ("OPENCV_FISHEYE",)
# A fisheye is never trusted past this angle from its axis (just short of straight behind).
LARGEST_ANGLE = np.pi - 1e-3


def fisheye_theta_d(theta, k4) -> np.ndarray:
    """The distorted angle of ``theta`` (radians) for coefficients k1..k4."""
    k1, k2, k3, k4_ = (float(v) for v in k4)
    t2 = np.asarray(theta, np.float64) ** 2
    return np.asarray(theta, np.float64) * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4_))))


def fisheye_fold(k4) -> float:
    """The angle where theta_d stops growing (the lens folds), at most :data:`LARGEST_ANGLE`."""
    k1, k2, k3, k4_ = (float(v) for v in k4)

    def growth(t):
        t2 = t * t
        return 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4_)))

    angles = np.linspace(0.0, LARGEST_ANGLE, 8193)[1:]
    bad = np.flatnonzero(growth(angles) <= 0)
    if not len(bad):
        return float(LARGEST_ANGLE)
    lo, hi = (float(angles[bad[0] - 1]) if bad[0] else 0.0), float(angles[bad[0]])
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if growth(mid) > 0 else (lo, mid)
    return lo


def fisheye_theta(theta_d, k4, limit: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The angle whose distorted angle is ``theta_d`` (Newton from theta_d), and whether it is one below
    ``limit`` (the fold by default)."""
    limit = fisheye_fold(k4) if limit is None else limit
    target = np.asarray(theta_d, np.float64)
    theta = np.clip(target, 0.0, limit)
    k1, k2, k3, k4_ = (float(v) for v in k4)
    for _ in range(50):
        t2 = theta * theta
        slope = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4_)))
        theta = np.clip(theta - (fisheye_theta_d(theta, k4) - target) / np.where(slope > 1e-12, slope, 1e-12),
                        0.0, limit)
    ok = np.abs(fisheye_theta_d(theta, k4) - target) < 1e-9 * np.maximum(1.0, target)
    return theta, ok


def fisheye_mask(k4, theta_max: float, fx: float, fy: float, cx: float, cy: float, width: int,
                 height: int) -> np.ndarray:
    """(height, width) bool: the pixels whose ray is inside ``theta_max`` (the image circle)."""
    u = (np.arange(width) + 0.5 - cx) / fx
    v = (np.arange(height) + 0.5 - cy) / fy
    radius = np.hypot(u[None, :], v[:, None])
    theta, ok = fisheye_theta(radius, k4, theta_max)
    return ok & (theta <= theta_max)


def fisheye_lens(params, width: int, height: int, theta_max: float | None = None) -> Lens:
    """The lens of an OPENCV_FISHEYE camera (fx fy cx cy k1 k2 k3 k4), trusted up to ``theta_max``, the fold
    and :data:`LARGEST_ANGLE`, whichever is first; by default up to the picture's furthest corner."""
    fx, fy, cx, cy, *k = (float(v) for v in params)
    fold = fisheye_fold(k)
    if theta_max is None or not np.isfinite(theta_max):
        corner = max(np.hypot((x - cx) / fx, (y - cy) / fy) for x in (0, width) for y in (0, height))
        theta, ok = fisheye_theta(np.array([corner]), k, fold)
        theta_max = float(theta[0]) if ok[0] else fold
    return Lens(k=(k[0], k[1], k[2], k[3], 0.0, 0.0), p=(0.0, 0.0), r2_max=0.0, half_extent=(0.0, 0.0),
                model="fisheye", theta_max=float(min(theta_max, fold, LARGEST_ANGLE)))


@functools.lru_cache(maxsize=16)
def _circle(k: tuple, theta_max: float, fx: float, fy: float, cx: float, cy: float, width: int,
            height: int) -> np.ndarray:
    mask = fisheye_mask(k, theta_max, fx, fy, cx, cy, width, height)
    mask.setflags(write=False)
    return mask


def image_circle(camera, width: int, height: int) -> np.ndarray | None:
    """(height, width) bool of a fisheye camera's picture: the pixels inside its theta_max, the only ones
    it sees (#55); None for any other camera, or when the circle holds the whole picture."""
    lens = getattr(camera, "lens", None)
    if lens is None or lens.model not in ("fisheye", "mei"):
        return None
    proj = np.asarray(camera.proj_matrix, np.float64)
    fx, fy = proj[0, 0] * width / 2, proj[1, 1] * height / 2
    cx, cy = (proj[0, 2] + 1) * width / 2, (proj[1, 2] + 1) * height / 2
    if lens.model == "mei":
        mask = _mei_circle(lens, float(fx), float(fy), float(cx), float(cy), int(width), int(height))
        return None if mask.all() else mask
    mask = _circle(tuple(float(v) for v in lens.k[:4]), float(lens.theta_max), float(fx), float(fy),
                   float(cx), float(cy), int(width), int(height))
    return None if mask.all() else mask


# Mei's unified model (#56), as the two lenses of a 360 camera are calibrated (engine.survey.insta360.Lens):
# a direction p is first projected from a second centre xi behind the sphere's, x = p.xy / (p.z + xi |p|), then
# distorted as OpenCV does, radially by 1 + k1 r^2 + ... + k5 r^10 and tangentially by p1 p2. Directions far
# behind the lens's plane project too; the unified projection folds where 1 + xi cos(theta) = 0.
MEI_MODELS = ("MEI",)
MEI_PARAMS = 12  # fx fy cx cy xi k1 k2 k3 k4 k5 p1 p2


def mei_distort(x: np.ndarray, k, p) -> np.ndarray:
    """Distorted coordinates of points ``x`` (..., 2) of the unified plane."""
    k1, k2, k3, k4, k5 = (float(v) for v in tuple(k)[:5])
    p1, p2 = (float(v) for v in p)
    u, v = x[..., 0], x[..., 1]
    r2 = u * u + v * v
    grow = 1 + r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * (k4 + r2 * k5))))
    return np.stack([u * grow + 2 * p1 * u * v + p2 * (r2 + 2 * u * u),
                     v * grow + p1 * (r2 + 2 * v * v) + 2 * p2 * u * v], -1)


def mei_direction(d: np.ndarray, xi: float, k, p) -> np.ndarray:
    """Distorted normalised coordinates (..., 2) of view-space directions or points ``d`` (..., 3)."""
    d = np.asarray(d, np.float64)
    w = d[..., 2] + xi * np.linalg.norm(d, axis=-1)
    return mei_distort(d[..., :2] / w[..., None], k, p)


def mei_ray(m: np.ndarray, xi: float, k, p) -> tuple[np.ndarray, np.ndarray]:
    """(unit view-space rays (..., 3) of distorted normalised coordinates ``m`` (..., 2), whether each is one):
    the distortion undone by Newton's method, then the unified projection's closed-form inverse."""
    m = np.asarray(m, np.float64)
    x = m.copy()
    k1, k2, k3, k4, k5 = (float(v) for v in tuple(k)[:5])
    p1, p2 = (float(v) for v in p)
    for _ in range(20):
        u, v = x[..., 0], x[..., 1]
        r2 = u * u + v * v
        grow = 1 + r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * (k4 + r2 * k5))))
        slope = k1 + r2 * (2 * k2 + r2 * (3 * k3 + r2 * (4 * k4 + r2 * 5 * k5)))  # d grow / d r2
        a = grow + 2 * u * u * slope + 2 * p1 * v + 6 * p2 * u
        b = 2 * u * v * slope + 2 * p1 * u + 2 * p2 * v
        c = 2 * u * v * slope + 2 * p1 * u + 2 * p2 * v
        e = grow + 2 * v * v * slope + 6 * p1 * v + 2 * p2 * u
        f = mei_distort(x, k, p) - m
        det = a * e - b * c
        det = np.where(np.abs(det) > 1e-12, det, 1e-12)
        x = x - np.stack([(e * f[..., 0] - b * f[..., 1]) / det, (a * f[..., 1] - c * f[..., 0]) / det], -1)
    r2 = (x * x).sum(-1)
    under = 1 + (1 - xi * xi) * r2
    s = (xi + np.sqrt(np.maximum(under, 0.0))) / (1 + r2)
    ray = np.concatenate([s[..., None] * x, (s - xi)[..., None]], -1)
    ok = (under >= 0) & (np.abs(mei_distort(x, k, p) - m).max(-1) < 1e-9) & (1 + xi * ray[..., 2] > 0)
    return ray / np.linalg.norm(ray, axis=-1, keepdims=True), ok


def mei_fold(xi: float, k, p) -> float:
    """The angle from the axis past which the lens is not trusted: where the unified projection or the radial
    distortion stops widening outward, at most :data:`LARGEST_ANGLE`."""
    angles = np.linspace(0.0, LARGEST_ANGLE, 8193)[1:]
    if xi > 1:
        angles = angles[1 + xi * np.cos(angles) > 0]
    radius = np.linalg.norm(mei_direction(np.stack([np.sin(angles), np.zeros_like(angles), np.cos(angles)], -1),
                                          xi, k, (0.0, 0.0)), axis=-1)
    bad = np.flatnonzero(np.diff(radius) <= 0)
    return float(angles[bad[0]] if len(bad) else angles[-1])


def mei_lens(params, width: int, height: int, theta_max: float | None = None) -> Lens:
    """The lens of a MEI camera (fx fy cx cy xi k1..k5 p1 p2), trusted up to ``theta_max`` and its fold; by
    default up to the circle that fits in the picture (a lens's picture is the square around its circle)."""
    fx, fy, cx, cy, xi, *rest = (float(v) for v in params)
    k, p = tuple(rest[:5]), tuple(rest[5:7])
    fold = mei_fold(xi, k, p)
    if theta_max is None or not np.isfinite(theta_max):
        edge = min(cx, cy, width - cx, height - cy)
        ring = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        m = np.stack([edge * np.cos(ring) / fx, edge * np.sin(ring) / fy], -1)
        ray, ok = mei_ray(m, xi, k, p)
        theta_max = float(np.arccos(np.clip(ray[ok, 2], -1, 1)).min()) if ok.any() else fold
    return Lens(k=(*k, 0.0), p=p, r2_max=0.0, half_extent=(0.0, 0.0), model="mei",
                theta_max=float(min(theta_max, fold)), xi=xi)


@functools.lru_cache(maxsize=16)
def _mei_circle(lens: Lens, fx: float, fy: float, cx: float, cy: float, width: int, height: int) -> np.ndarray:
    mask = mei_mask(lens, fx, fy, cx, cy, width, height)
    mask.setflags(write=False)
    return mask


def mei_mask(lens: Lens, fx: float, fy: float, cx: float, cy: float, width: int, height: int) -> np.ndarray:
    """(height, width) bool: the pixels of a Mei camera whose ray is within its ``theta_max``."""
    u = (np.arange(width) + 0.5 - cx) / fx
    v = (np.arange(height) + 0.5 - cy) / fy
    m = np.stack(np.broadcast_arrays(u[None, :], v[:, None]), -1)
    ray, ok = mei_ray(m, lens.xi, lens.k, lens.p)
    return ok & (ray[..., 2] >= np.cos(lens.theta_max))


def lens_below(camera, width: int, height: int, said: dict, frame: str, lens: int) -> np.ndarray | None:
    """(height, width) bool of a rig frame's lens picture (#56): the pixels within ``said["hide_below"]`` degrees of
    straight down, which ``said["lens_down"][frame][lens]`` gives in the lens's frame; None when nothing is hidden."""
    down = said.get("lens_down", {}).get(frame)
    lens_model = getattr(camera, "lens", None)
    if not said.get("hide_below") or down is None or lens_model is None or lens_model.model != "mei":
        return None
    proj = np.asarray(camera.proj_matrix, np.float64)
    fx, fy = proj[0, 0] * width / 2, proj[1, 1] * height / 2
    cx, cy = (proj[0, 2] + 1) * width / 2, (proj[1, 2] + 1) * height / 2
    return _mei_below(lens_model, float(fx), float(fy), float(cx), float(cy), int(width), int(height),
                      tuple(float(v) for v in down[lens]), float(said["hide_below"]))


@functools.lru_cache(maxsize=4)
def _mei_below(lens: Lens, fx: float, fy: float, cx: float, cy: float, width: int, height: int, down: tuple,
               degrees: float) -> np.ndarray:
    u = (np.arange(width) + 0.5 - cx) / fx
    v = (np.arange(height) + 0.5 - cy) / fy
    ray, ok = mei_ray(np.stack(np.broadcast_arrays(u[None, :], v[:, None]), -1), lens.xi, lens.k, lens.p)
    mask = ok & (ray @ np.asarray(down) >= np.cos(np.radians(degrees)))
    mask.setflags(write=False)
    return mask
