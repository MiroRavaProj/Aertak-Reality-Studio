"""The light on the placed 3D models (#160): what a sky picture says about its sun and its soft light, turned with the
sky, and the light for a plain background."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine.backend.render.models import Light

LOWEST = 3.0                     # Degrees over the horizon: a lower sun gives shadows without an end.
GROUND = 0.3                     # How much of its light the ground gives back to the walls.
_SMALL = 1024, 512               # The picture is measured at this size.
# Spherical harmonics up to the second band as 1, x, y, z, xy, yz, 3zz - 1, xz, xx - yy: their constants squared times
# what a matte surface keeps of each band.
_KEPT = (np.array([0.282095, 0.488603, 0.488603, 0.488603, 1.092548, 1.092548, 0.315392, 1.092548, 0.546274]) ** 2
         * [1, 2 / 3, 2 / 3, 2 / 3, 1 / 4, 1 / 4, 1 / 4, 1 / 4, 1 / 4])
_GREY = np.array([0.2126, 0.7152, 0.0722])


def _bands(n: np.ndarray) -> np.ndarray:
    x, y, z = np.moveaxis(np.asarray(n, float), -1, 0)
    return np.stack([np.ones_like(x), x, y, z, x * y, y * z, 3 * z * z - 1, x * z, x * x - y * y], -1)


@dataclass(frozen=True)
class SkyLight:
    """The light of a sky, in its own frame (east, north, up)."""
    sun: np.ndarray              # towards the sun, or the brightest spot
    color: np.ndarray            # of its light on a surface that faces it, linear
    ambient: np.ndarray          # (9, 3): the soft light on a surface with normal n is _bands(n) @ ambient


# From the south-west, for a plain background: no two walls look alike.
PLAIN = SkyLight(np.array([-0.4350, -0.5317, 0.7251]), np.array([0.62, 0.59, 0.53]),
                 np.array([[0.38, 0.39, 0.405], [0, 0, 0], [0, 0, 0], [0.08, 0.11, 0.155], *[[0, 0, 0]] * 5]))


def read_light(pixels: np.ndarray) -> SkyLight:
    """The light of a 360-degree picture (sRGB bytes, north in the middle). A picture ends at white, so how much
    stronger than the sky the sun is has to be told from how far its spot stands out: a clear sky gives a strong one,
    an even grey sky none."""
    import cv2
    small = cv2.resize(pixels[..., :3], _SMALL, interpolation=cv2.INTER_AREA) / 255.0
    light = np.where(small <= 0.04045, small / 12.92, ((small + 0.055) / 1.055) ** 2.4)
    across, down = _SMALL
    turn = ((np.arange(across) + 0.5) / across - 0.5) * 2 * np.pi
    high = (0.5 - (np.arange(down) + 0.5) / down) * np.pi
    look = np.stack([np.outer(np.cos(high), np.sin(turn)), np.outer(np.cos(high), np.cos(turn)),
                     np.outer(np.sin(high), np.ones(across))], -1)
    area = np.outer(np.cos(high), np.ones(across)) * (np.pi / down) * (2 * np.pi / across)
    grey = light @ _GREY
    sky = look[..., 2] > 0

    edge = 32                                    # The picture goes on from its right side to its left.
    wide = cv2.copyMakeBorder(grey.astype(np.float32), 0, 0, edge, edge, cv2.BORDER_WRAP)
    soft = np.where(sky, cv2.GaussianBlur(wide, (0, 0), 5)[:, edge:-edge], 0)
    peak = float(soft.max())
    near = sky & (look @ look[np.unravel_index(soft.argmax(), soft.shape)] > np.cos(np.radians(8)))
    near &= grey >= 0.9 * grey[near].max()
    sun = (look * (area * near)[..., None]).sum((0, 1))
    sun /= max(np.linalg.norm(sun), 1e-9)

    strong = np.clip((peak / max(float(np.percentile(grey[sky], 25)), 0.02) - 2.8) / 2.7, 0.0, 1.0)
    low = np.clip(sun[2] / 0.35, 0.0, 1.0)       # The air takes most of a low sun, and leaves the red.
    times = 4.0 * strong * (0.25 + 0.75 * low)   # The sun on a surface that faces it, against the sky from above.

    above = float((grey * area * look[..., 2])[sky].sum()) / np.pi      # On level ground, without the sun.
    light = 0.35 * light + 0.65 * grey[..., None]        # Cameras take away most of the blue in the shade.
    light[~sky] = GROUND * above * (1.0 + times * sun[2])        # Not the picture's: the ground here is the scene's.
    ambient = _KEPT[:, None] * np.einsum("ijk,ijc,ij->kc", _bands(look), light, area)
    warm = low * low * (3 - 2 * low)
    color = np.array([1.0, 0.58, 0.32]) * (1 - warm) + np.array([1.0, 0.95, 0.88]) * warm
    color /= color @ _GREY
    # Exposed as the pictures are: a white ground is just white, and a wall that faces the sun little more.
    level = np.clip(np.sqrt(above / 0.3), 0.4, 1.0) / max(1.0 + times * sun[2], (0.6 + times) / 1.1)
    return SkyLight(sun, color * times * level, ambient / max(above, 1e-6) * level)


def light(sky: SkyLight | None, sky_from_scene: np.ndarray, height: float = 0.0, brightness: float = 1.0,
          shadow: float = 1.0) -> Light:
    """The light on the models under ``sky`` (None: a plain background). ``sky_from_scene``: the sky's east, north and
    up in the scene, one per row (:func:`~engine.frontend.viewer.skybox.frame`). ``height``: of the sun in degrees, 0
    for the sky's own; ``shadow``: 0 without shadows to 1."""
    sky = PLAIN if sky is None else sky
    east, north, up = sky.sun
    high = np.radians(max(height or np.degrees(np.arcsin(np.clip(up, -1, 1))), LOWEST))
    flat = np.array([east, north]) / max(np.hypot(east, north), 1e-9)
    sun = np.array([*(flat * np.cos(high)), np.sin(high)]) @ sky_from_scene
    rows = lambda a: tuple(tuple(float(v) for v in row) for row in a)       # noqa: E731
    return Light(tuple(map(float, sun)), tuple(map(float, sky.color * brightness)), rows(sky.ambient * brightness),
                 rows(sky_from_scene), float(np.clip(shadow, 0.0, 1.0)))
