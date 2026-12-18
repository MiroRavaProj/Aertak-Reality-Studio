# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The site frame: UTM metres around a rounded origin, shared by every chunk of a survey.

Chunks reconstructed and trained in this frame need no merging step, positions stay small
enough for float32, and ``origin`` + ``crs`` is the project's georeference."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from engine.frontend.geo import utm_code, utm_to_wgs84, wgs84_to_utm


@dataclass(frozen=True)
class SiteFrame:
    zone: int
    south: bool
    origin: tuple[float, float, float]
    # Up in every site frame: UTM's z, or the up :func:`engine.survey.align.level` turned to +z for
    # photos without GPS. The orthophoto, the surface model and the 3D view all take it from here.
    UP: ClassVar[tuple[float, float, float]] = (0.0, 0.0, 1.0)

    @property
    def local(self) -> bool:
        """Photos without GPS: a frame of their own, level but in no coordinate system."""
        return self.zone == 0

    @property
    def crs(self) -> str:
        return "local" if self.local else utm_code(self.zone, self.south)

    @classmethod
    def unplaced(cls) -> SiteFrame:
        return cls(0, False, (0.0, 0.0, 0.0))

    @classmethod
    def around(cls, lat: float, lon: float, alt: float) -> SiteFrame:
        zone = int(math.floor((lon + 180.0) / 6.0)) % 60 + 1
        south = lat < 0
        e, n = wgs84_to_utm(lon, lat, zone, south)
        return cls(zone, south, (round(e, -2), round(n, -2), float(round(alt))))

    def to_site(self, lat: float, lon: float, alt: float) -> tuple[float, float, float]:
        e, n = wgs84_to_utm(lon, lat, self.zone, self.south)
        ox, oy, oz = self.origin
        return (e - ox, n - oy, alt - oz)

    def to_lonlat(self, x: float, y: float) -> tuple[float, float]:
        if self.local:
            raise ValueError("these photos have no GPS: the model is in no coordinate system")
        return utm_to_wgs84(x + self.origin[0], y + self.origin[1], self.zone, self.south)

    def to_json(self) -> dict:
        return {"zone": self.zone, "south": self.south, "origin": list(self.origin),
                "crs": self.crs}

    @classmethod
    def from_json(cls, d: dict) -> SiteFrame:
        return cls(int(d["zone"]), bool(d["south"]), tuple(float(v) for v in d["origin"]))


def look_point(xyz, rel_alt: float | None, pitch: float | None, yaw: float | None,
               max_reach: float = 3.0) -> np.ndarray:
    """Where an oblique camera's optical axis meets the ground (plan XY), for assigning photos
    to the cells they see. Nadir or unknown photos look straight down."""
    x, y = float(xyz[0]), float(xyz[1])
    if rel_alt is None or pitch is None or yaw is None or pitch < -75.0 or rel_alt <= 0:
        return np.array([x, y])
    down = math.radians(max(5.0, -pitch))
    reach = min(rel_alt / math.tan(down), max_reach * rel_alt)
    a = math.radians(yaw)
    return np.array([x + reach * math.sin(a), y + reach * math.cos(a)])
