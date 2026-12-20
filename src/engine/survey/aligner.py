# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The survey's aligner: the photos' GPS and gimbal angles (or poses found from the matches)
give a rough start, and the GPU adjustment of :mod:`engine.sfm.align` over the matches does the
rest, on Vulkan or D3D12, for any number of photos."""
from __future__ import annotations

import math
import re
import shutil
import threading
from pathlib import Path
from typing import Callable

import numpy as np

from engine import computer
from engine.sfm.cube import CUBE
from engine.sfm.gpu import Gpu
from engine.survey import colmap_io as io
from engine.survey.photos import Photo

CHUNK_PHOTOS = 1000
MAX_ERROR = 2.0
OPENCV, OPENCV_FISHEYE, FULL_OPENCV = 4, 5, 6
LOGGED = r"(adjust|chunk|lens of|not enough|[\d,]+ (photos|points)|focal|warning|kept the EXIF|the (focal|EXIF|photos do not align))"


LENSES_FILE = "fisheye.json"  # Beside a model with fisheye cameras: how far from its axis each sees.


def write_lenses(model: Path, cams: list[tuple], theta_max) -> None:
    """``fisheye.json`` of a model: for each OPENCV_FISHEYE camera (by its id in cameras.bin) the widest
    angle from its axis that its photos show, in radians ("theta_max") and degrees: the lens is trusted
    within it, and an undistorted view should not reach past it."""
    import json
    seen = np.asarray(theta_max if theta_max is not None else np.full(len(cams), np.nan), float)
    out = {str(c[0]): {"theta_max": float(seen[k]), "degrees": round(math.degrees(float(seen[k])), 2)}
           for k, c in enumerate(cams) if c[1] == OPENCV_FISHEYE and np.isfinite(seen[k])}
    (Path(model) / LENSES_FILE).write_text(json.dumps({"cameras": out}, indent=1), encoding="utf-8")


class AlignError(RuntimeError):
    pass


def can_start(photos: list[Photo]) -> bool:
    """Whether every photo says where it was and which way it looked."""
    return all(p.yaw is not None and p.pitch is not None for p in photos)


def start_poses(photos: list[Photo], zone: int) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera rotations and centres from each photo's GPS and gimbal. Yaw counts from
    true north and the site frame from grid north: the difference is the convergence."""
    rots, centres = [], []
    for p in photos:
        grid = math.degrees(math.atan(math.tan(math.radians(p.lon - (zone * 6 - 183)))
                                      * math.sin(math.radians(p.lat))))
        a, e = math.radians(p.yaw - grid), math.radians(p.pitch)
        z = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
        x = np.array([math.cos(a), -math.sin(a), 0.0])
        if p.roll is not None and abs(p.roll) > 90.0:
            x = -x
        rots.append(np.stack([x, np.cross(z, x), z]))
        centres.append(p.xyz)
    return np.array(rots), np.array(centres, dtype=float)


class Aligner:
    def __init__(self, work: Path, images: Path, database: Path, log: Callable[[str], None],
                 chunk_photos: int = CHUNK_PHOTOS, memory_gb: float = 0.0, backend: str = "vulkan",
                 cg_precision: int = 1) -> None:
        self.work, self.images, self.database, self.log = Path(work), Path(images), Path(database), log
        self.chunk_photos, self.memory_gb, self.backend = chunk_photos, memory_gb, backend
        self.cg_precision = cg_precision
        self.gpu: Gpu | None = None  # The survey's, else one of its own per alignment.
        self.focal: list[dict] = []  # Each camera's focal length against its start, of the last refine.
        self.pair_poses = "opencv"  # how the start finds its pairs' poses: mapper.relative_poses' route
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def start_from_matches(self, names: list[str], gps: dict[str, np.ndarray] | None = None,
                           frames: dict[str, tuple[int, int]] | None = None):
        """(names, rotations, centres) of the photos a global start reaches from the matches
        alone (:mod:`engine.sfm.mapper`); centres from ``gps`` when given (NaN for a photo without).
        ``frames``: (video, frame) of the frames of videos whose order holds (#80)."""
        from engine.sfm import mapper
        from engine.sfm import survey as S
        out = self.work / "start"
        out.mkdir(parents=True, exist_ok=True)
        n = len(names)
        np.savez(out / "start.npz", names=np.array(names), rotations=np.tile(np.eye(3), (n, 1, 1)),
                 centres=np.zeros((n, 3)), looks=np.zeros((n, 2)))
        try:
            sv = S.Survey({"start": str(out / "start.npz"), "database": str(self.database)})
        except SystemExit as error:
            raise AlignError(str(error)) from None
        for guess, found, how in sv.focals:
            self.log(f"focal length not recorded: {found:,.0f} px from the matches"
                     + (", all pairs fitted at once" if how == "graph" else "") + f" (the usual guess is {guess:,.0f})"
                     if found else "focal length not recorded, and the matches do not tell it: starting from the usual "
                                   f"guess, {guess:,.0f} px")
        where = None if gps is None else np.array([gps[name] for name in sv.names], float)
        order = None if not frames else np.array([frames.get(name, (-1, 0)) for name in sv.names], int)
        rot, pos, ok = mapper.start(sv, where, self.log, self._stop.is_set, self.gpu, order, self.pair_poses)
        shutil.rmtree(out, ignore_errors=True)
        if ok.sum() < 3:
            raise AlignError("the photos do not overlap enough, or were all taken from the same place: "
                             "their matches do not join enough of them")
        return [name for name, k in zip(sv.names, ok) if k], rot[ok], pos[ok]

    def refine(self, names: list[str], rotations, centres, looks, sparse: Path, gps: bool = True,
               rest: list[str] = (), held: tuple | None = None) -> None:
        """Adjust the photos from these poses; one COLMAP model per separate site in ``sparse``,
        the biggest first. Without ``gps``, focal lengths are held softly to their EXIF values.
        ``rest``: photos without a pose, placed against the adjusted points where they can be (#85).
        ``held``: (each photo's GPS in the site frame, NaN without; sigma in metres): each held softly to it (#125)."""
        self._stop.clear()
        out = self.work / "adjust"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        if rest:
            k = len(rest)
            names = list(names) + list(rest)
            rotations = np.concatenate([rotations, np.full((k, 3, 3), np.nan)])
            centres = np.concatenate([centres, np.full((k, 3), np.nan)])
            looks = np.concatenate([looks, np.zeros((k, 2))])
        where = {} if held is None else {"gps": np.concatenate([held[0], np.full((len(rest), 3), np.nan)])}
        np.savez(out / "start.npz", names=np.array(names), rotations=rotations, centres=centres,
                 looks=looks, **where)
        job = {"gps_sigma": held[1]} if held else {}
        job |= {"start": str(out / "start.npz"), "database": str(self.database),
               "images": str(self.images), "out": str(out / "models"),
               "chunk_photos": self.chunk_photos, "memory_gb": self.memory_gb, "cg_precision": self.cg_precision,
               "focal_prior": not gps}
        try:
            models = self._slang(job)
        except NotImplementedError as error:
            raise AlignError(str(error)) from None
        ids = {n: i + 1 for i, n in enumerate(names)}
        self.focal = [entry for z in models for entry in z.get("focal", [])]
        shutil.rmtree(sparse, ignore_errors=True)
        for k, z in enumerate(models):
            error = float(z["error"])
            if not error <= MAX_ERROR:
                raise AlignError(f"the photos do not fit together ({error:.1f} px)")
            fisheyes = z.get("fisheyes", np.zeros(len(z["cubes"]), bool))
            cams = [(c + 1, CUBE, w, h, tuple(p[:8])) if cube else (c + 1, OPENCV_FISHEYE, w, h, tuple(p[:8])) if fish
                    else (c + 1, FULL_OPENCV if len(p) == 12 else OPENCV, w, h, tuple(p)) for c, (p, (w, h), cube, fish)
                    in enumerate(zip(np.asarray(z["params"]).tolist(), np.asarray(z["sizes"]).tolist(), z["cubes"],
                                     fisheyes))]
            got = [str(n) for n in z["names"]]
            io.write_model(io.Model(names=got, image_ids=[ids[n] for n in got],
                                    camera_ids=[int(c) + 1 for c in z["camera"]],
                                    rotations=z["rotations"], centres=z["centres"],
                                    points=z["points"], colours=z["colours"],
                                    cameras_bin=io.write_cameras(cams)), sparse / str(k))
            if np.any(fisheyes):
                write_lenses(sparse / str(k), cams, z.get("theta_max"))
        shutil.rmtree(out, ignore_errors=True)

    def _slang(self, job: dict) -> list[dict]:
        from engine.sfm import align
        gpu = self.gpu or Gpu.create(self.backend)
        try:
            return self._run(align, job, gpu)
        finally:
            if gpu is not self.gpu:
                gpu.close()

    def _run(self, align, job: dict, gpu: Gpu) -> list[dict]:
        with (self.work / "adjust.log").open("a", encoding="utf-8") as f:
            f.write(f"computer {computer.code()}\n")

            def say(line: str) -> None:
                f.write(line + "\n")
                f.flush()
                if re.match(LOGGED, line):
                    self.log(line)

            return align.run(job, gpu, say, self._stop.is_set)
