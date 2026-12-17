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
from typing import Callable, NamedTuple

import numpy as np

from engine import computer
from engine.sfm.correspondences import DEFAULT_FOCAL
from engine.sfm.cube import CUBE
from engine.sfm.gpu import Gpu
from engine.sfm.survey import MAX_STRETCH, LensError
from engine.survey import colmap_io as io
from engine.survey.photos import Photo

CHUNK_PHOTOS = 1000
MAX_ERROR = 2.0
OPENCV, FULL_OPENCV = 4, 6
USUAL, CONFIRMED, SAME = 0.75, 1.25, 1.1  # a common focal length; how far from the estimate, and two results apart
FOCALS = 1.2, 0.7  # focal lengths (image widths) to start from where no photo records it and the matches do not tell
LOGGED = r"(adjust|chunk|not enough|[\d,]+ (photos|points))"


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


class Tried(NamedTuple):
    """An alignment set aside to be compared with one from another focal length."""
    sound: bool
    focal: float  # in image widths
    names: list[str]
    sparse: Path


class Aligner:
    def __init__(self, work: Path, images: Path, database: Path, log: Callable[[str], None],
                 chunk_photos: int = CHUNK_PHOTOS, memory_gb: float = 0.0, backend: str = "vulkan",
                 cg_precision: int = 1) -> None:
        self.work, self.images, self.database, self.log = Path(work), Path(images), Path(database), log
        self.chunk_photos, self.memory_gb, self.backend = chunk_photos, memory_gb, backend
        self.cg_precision = cg_precision
        self.gpu: Gpu | None = None  # The survey's, else one of its own per alignment.
        self._stop = threading.Event()
        self.focal: float | None = None  # of photos that do not record it, in image widths; None: from the matches.
        self.unrecorded, self.estimate = False, 0.0  # whether there are such photos; what the matches told, or 0.
        self.lenses, self.simpler = np.zeros((0, 2)), False  # how those came out of the last :meth:`refine`.

    def stop(self) -> None:
        self._stop.set()

    def start_from_matches(self, names: list[str], gps: dict[str, np.ndarray] | None = None):
        """(names, rotations, centres) of the photos a global start reaches from the matches
        alone (:mod:`engine.sfm.mapper`); centres from ``gps`` when given (NaN for a photo without)."""
        from engine.sfm import mapper
        from engine.sfm import survey as S
        out = self.work / "start"
        out.mkdir(parents=True, exist_ok=True)
        n = len(names)
        np.savez(out / "start.npz", names=np.array(names), rotations=np.tile(np.eye(3), (n, 1, 1)),
                 centres=np.zeros((n, 3)), looks=np.zeros((n, 2)))
        try:
            sv = S.Survey({"start": str(out / "start.npz"), "database": str(self.database), "focal": self.focal})
        except SystemExit as error:
            raise AlignError(str(error)) from None
        self.unrecorded = bool(sv.unrecorded.any())
        self.estimate = float(np.median([DEFAULT_FOCAL * found / guess for guess, found in sv.focals])) if sv.focals else 0.0
        for guess, found in sv.focals:
            self.log(f"focal length not recorded: {found:,.0f} px from the matches (the usual guess is {guess:,.0f})")
        if self.focal is None and sv.unrecorded.sum() > len(sv.focals):
            self.log("focal length not recorded, and the matches do not tell it: starting from the usual guess")
        where = None if gps is None else np.array([gps[name] for name in sv.names], float)
        rot, pos, ok = mapper.start(sv, where, self.log, self._stop.is_set, self.gpu)
        shutil.rmtree(out, ignore_errors=True)
        if ok.sum() < 3:
            raise AlignError("the photos do not overlap enough, or were all taken from the same place: "
                             "their matches do not join enough of them")
        return [name for name, k in zip(sv.names, ok) if k], rot[ok], pos[ok]

    def align_from_matches(self, names: list[str], gps: dict[str, np.ndarray] | None, arrange: Callable, sparse: Path,
                           step: Callable = lambda _, work: work()) -> list[str]:
        """Place the photos from the matches alone, adjust them into ``sparse`` and return their names.
        ``arrange`` turns the names, rotations and centres found into the rotations, centres and looks
        to adjust from.

        Where the photos do not record their focal length, the lens must confirm what the matches told, or
        come out the same from two different starts: a flat strip fits almost any lens, and a wrong start can
        end in a bent model. Else the most usual lens is kept, and the log says that it is uncertain."""
        tried: list[Tried] = []
        failed, told = None, 0.0
        self.focal = None
        try:
            for focal in (None, *FOCALS):
                if focal is not None:
                    if focal == DEFAULT_FOCAL and not told:
                        continue  # The first try began from it.
                    self.log(f"trying again from a focal length of {focal:g} image widths")
                self.focal, self.estimate = focal, 0.0
                try:
                    got, rots, centres = step("mapping", lambda: self.start_from_matches(names, gps))
                    told = told if focal else self.estimate
                    poses = arrange(got, rots, centres)
                    step("refining", lambda: self.refine(got, *poses, sparse))
                except (AlignError, LensError) as error:
                    told = told if focal else self.estimate
                    if self._stop.is_set() or not self.unrecorded or not (
                            tried or told or isinstance(error, LensError)):
                        raise
                    failed = error
                    self.log(f"the photos could not be aligned from this focal length ({error})")
                    continue
                if not self.unrecorded or not len(self.lenses):
                    return got
                f, stretch = float(np.median(self.lenses[:, 0])), float(self.lenses[:, 1].max())
                near = not focal and told and max(f / told, told / f) < CONFIRMED
                sound = stretch <= MAX_STRETCH and (near or not self.simpler)
                if sound and (near or any(t.sound and max(f / t.focal, t.focal / f) < SAME for t in tried)):
                    if not told:
                        self.log(f"focal length of {f:.2f} image widths from two different starts; photos like these "
                                 "hardly tell it, so heights can be off")
                    return got
                self.log(f"the lens came out at {f:.2f} image widths" + (
                    "" if sound else f", its two focal lengths {stretch * 100:.0f}% apart: unrealistic"
                    if stretch > MAX_STRETCH else ", with a simpler lens model") + "; checking from another start")
                aside = self.work / f"tried{len(tried)}"
                shutil.rmtree(aside, ignore_errors=True)
                shutil.move(sparse, aside)
                tried.append(Tried(sound, f, got, aside))
            if not tried:
                raise failed
            most = max(len(t.names) for t in tried)
            best = min((t for t in tried if len(t.names) >= 0.9 * most),
                       key=lambda t: (not t.sound, abs(math.log(t.focal / USUAL))))
            shutil.rmtree(sparse, ignore_errors=True)
            shutil.move(best.sparse, sparse)
            self.log(f"the focal length of these photos is uncertain ({best.focal:.2f} image widths is used), and the "
                     "model can be bent: photos from more directions and heights, or that record it, help")
            return best.names
        finally:
            self.focal = None
            for t in tried:
                shutil.rmtree(t.sparse, ignore_errors=True)

    def refine(self, names: list[str], rotations, centres, looks, sparse: Path) -> None:
        """Adjust the photos from these poses; one COLMAP model per separate site in ``sparse``,
        the biggest first."""
        self._stop.clear()
        out = self.work / "adjust"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        np.savez(out / "start.npz", names=np.array(names), rotations=rotations, centres=centres,
                 looks=looks)
        job = {"start": str(out / "start.npz"), "database": str(self.database),
               "images": str(self.images), "focal": self.focal, "out": str(out / "models"),
               "chunk_photos": self.chunk_photos, "memory_gb": self.memory_gb, "cg_precision": self.cg_precision}
        try:
            models = self._slang(job)
        except NotImplementedError as error:
            raise AlignError(str(error)) from None
        self.lenses = np.concatenate([z["lenses"] for z in models]) if models else np.zeros((0, 2))
        self.simpler = any(z["simpler"] for z in models)
        ids = {n: i + 1 for i, n in enumerate(names)}
        shutil.rmtree(sparse, ignore_errors=True)
        for k, z in enumerate(models):
            error = float(z["error"])
            if not error <= MAX_ERROR:
                raise AlignError(f"the photos do not fit together ({error:.1f} px)")
            cams = [(c + 1, CUBE, w, h, tuple(p[:8])) if cube else
                    (c + 1, FULL_OPENCV if len(p) == 12 else OPENCV, w, h, tuple(p)) for c, (p, (w, h), cube)
                    in enumerate(zip(np.asarray(z["params"]).tolist(), np.asarray(z["sizes"]).tolist(), z["cubes"]))]
            got = [str(n) for n in z["names"]]
            io.write_model(io.Model(names=got, image_ids=[ids[n] for n in got],
                                    camera_ids=[int(c) + 1 for c in z["camera"]],
                                    rotations=z["rotations"], centres=z["centres"],
                                    points=z["points"], colours=z["colours"],
                                    cameras_bin=io.write_cameras(cams)), sparse / str(k))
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
