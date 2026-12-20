# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Keystone's alignment of a survey (``engine.sfm.survey.run_group``) on the engine's GPU
runtime, Vulkan or D3D12, without PyTorch or CUDA. One device, command recorder, kernel library
and SceneState serve every scene of the survey.

Sizes follow Keystone's worker from the GPU's free memory (DXGI here, CUDA there): the share of
tracks, the chunk size, and the largest reduced system solved densely; larger ones take the
implicit conjugate gradients, so no number of photos is too many."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from engine.backend.compute.memory import free_bytes
from engine.sfm import survey as S
from engine.sfm.bundle import MAX_DENSE
from engine.sfm.gpu import Gpu
from engine.sfm.reference import FISHEYE
from engine.sfm.refine import Options, bogus_images, configure, refine, squared_errors
from engine.sfm.state import SceneState
from engine.sfm.tracks import Tracks

GB = 2 ** 30
BYTES_PER_OBS = 9000  # Keystone's worker's sizes, so that both choose the same shares and solvers.
BASE_BYTES = 3 * GB
UNKNOWN_FREE_GB = 8.0


# Conjugate-gradient precision: (eta, iterations) per level. 1 is Keystone's; 3 placed every
# photo of campogalliano (928) as the dense solve does, where 1 left two of them metres off.
CG_PRECISION = {1: (0.1, 200), 2: (0.03, 350), 3: (0.01, 500)}


class SlangAdjuster:
    """``survey.Adjuster`` on engine.sfm."""

    def __init__(self, gpu: Gpu, memory_gb: float = 0.0, stopped: Callable[[], bool] = lambda: False,
                 solver: str = "direct", cg_precision: int = 1) -> None:
        self.gpu, self.device, self.commands, self.kernels = gpu, gpu.device, gpu.commands, gpu.kernels
        self.solver, self.solved_by = solver, ""
        self.eta, self.cg_max_iterations = CG_PRECISION[min(max(int(cg_precision), 1), max(CG_PRECISION))]
        self.state: SceneState | None = None
        self.stopped = stopped
        free = free_bytes(self.device)
        free = UNKNOWN_FREE_GB * GB if free is None else free
        if memory_gb > 0:
            free = min(free, memory_gb * GB)
        self.free_gb, self.usable = free / GB, 0.9 * free
        self.direct_max = int(math.sqrt(0.25 * self.usable / 32))  # Keystone's direct_max_size.

    def close(self) -> None:
        self.state = None

    def observations(self) -> int:
        return int(max(5e4, (self.usable - min(BASE_BYTES, 0.4 * self.usable)) / BYTES_PER_OBS))

    def photos(self) -> int:
        return max(50, self.observations() // S.OBS_PER_PHOTO)

    def _options(self, opts) -> Options:
        return Options(**{**vars(opts), "eta": self.eta, "cg_max_iterations": self.cg_max_iterations},
                       direct_max=0 if self.solver == "iterative" else self.direct_max)

    def peak_gb(self) -> float:
        return 0.0

    def build(self, scene: dict, opts) -> Tracks:
        """Keystone's SceneState of ``scene`` as a Tracks over the shared SceneState."""
        if self.stopped():
            raise S.Stopped("stopped")
        params = np.asarray(scene["params"], np.float64)
        model = scene.get("model", "OPENCV")
        if model != FISHEYE:
            model = {8: "OPENCV", 12: "FULL_OPENCV"}[params.shape[1]]
        poses = np.asarray(scene["poses"], np.float64)
        rotations = np.transpose(poses[:, :3, :3], (0, 2, 1))
        translations = -np.einsum("nij,nj->ni", rotations, poses[:, :3, 3])
        groups = np.asarray(scene["groups"]).reshape(-1)
        if self.state is None:
            self.state = SceneState(self.device, model, params, groups, rotations, translations, np.zeros((0, 3)),
                                    np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)), commands=self.commands,
                                    kernels=self.kernels)
        else:
            self.state.reset(model, params, groups, rotations, translations)
        keypoints = scene["keypoints"]
        offsets = np.concatenate([[0], np.cumsum([len(k) for k in keypoints])])
        verified = scene["verified"]
        pair_images = np.array([(i, j) for i, j, _ in verified], np.int64).reshape(-1, 2)
        matches = np.concatenate([m + offsets[[i, j]] for i, j, m in verified]) if verified \
            else np.zeros((0, 2), np.int64)
        match_pair = np.repeat(np.arange(len(verified)), [len(m) for *_, m in verified])
        tracks = Tracks(self.state, keypoints, matches, match_pair, pair_images, scene["sizes"],
                        faces=scene["faces"])
        configure(tracks, self._options(opts))
        return tracks

    def error_of(self, tracks: Tracks) -> float:
        keypoints, points, _ = tracks.observations()
        if not len(keypoints):
            return math.inf
        xyz = tracks.read()[1]
        return float(np.sqrt(squared_errors(tracks, keypoints, xyz[points])).mean())

    def adjust(self, sv: S.Survey, photos, rot, pos, params, stages, share: float, lens: bool = True,
               priors: dict[int, tuple[float, float]] | None = None, gps=None):
        photos = np.asarray(photos)
        used, cams = np.unique(sv.cameras[photos], return_inverse=True)
        focal_prior = [(row, *priors[int(c)]) for row, c in enumerate(used) if priors and int(c) in priors]
        cams = cams.reshape(-1)
        chosen = sv.choose(photos, share)
        r, p, k = rot[photos], pos[photos], params[used].copy()
        for row, f0, sigma in focal_prior:
            if sigma <= S.HELD_SIGMA:  # Held: it starts there too.
                k[row, :2] = f0
        for opts, centre in stages:
            # As the bundle chooses: camera parameters past direct_max take conjugate gradients.
            size = 6 * len(photos) + k.size
            iterative = self.solver == "iterative" or size > min(self.direct_max, MAX_DENSE)
            self.solved_by = "conjugate gradients" if iterative else "dense Cholesky"
            fisheye = sv.model == FISHEYE
            if centre and lens and k.shape[1] == 8 and not fisheye:
                k = np.hstack([k, np.zeros((len(k), 4))])
            tracks = self.build(sv.scene(photos, chosen, r, p, k, cams), opts)
            lens = lens and not sv.cubes[used].all()  # Panoramas have no lens to refine.
            # A fisheye's k3 and k4, as FULL_OPENCV's further terms, only with enough photos to tell them.
            limit = (S.FISHEYE_TERMS if centre else S.FISHEYE_TERMS - 2) if fisheye else S.RATIONAL_TERMS
            if not refine(tracks, lens, lens and centre, lens, self._options(opts), limit,
                          focal_prior if lens else (), None if gps is None else (gps[0][photos], gps[1])):
                raise RuntimeError("no points left after the adjustment")
            s = tracks.state
            r, k = s.rotations.copy(), s.params.copy()
            p = -np.einsum("nji,nj->ni", s.rotations, s.translations)
            if not all(np.isfinite(v).all() for v in (r, p, k)) or bogus_images(tracks).any():
                raise RuntimeError("the adjustment diverged")
            size = sv.sizes[photos][np.unique(cams, return_index=True)[1]][:, ::-1]
            if (np.abs(k[:, 2:4] / size - 0.5) > S.MAX_CENTRE_SHIFT).any():
                raise RuntimeError("the lens came out unrealistic")
        point_of = tracks.read_point_of()
        seen = np.bincount(tracks.image_of[point_of >= 0], minlength=len(photos))
        return r, p, k, used, seen, self.error_of(tracks)

    def dense_points(self, sv: S.Survey, photos, rot, pos, params, cams):
        parts = max(1, math.ceil(sv.observations(photos) / min(1_200_000, self.observations())))
        slot = np.minimum((sv.dice * parts).astype(int), parts - 1)
        xyz, at, errors, weights = [], [], [], []
        for k in range(parts):
            tracks = self.build(sv.scene(photos, (slot == k) & (sv.length >= 3), rot, pos, params, cams), S.FINE)
            tracks.triangulate_images(np.ones(len(photos), bool))
            tracks.complete_tracks()
            tracks.merge_tracks()
            tracks.filter_points()
            tracks.kill_short(3)
            tracks.compact()
            keypoints, _, ptr = tracks.observations()
            if len(keypoints):
                errors.append(self.error_of(tracks))
                weights.append(len(keypoints))
                xyz.append(tracks.read()[1])
                at.append(sv.kept[keypoints[ptr[:-1]]])
        if not xyz:
            raise RuntimeError("no points left after the adjustment")
        return np.concatenate(xyz), np.concatenate(at), float(np.average(errors, weights=weights)), sum(weights)


def run(job: dict, gpu: Gpu, say: Callable[[str], None] = S.say,
        stopped: Callable[[], bool] = lambda: False) -> list[dict]:
    """The models of the job's photo groups, the biggest first."""
    try:
        sv = S.Survey(job)
    except SystemExit as error:
        raise RuntimeError(str(error)) from None
    adjuster = SlangAdjuster(gpu, float(job.get("memory_gb", 0.0)), stopped, job.get("solver", "direct"),
                             int(job.get("cg_precision", 1)))
    try:
        models = []
        for group, rest in posed_groups(sv):
            model = S.run_group(sv, group, adjuster, job, say)
            models.append(place_rest(sv, model, rest, adjuster, job, say) if len(rest) else model)
        return models
    finally:
        adjuster.close()


def posed_groups(sv: S.Survey) -> list[tuple[np.ndarray, np.ndarray]]:
    """(photos, rest) of each group: the photos with a pose that their pairs join (sv.groups when all
    have one), and the photos without that link to it most."""
    from scipy.sparse.csgraph import connected_components
    posed = np.isfinite(sv.rot).all((1, 2)) & np.isfinite(sv.pos).all(1)
    if posed.all():
        return [(g, np.zeros(0, int)) for g in sv.groups]
    have = np.flatnonzero(posed)
    count, label = connected_components(sv.links[have][:, have], directed=False)
    groups = sorted((g for g in (have[label == c] for c in range(count)) if len(g) >= S.MIN_PHOTOS),
                    key=len, reverse=True)
    rest = [[] for _ in groups]
    for p in np.flatnonzero(~posed):
        row = sv.links.getrow(p).toarray().ravel()
        weight = [row[g].sum() for g in groups]
        if weight and max(weight) > 0:
            rest[int(np.argmax(weight))].append(p)
    return [(g, np.array(r, int)) for g, r in zip(groups, rest)]


UNDO_ERROR = 1.5  # times the error before: an adjustment with the new photos that fits worse is undone


def place_rest(sv: S.Survey, model: dict, rest: np.ndarray, adjuster, job: dict, say) -> dict:
    """``model`` with the photos of ``rest`` (no pose from the start) placed by PnP against its points
    (:mod:`engine.sfm.register`), a round of them at a time. Between rounds the points are only
    triangulated again with the new photos (no adjustment), and a round is undone if they then fit
    worse; one adjustment of all of them at the end, undone as a whole if it fits worse. A photo is
    tried in at most register.TRIES rounds."""
    from engine.sfm import register
    a = model["adjusted"]
    used = set(np.asarray(a["used"]).tolist())
    full = np.array(a["params"], float)
    for c in set(np.unique(sv.cameras).tolist()) - used:
        full[c, :sv.params.shape[1]] = sv.params[c, :full.shape[1]]
    sv.rot[a["photos"]], sv.pos[a["photos"]] = a["rot"][a["photos"]], a["pos"][a["photos"]]
    xyz, at = model["points"], a["at"]
    todo, tries, why, batches = [int(p) for p in rest], dict.fromkeys(rest.tolist(), 0), {}, []
    photos = np.asarray(a["photos"])
    for _ in range(register.TRIES):
        points = register.points_of_tracks(len(sv.length), sv.track, xyz, at)
        found, why_now = register.place(sv, todo, points, lambda p: full[sv.cameras[p]])
        why.update(why_now)
        if not found:
            break
        batch = np.array(sorted(found))
        for p in batch:
            why.pop(int(p), None)
            sv.rot[p], sv.pos[p] = found[p].rotation, found[p].centre
        more = np.concatenate([photos, batch])
        which, cams = np.unique(sv.cameras[more], return_inverse=True)
        try:
            new = adjuster.dense_points(sv, more, sv.rot[more], sv.pos[more], full[which], cams.reshape(-1))
        except RuntimeError as e:
            if isinstance(e, (NotImplementedError, S.Stopped)):
                raise
            new = None
        if new is not None and new[2] <= UNDO_ERROR * model["error"]:
            say(f"{len(batch):,} photo{'s' if len(batch) != 1 else ''} placed from the points they see "
                f"({min(f.ratio for f in found.values()):.2f} of their points or more agree): {new[2]:.2f} px with them")
            xyz, at = new[0], new[1]
            photos = more
            batches.append(batch)
            todo = [p for p in todo if p not in set(batch.tolist())]
        else:
            if new is not None:
                say(f"{len(batch):,} photo{'s' if len(batch) != 1 else ''} placed from the points they see undone: "
                    f"{new[2]:.2f} px with them "
                    f"against {model['error']:.2f} px without")
            for p in batch:
                tries[int(p)] += 1
                why[int(p)] = "undone"
                sv.rot[p], sv.pos[p] = np.nan, np.nan
            todo = [p for p in todo if tries[p] < register.TRIES]
        if not todo:
            break
    placed = 0
    if batches:
        added = np.concatenate(batches)
        say(f"adjusting again with the {len(added):,} photo{'s' if len(added) != 1 else ''} placed from the points "
            "they see")
        try:
            bigger = S.run_group(sv, photos, adjuster, job, say)
        except RuntimeError as e:
            if isinstance(e, (NotImplementedError, S.Stopped)):
                raise
            bigger = None
            say(f"the photos do not adjust with them ({e})")
        if bigger is not None and bigger["error"] <= UNDO_ERROR * model["error"]:
            kept = set(bigger["adjusted"]["photos"].tolist())
            placed = sum(int(p) in kept for p in added)
            model = bigger
        else:
            if bigger is not None:
                say(f"undone: {bigger['error']:.2f} px with them against {model['error']:.2f} px without")
            for p in added:
                why[int(p)] = "undone"
                sv.rot[p], sv.pos[p] = np.nan, np.nan
            todo += [int(p) for p in added]
    say(register.summary(placed, len(rest), {p: r for p, r in why.items() if p in set(todo) or r == "undone"}))
    return model
