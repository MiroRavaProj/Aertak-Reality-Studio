# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""SIFT features on the GPU (``shaders/sfm/sift.slang``) with COLMAP's settings: the image
doubled (first octave -1), three levels an octave, peak threshold 0.02 / 3, edge threshold 10,
two orientations, L1-root descriptors as bytes. Like SiftGPU under COLMAP, whole levels are kept
from the coarsest down until ``max_features`` is reached; above ``hard_max`` the largest ones
stay. With ``exact``, as COLMAP's max_num_features, exactly ``max_features`` stay (fewer only where
the photo has fewer outside its sky): those of largest scale, equal scales by place and angle. The
GPU decides which levels or scales to describe, so a photo is one submission and one wait.
Keypoints are COLMAP's (x, y, a11, a12, a21, a22), the image's corner at (0, 0); descriptors
match SiftGPU's for the same keypoint."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import slangpy as spy

from engine.backend.compute.gpu import CommandRecorder
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.passes import ComputePass
from engine.data.sky import at_points
from engine.sfm.state import _USAGE, _Buffer

_SHADER = "sfm/sift.slang"
S = 3
LEVELS = S + 3
SIGMA0 = 1.6
MIN_OCTAVE_SIZE = 16
CAPACITY = 1 << 18
HISTOGRAM = 16 * 16
SHARED_KEYPOINTS = 4  # Described by a group of 64 threads, 16 each.
FINE_BINS = 1024  # The shader's bins of log2 of a keypoint's scale.
RAW = 1 << 14  # Descriptors there is room for before a photo with more needs more.
GUESS = 4096  # Keypoints read back with the counters before the first photo tells how many to expect.
_ARGS = _USAGE | spy.BufferUsage.indirect_argument


class SiftKernels(ComputePass):
    KERNELS = {name: (_SHADER, name) for name in ("upsample", "blur", "downsample", "detect",
                                                     "launchOrient", "orient", "cut", "choose", "launchDescribe",
                                                     "describeCooperative", "reorder")}


@dataclass
class Features:
    """Keypoints (n, 6) on the host; descriptors (n x 128 bytes) in a GPU buffer, None when n = 0,
    and their bytes on the host where the extraction read them back anyway."""
    keypoints: np.ndarray
    descriptors: spy.Buffer | None
    host: np.ndarray | None = None
    pending: tuple | None = None  # (host-readable copy of the descriptors, wait for it)

    def read_descriptors(self) -> np.ndarray:
        if self.descriptors is None:
            return np.zeros((0, 128), np.uint8)
        if self.pending is not None:
            copy, wait = self.pending
            wait()
            self.host = copy.to_numpy().view(np.uint8)[:128 * len(self.keypoints)].reshape(-1, 128)
            self.pending = None
        if self.host is not None:
            return self.host
        return self.descriptors.to_numpy().view(np.uint8)[:128 * len(self.keypoints)].reshape(-1, 128)


@dataclass
class SiftOptions:
    max_features: int = 6000
    hard_max: int = 9000
    peak_threshold: float = 0.02 / S
    edge_threshold: float = 10.0
    exact: bool = False


class Sift:
    """Features of one image at a time on ``commands``' device, reusing its buffers."""

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, options: SiftOptions | None = None):
        self.commands, self.options = commands, options or SiftOptions()
        self.device = commands.runtime.device
        self.k = SiftKernels(commands, kernels)._k
        self.b = {name: _Buffer(self.device, dtype, commands.runtime) for name, dtype in (
            ("image", "float"), ("tmp", "float"), ("pyramid", "float"), ("keypoints", "float4"),
            ("levels", "uint"), ("oriented", "float2"), ("counters", "uint"), ("octaves", "uint4"),
            ("histogram", "uint"), ("chosen", "uint"), ("placed", "float4"), ("placed_level", "uint"),
            ("raw", "uint"), ("order", "uint"), ("fine", "uint"), ("cuts", "uint"), ("sky", "uint"))}
        self.args = spy.Tensor.empty(device=self.device, dtype="uint", shape=(9,), usage=_ARGS)
        self._ahead: np.ndarray | None = None  # The image whose pyramid is queued.
        self._plan: tuple = ((), None)

    def _octaves(self, width: int, height: int) -> list[tuple[int, int, int]]:
        out, offset, w, h = [], 0, 2 * width, 2 * height
        while min(w, h) >= MIN_OCTAVE_SIZE:
            out.append((offset, w, h))
            offset += LEVELS * w * h
            w, h = w // 2, h // 2
        return out

    def extract(self, gray: np.ndarray, sky: np.ndarray | None = None, next: np.ndarray | None = None) -> Features:
        """The features of a float image in [0, 1], without those in its ``sky`` (see
        :mod:`engine.data.sky`); their descriptors stay on the GPU. ``next``: the image of the following
        call, whose upload and pyramid are queued behind this one's descriptors and run while the host
        reads this one's results."""
        height, width = gray.shape
        o, b, k = self.options, self.b, self.k
        queued = self._ahead is gray
        self._ahead = None
        b["counters"].write(np.zeros(4, np.uint32))
        b["histogram"].write(np.zeros(HISTOGRAM, np.uint32))
        b["fine"].write(np.zeros(FINE_BINS, np.uint32))
        b["cuts"].ensure(2)
        for name, count in (("keypoints", CAPACITY), ("levels", CAPACITY), ("oriented", 2 * CAPACITY),
                            ("chosen", 2 * CAPACITY), ("placed", 2 * CAPACITY), ("placed_level", 2 * CAPACITY)):
            b[name].ensure(count)
        room = max(RAW, b["raw"].buffer.shape[0] // 32 if b["raw"].buffer is not None else 0)
        b["raw"].ensure(32 * room)
        cells = (0, 0)
        if o.exact and sky is not None:  # Left out before the count; else after it, as SiftGPU's count is.
            cells = (sky.shape[1], sky.shape[0])
            b["sky"].write((np.asarray(sky) > 0).astype(np.uint32).ravel())
            sky = None
        else:
            b["sky"].ensure(1)
        with self.commands.recording("sfm_sift"):
            self.commands.batch.encoder.global_barrier()  # After a pyramid queued last call.
            if not queued:
                self._pyramid(gray)
            octaves, pyramid = self._plan
            for index, (base, w, h) in enumerate(octaves):
                self.commands.dispatch(k.detect, "sfm_sift", thread_count=[w, h, 1], pyramid=pyramid,
                                       keypoints=b["keypoints"].storage, levels=b["levels"].storage,
                                       counters=b["counters"].storage, base=base, w=w, h=h, octave=index,
                                       threshold=float(o.peak_threshold), edge=float(o.edge_threshold),
                                       capacity=CAPACITY)
            self.commands.dispatch(k.launchOrient, "sfm_sift", thread_count=[1, 1, 1],
                                   counters=b["counters"].storage, args=self.args.storage, capacity=CAPACITY)
            self.commands.dispatch_indirect(k.orient, "sfm_sift", self.args, 0, pyramid=pyramid,
                                            keypoints=b["keypoints"].storage, levels=b["levels"].storage,
                                            octaves=b["octaves"].storage, oriented=b["oriented"].storage,
                                            counters=b["counters"].storage, histogram=b["histogram"].storage,
                                            fine=b["fine"].storage, sky=b["sky"].storage, cells=spy.math.uint2(*cells),
                                            w=width, h=height, capacity=CAPACITY, oriented_capacity=2 * CAPACITY)
            self.commands.dispatch(k.cut, "sfm_sift", thread_count=[1, 1, 1], counters=b["counters"].storage,
                                   histogram=b["histogram"].storage, fine=b["fine"].storage, cuts=b["cuts"].storage,
                                   args=self.args.storage, max_features=int(o.max_features), exact=int(o.exact),
                                   oriented_capacity=2 * CAPACITY)
            self.commands.dispatch_indirect(k.choose, "sfm_sift", self.args, 12, keypoints=b["keypoints"].storage,
                                            levels=b["levels"].storage, oriented=b["oriented"].storage,
                                            counters=b["counters"].storage, chosen=b["chosen"].storage,
                                            placed=b["placed"].storage, placed_level=b["placed_level"].storage,
                                            cuts=b["cuts"].storage, exact=int(o.exact), oriented_capacity=2 * CAPACITY)
            self.commands.dispatch(k.launchDescribe, "sfm_sift", thread_count=[1, 1, 1],
                                   counters=b["counters"].storage, args=self.args.storage, capacity=room)
            self.commands.dispatch_indirect(k.describeCooperative, "sfm_sift", self.args, 24,
                                            **self._describing(pyramid, room))
            stage, guess = self._stage_keypoints()
        mine = self.commands.last_submit_id
        if next is not None:
            self._queue(next)
        self.commands.runtime.wait_for_submit(mine)
        counters, placed, level = self._read_stage(stage, guess)
        count = int(counters[2])
        self._guess = min(2 * CAPACITY, max(GUESS, -(-int(1.25 * count) // 1024) * 1024))
        if room >= count > guess:  # More than the last photo's: the rest read apart.
            placed = b["placed"].read(np.float32, 4 * count).reshape(count, 4)
            level = b["placed_level"].read(np.uint32, count)
        if not count:
            return Features(np.zeros((0, 6), np.float32), None)
        if count > room:  # More than there was room for: all of them again, with room for them.
            b["raw"].ensure(32 * count)
            groups = -(-count // SHARED_KEYPOINTS)
            ahead = self._ahead
            with self.commands.recording("sfm_sift"):
                self.commands.batch.encoder.global_barrier()
                if ahead is not None:  # The next image's pyramid took this one's place: made again.
                    self._pyramid(gray)
                    pyramid = self._plan[1]
                self.commands.dispatch(k.describeCooperative, "sfm_sift",
                                       thread_count=[64 * min(groups, 65535), -(-groups // 65535), 1],
                                       **self._describing(pyramid, count))
            self._wait()
            placed = b["placed"].read(np.float32, 4 * count).reshape(count, 4)
            level = b["placed_level"].read(np.uint32, count)
            if ahead is not None:
                self._queue(ahead)
        placed, level = placed[:count], level[:count].astype(np.int64)
        if o.exact:
            top = np.lexsort((placed[:, 3], placed[:, 0], placed[:, 1], -placed[:, 2]))[:o.max_features]
            order = top[np.lexsort((placed[top, 3], placed[top, 0], placed[top, 1], -level[top]))]
        else:
            order = np.lexsort((placed[:, 3], placed[:, 0], placed[:, 1], -level))
        if sky is not None:
            order = order[~at_points(sky, placed[order, 0], placed[order, 1], width, height)]
            if not len(order):
                return Features(np.zeros((0, 6), np.float32), None)
        if not o.exact and len(order) > o.hard_max:
            largest = np.argsort(-placed[order, 2], kind="stable")[:o.hard_max]
            order = order[np.sort(largest)]
        n = len(order)
        b["order"].write(order.astype(np.uint32))
        descriptors = self.device.create_buffer(size=128 * n, usage=_USAGE)
        copy = self.device.create_buffer(size=128 * n, usage=spy.BufferUsage.copy_destination,
                                         memory_type=spy.MemoryType.read_back)
        with self.commands.recording("sfm_sift"):
            self.commands.dispatch(k.reorder, "sfm_sift", thread_count=[32 * n, 1, 1], descriptors=b["raw"].storage,
                                   order=b["order"].storage, out=descriptors, count=n)
            self.commands.batch.encoder.copy_buffer(copy, 0, descriptors, 0, 128 * n)
        done, runtime = self.commands.last_submit_id, self.commands.runtime
        x, y, sigma = placed[order, 0], placed[order, 1], placed[order, 2]
        angle = -placed[order, 3]  # Counter-clockwise with y up, as SiftGPU's.
        c, s = sigma * np.cos(angle), sigma * np.sin(angle)
        # The bytes for the database: read by whoever stores them, while this thread goes on.
        return Features(np.stack([x, y, c, -s, s, c], 1).astype(np.float32), descriptors,
                        pending=(copy, lambda: runtime.wait_for_submit(done)))

    def _stage_keypoints(self) -> tuple[spy.Buffer, int]:
        """Records copies of the counters and of the first placed keypoints and their levels, as many
        as the last photo had and a quarter more, into one host-readable buffer: read once after the
        one wait (reading back is slow, so no more than that)."""
        guess = getattr(self, "_guess", GUESS)
        size = 16 + 20 * guess
        stage = getattr(self, "_stage", None)
        if stage is None or stage.size < size:
            stage = self._stage = self.device.create_buffer(size=size, usage=spy.BufferUsage.copy_destination,
                                                            memory_type=spy.MemoryType.read_back)
        b, encoder = self.b, self.commands.batch.encoder
        offset = 0
        for name, nbytes in (("counters", 16), ("placed", 16 * guess), ("placed_level", 4 * guess)):
            encoder.copy_buffer(stage, offset, b[name].storage, 0, nbytes)
            offset += nbytes
        return stage, guess

    @staticmethod
    def _read_stage(stage: spy.Buffer, guess: int):
        """(counters, placed (guess, 4), levels) from ``_stage_keypoints``' buffer."""
        data = stage.to_numpy().view(np.uint8)
        ends = np.cumsum([0, 16, 16 * guess, 4 * guess])
        counters, placed, level = (data[a:e] for a, e in zip(ends[:-1], ends[1:]))
        return counters.view(np.uint32), placed.view(np.float32).reshape(guess, 4), level.view(np.uint32)

    def _queue(self, gray: np.ndarray) -> None:
        """Submit ``gray``'s upload and pyramid now, behind the work already queued."""
        with self.commands.recording("sfm_sift"):
            self.commands.batch.encoder.global_barrier()  # The last image's descriptors read the pyramid.
            self._pyramid(gray)
        self._ahead = gray

    def _pyramid(self, gray: np.ndarray) -> None:
        """Records the upload of ``gray`` and its Gaussian pyramid; ``_plan``: its octaves and buffer."""
        height, width = gray.shape
        b, k = self.b, self.k
        octaves = self._octaves(width, height)
        encoder = self.commands.batch.encoder
        image = np.ascontiguousarray(gray, np.float32).ravel()
        encoder.upload_buffer_data(b["image"].ensure(len(image)), 0, image)
        table = np.array([(*x, 0) for x in octaves], np.uint32).ravel()
        encoder.upload_buffer_data(b["octaves"].ensure(len(octaves)), 0, table)
        self.middle = 4 * width * height
        tmp = b["tmp"].ensure(2 * self.middle)
        pyramid = b["pyramid"].ensure(octaves[-1][0] + LEVELS * octaves[-1][1] * octaves[-1][2])
        sigmas = SIGMA0 * 2.0 ** ((np.arange(LEVELS) - 1) / S)
        w0, h0 = octaves[0][1], octaves[0][2]
        self.commands.dispatch(k.upsample, "sfm_sift", thread_count=[w0, h0, 1], image=b["image"].storage,
                               out=tmp, w=width, h=height)
        self._blur(tmp, 0, pyramid, 0, w0, h0, float(np.sqrt(sigmas[0] ** 2 - 1.0)))
        for index, (base, w, h) in enumerate(octaves):
            if index:
                prev_base, pw, ph = octaves[index - 1]
                self.commands.dispatch(k.downsample, "sfm_sift", thread_count=[w, h, 1], pyramid=pyramid,
                                       src_base=prev_base + S * pw * ph, dst_base=base, w=pw, w2=w, h2=h)
            for level in range(1, LEVELS):
                step = float(np.sqrt(sigmas[level] ** 2 - sigmas[level - 1] ** 2))
                self._blur(pyramid, base + (level - 1) * w * h, pyramid, base + level * w * h, w, h, step)
        self._plan = (octaves, pyramid)

    def _describing(self, pyramid, room: int) -> dict:
        b = self.b
        return dict(pyramid=pyramid, keypoints=b["keypoints"].storage, levels=b["levels"].storage,
                    octaves=b["octaves"].storage, oriented=b["oriented"].storage, chosen=b["chosen"].storage,
                    descriptors=b["raw"].storage, counters=b["counters"].storage, capacity=room)

    def _blur(self, src, src_base: int, dst, dst_base: int, w: int, h: int, sigma: float) -> None:
        tmp, middle = self.b["tmp"].storage, self.middle  # The doubled image is in tmp's first half.
        self.commands.dispatch(self.k.blur, "sfm_sift", thread_count=[w, h, 1], src=src, dst=tmp, src_base=src_base,
                               dst_base=middle, w=w, h=h, sigma=sigma, vertical=0)
        self.commands.dispatch(self.k.blur, "sfm_sift", thread_count=[w, h, 1], src=tmp, dst=dst, src_base=middle,
                               dst_base=dst_base, w=w, h=h, sigma=sigma, vertical=1)

    def _wait(self) -> None:
        self.commands.runtime.wait_for_submit(self.commands.last_submit_id)
