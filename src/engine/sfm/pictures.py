# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Training pictures on the GPU (``shaders/sfm/pictures.slang``) while threads read and write the files
(#53): the photo's lens removed at its own resolution with OpenCV's cubic weights, then OpenCV's area
filter to the training size, as :func:`engine.sfm.undistort.training_picture` does on the CPU. Only
the small picture comes back from the card."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import slangpy as spy

from engine.backend.compute.passes import ComputePass
from engine.sfm.state import _Buffer

_SHADER = "sfm/pictures.slang"


def cubic_weights() -> np.ndarray:
    """OpenCV's cubic weights (A = -0.75) of the 32 steps of a pixel (32, 4), in its float arithmetic."""
    a, one = np.float32(-0.75), np.float32(1.0)
    x = np.arange(32, dtype=np.float32) * np.float32(1.0 / 32)
    w0 = ((a * (x + one) - np.float32(5) * a) * (x + one) + np.float32(8) * a) * (x + one) - np.float32(4) * a
    w1 = ((a + np.float32(2)) * x - (a + np.float32(3))) * x * x + one
    w2 = ((a + np.float32(2)) * (one - x) - (a + np.float32(3))) * (one - x) * (one - x) + one
    return np.stack([w0, w1, w2, one - w0 - w1 - w2], 1).astype(np.float32)


def area_spans(source: int, target: int) -> tuple[list[tuple[int, int, int]], list[float]]:
    """OpenCV's INTER_AREA along one axis: for each target pixel (first source pixel, how many, where
    its weights start), and the weights."""
    scale = 1.0 / (target / source)
    spans, weights = [], []
    for d in range(target):
        low = d * scale
        high = low + scale
        cell = min(scale, source - low)
        first, last = math.ceil(low), math.floor(high)
        last = min(last, source - 1)
        first = min(first, last)
        mine = []
        if first - low > 1e-3:
            mine.append((first - 1, (first - low) / cell))
        mine += [(s, 1.0 / cell) for s in range(first, last)]
        if high - last > 1e-3:
            mine.append((last, min(min(high - last, 1.0), cell) / cell))
        spans.append((mine[0][0], len(mine), len(weights)))
        weights += [w for _, w in mine]
    return spans, weights


class GpuPictures(ComputePass):
    """The training pictures of one camera after another on the GPU."""

    KERNELS = {"remap": (_SHADER, "remapCubic"), "area": (_SHADER, "reduceArea")}

    def __init__(self, gpu) -> None:
        super().__init__(gpu.commands, gpu.kernels)
        self.runtime = gpu.commands.runtime
        device = self.runtime.device
        self.b = {name: _Buffer(device, "uint") for name in ("photo", "where", "step", "full", "picture")}
        self.b["cubic"] = _Buffer(device, "float")
        self.b["weights"] = _Buffer(device, "float")
        self.b["spans"] = _Buffer(device, "uint")
        self.b["cubic"].write(cubic_weights().reshape(-1))
        self._stage = None

    def camera(self, photo: tuple[int, int], table: tuple[np.ndarray, np.ndarray] | None,
               size: tuple[int, int]) -> None:
        """The pictures to come: photos of ``photo`` pixels (width, height), remapped by ``table``
        (OpenCV's CV_16SC2 and CV_16UC1 maps) when there is one, reduced to ``size``."""
        self.photo, self.size = tuple(photo), tuple(size)
        self.full = self.photo
        if table is not None:
            where, step = table
            self.full = (where.shape[1], where.shape[0])
            self.b["where"].write(np.ascontiguousarray(where).view(np.uint32).reshape(-1))
            self.b["step"].write(step.astype(np.uint32).reshape(-1))
        self.remapped = table is not None
        sx, wx = area_spans(self.full[0], self.size[0])
        sy, wy = area_spans(self.full[1], self.size[1])
        self.b["spans"].write(np.array([(f, n, o) for f, n, o in sx] + [(f, n, o + len(wx)) for f, n, o in sy],
                                       np.uint32).reshape(-1))
        self.b["weights"].write(np.array(wx + wy, np.float32))

    def picture(self, photo: np.ndarray) -> np.ndarray:
        """One photo (height, width, 3) of the camera's size: its picture (height, width, 4), BGRX."""
        if photo.shape[1::-1] != self.photo or photo.shape[2] != 3:
            raise ValueError(f"a photo of {photo.shape[1::-1]} for a camera of {self.photo}")
        b = self.b
        data = np.ascontiguousarray(photo).reshape(-1)
        b["photo"].ensure(len(data) // 4 + 2).copy_from_numpy(data)
        b["picture"].ensure(self.size[0] * self.size[1])
        with self.commands.recording("sfm_pictures"):
            source, bytes_ = b["photo"], 3
            if self.remapped:
                b["full"].ensure(self.full[0] * self.full[1])
                self.commands.dispatch(self._k.remap, "sfm_pictures", thread_count=[*self.full, 1],
                                       photo=b["photo"].storage, where=b["where"].storage, step=b["step"].storage,
                                       cubic=b["cubic"].storage, target=b["full"].storage,
                                       **{"from": self.photo, "to": self.full})
                source, bytes_ = b["full"], 4
            self.commands.dispatch(self._k.area, "sfm_pictures", thread_count=[*self.size, 1],
                                   source=source.storage, spans=b["spans"].storage, weights=b["weights"].storage,
                                   target=b["picture"].storage, bytes=bytes_, **{"from": self.full, "to": self.size})
        size = 4 * self.size[0] * self.size[1]
        if self._stage is None or self._stage.size != size:
            self._stage = self.runtime.device.create_buffer(
                size=size, memory_type=spy.MemoryType.read_back, usage=spy.BufferUsage.copy_destination)
        batch = self.runtime.command_batch("sfm_pictures")
        batch.encoder.copy_buffer(self._stage, 0, b["picture"].storage, 0, size)
        self.runtime.wait_for_submit(self.runtime.submit(batch))
        return self._stage.to_numpy().view(np.uint8).reshape(self.size[1], self.size[0], 4)


def make_on_gpu(pictures: GpuPictures, photo: tuple[int, int], table, size: tuple[int, int],
                files: dict[str, Path], read: Callable[[Path], np.ndarray],
                store: Callable[[str, np.ndarray], None], done: Callable[[], None],
                stopped: Callable[[], bool], threads: int) -> None:
    """One camera's pictures: ``threads`` read the photos ahead, the GPU makes one picture at a time,
    as many threads store them (``store`` gets the name and the BGR picture)."""
    pictures.camera(photo, table, size)

    def stored(name: str, words: np.ndarray) -> None:
        store(name, cv2.cvtColor(words, cv2.COLOR_BGRA2BGR))

    items = list(files.items())
    ahead = iter(items)
    with ThreadPoolExecutor(threads) as readers, ThreadPoolExecutor(threads) as writers:
        reading, writing = [], []
        for name, _ in items:
            if stopped():
                raise RuntimeError("stopped")
            reading += [readers.submit(read, path) for _, path in islice(ahead, threads - len(reading))]
            words = pictures.picture(reading.pop(0).result())
            writing.append(writers.submit(stored, name, words))
            while writing and (len(writing) > threads or writing[0].done()):
                writing.pop(0).result()
                done()
        for result in writing:
            result.result()
            done()
