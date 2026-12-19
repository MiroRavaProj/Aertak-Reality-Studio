# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The viewer's "In this photo's colours" (#75): looking through a training photo, the model as that photo
saw it, through the ISP training fitted to it (exposure, colour and tone). Off, the default, shows the
model's own canonical colours.

The parameters come from the model's ``appearance.json``: in the folder of the training run it came from,
or else beside its model file. It is read once and again only when the file changes."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import slangpy as spy

from engine.backend.compute.gpu import CommandRecorder
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.passes import ComputePass
from engine.common import isp
from engine.frontend.appearance import FILE, beside_model, photo_params, read_appearance

LABEL = "In this photo's colours"
TOOLTIP = ("The model with the exposure, colour and tone that training fitted to this photo.\n"
           "Off: the model's own canonical colours, the same from every photo.")
NO_RECORD = "This model was trained before photo colours were kept, or with them off"
NOT_TRAINED = "This photo was not used in training"
TRAINING = "Photo colours are kept when the training finishes"
RECHECK_S = 1.0  # Seconds between looks at whether the record's file changed.


def record_path(run_dir: str, model_path: str) -> Path | None:
    """Where the record of the model on screen is: in its training run's folder when it came from one (the
    model is that run's, whatever lies beside an older file of the project), else beside its model file."""
    if run_dir:
        return Path(run_dir) / FILE
    if model_path:
        return beside_model(Path(model_path))
    return None


@dataclass(frozen=True)
class Look:
    """One photo's ISP for the viewer: its 12 parameters and colour model, or None and why not."""

    params: np.ndarray | None = None
    colour: str = isp.CHROMA_MODEL
    why: str = ""

    @property
    def key(self) -> tuple | None:
        """What the image on screen depends on: a change renders it again."""
        return None if self.params is None else (self.colour, self.params.tobytes())


class PhotoColours:
    """The user's choice and the record of the model on screen, read lazily."""

    def __init__(self, clock=time.monotonic) -> None:
        self.on = False
        self._clock = clock
        self._path: Path | None = None
        self._stamp: int | None = None
        self._checked = -float("inf")
        self._record: dict | None = None
        self._rows: dict[str, int] = {}

    def record(self, path: Path | None) -> dict | None:
        """The record at ``path``; its file is looked at once a second at most, and read when it changed."""
        now = self._clock()
        if path == self._path and now - self._checked < RECHECK_S:
            return self._record
        self._checked = now
        try:
            stamp = path.stat().st_mtime_ns if path is not None else None
        except OSError:
            stamp = None
        if path != self._path or stamp != self._stamp:
            self._path, self._stamp = path, stamp
            self._record = read_appearance(path) if stamp is not None else None
            photos = self._record["photos"] if self._record is not None else []
            self._rows = {p["name"]: i for i, p in reversed(list(enumerate(photos)))
                          if isinstance(p, dict) and "name" in p}
        return self._record

    def look(self, name: str, *, run_dir: str = "", model_path: str = "", training: bool = False) -> Look:
        """Photo ``name``'s ISP from the record of the model on screen, or why there is none."""
        if training:
            return Look(why=TRAINING)
        record = self.record(record_path(run_dir, model_path))
        if record is None:
            return Look(why=NO_RECORD)
        row = self._rows.get(name)
        params = None if row is None else photo_params({"photos": [record["photos"][row]]}, name)
        if params is None:
            return Look(why=NOT_TRAINED)
        return Look(params, str(record.get("colour", isp.CHROMA_MODEL)))


class PhotoColoursPass(ComputePass):
    """Applies one photo's ISP to the rendered image in place (the training's own ``ppispApply``)."""

    KERNELS = {"apply": ("losses/ppisp.slang", "ppispApply")}

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary) -> None:
        super().__init__(commands, kernels)
        self._params = kernels.device.create_buffer(
            size=isp.PARAMS * 4, usage=spy.BufferUsage.shader_resource | spy.BufferUsage.copy_destination,
            label="photo_colours")

    def record(self, image: spy.Texture, size: tuple[int, int], look: Look) -> None:
        """Into the active batch (or on its own): the first ``size`` pixels of ``image``, clamped to [0, 1]."""
        values = np.ascontiguousarray(look.params, np.float32).reshape(isp.PARAMS)
        batch = self.commands.batch
        if batch is not None:
            batch.encoder.upload_buffer_data(self._params, 0, values)
        else:
            self._params.copy_from_numpy(values)
        width, height = max(1, int(size[0])), max(1, int(size[1]))
        self._dispatch(self._k.apply, "photo_colours", thread_count=[width, height, 1],
                       image=image, params=self._params, frame_dim=spy.uint2(width, height),
                       colour_model=1 if look.colour == isp.CHROMA_MODEL else 0)
