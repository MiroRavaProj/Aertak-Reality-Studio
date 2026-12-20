# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Compute-kernel compilation shared by the GPU components."""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace

import slangpy as spy

from engine.backend.compute.device import SHADERS_DIR, derived_session

# name -> (shader path relative to shaders/, entry point)
KernelSpecs = Mapping[str, tuple[str, str]]
# Added to a lens kind: its kernels evaluate splats along each pixel's ray (camera_data.LENS_RAYS).
RAY_LENS_FLAG = 16


class KernelLibrary:
    """Compiles each (shader, entry point) pair once, in one Slang session (the device's by default)."""

    def __init__(self, device: spy.Device, session: spy.SlangSession | None = None) -> None:
        self.device = device
        self.session = device.slang_session if session is None else session
        self._kernels: dict[tuple[str, str], spy.ComputeKernel] = {}
        self._lens: dict[int, KernelLibrary] = {}

    def kernel(self, path: str, entry: str) -> spy.ComputeKernel:
        key = (path, entry)
        if key not in self._kernels:
            program = self.session.load_program(str(SHADERS_DIR / path), [entry])
            self._kernels[key] = self.device.create_compute_kernel(program)
        return self._kernels[key]

    def lens(self, kind: int = 1) -> KernelLibrary:
        """The same kernels built for a camera's lens: kind 1 OpenCV (#54), 2 fisheye (#55), plus
        RAY_LENS_FLAG for ray-evaluated splats (#55 phase 3). Their own session, made the first time; every
        pinhole kernel stays as it is."""
        if kind not in self._lens:
            defines = dict({1: {"TRAIN_LENS_OPENCV": "1"}, 2: {"TRAIN_LENS_FISHEYE": "1"}}[kind & ~RAY_LENS_FLAG])
            if kind & RAY_LENS_FLAG:
                defines["RAY_SPLATS"] = "1"
            self._lens[kind] = KernelLibrary(self.device, derived_session(self.device, self.session, defines))
        return self._lens[kind]

    def load(self, specs: KernelSpecs) -> SimpleNamespace:
        return SimpleNamespace(**{name: self.kernel(path, entry)
                                  for name, (path, entry) in specs.items()})
