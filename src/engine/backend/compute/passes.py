# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Base class for compute passes that declare Slang kernels and record dispatches."""

from __future__ import annotations

from collections.abc import Iterable
from types import SimpleNamespace
from typing import ClassVar

import slangpy as spy

from engine.backend.compute.gpu import CommandRecorder
from engine.backend.compute.kernels import RAY_LENS_FLAG, KernelLibrary, KernelSpecs


class ComputePass:
    """Shared kernel-loading and command-recording plumbing for compute passes.

    Subclasses declare ``KERNELS`` (base shader entry points; inherited dicts merge
    automatically along the MRO) and may pass conditional kernel groups (e.g. SH,
    culling, variant shaders) via ``extra_kernels``.
    """

    KERNELS: ClassVar[KernelSpecs] = {}
    # The kernels that project splats through the camera: compiled again for cameras that keep their
    # lens (#54), the first time one is drawn.
    LENS_KERNELS: ClassVar[frozenset[str]] = frozenset()
    # The kernels that blend splats, compiled again too for ray-evaluated splats (#55 phase 3, lens kind 3).
    RAY_KERNELS: ClassVar[frozenset[str]] = frozenset()

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        merged: dict[str, tuple[str, str]] = {}
        for base in reversed(cls.__mro__):
            if issubclass(base, ComputePass) and "KERNELS" in base.__dict__:
                merged.update(base.__dict__["KERNELS"])
        cls.KERNELS = merged

    def __init__(
        self,
        commands: CommandRecorder,
        kernels: KernelLibrary,
        *,
        extra_kernels: Iterable[KernelSpecs] = (),
    ) -> None:
        self._commands = commands
        specs: dict[str, tuple[str, str]] = dict(self.KERNELS)
        for group in extra_kernels:
            specs.update(group)
        self._k = kernels.load(specs)
        self._library = kernels
        self._specs = specs
        self._k_lens: dict[int, SimpleNamespace] = {}

    def _kernels(self, lens: int) -> SimpleNamespace:
        """This pass's kernels; for a camera's ``lens`` kind (camera_data.lens_kind, 0 the pinhole), those
        of ``LENS_KERNELS`` built for that lens."""
        kind = int(lens)
        if not kind:
            return self._k
        if kind not in self._k_lens:
            variant = self.LENS_KERNELS | (self.RAY_KERNELS if kind & RAY_LENS_FLAG else frozenset())
            names = {name: self._specs[name] for name in variant if name in self._specs}
            self._k_lens[kind] = SimpleNamespace(**{**vars(self._k), **vars(self._library.lens(kind).load(names))})
        return self._k_lens[kind]

    @property
    def commands(self) -> CommandRecorder:
        return self._commands

    def _dispatch(self, kernel, marker: str, **kwargs) -> None:
        self._commands.dispatch(kernel, marker, **kwargs)

    def _dispatch_indirect(
        self, kernel, marker: str, args_buf: spy.Tensor, offset: int = 0, **kwargs
    ) -> None:
        self._commands.dispatch_indirect(kernel, marker, args_buf, offset=offset, **kwargs)

    def _marker_group(self, label: str):
        return self._commands.marker_group(label)
