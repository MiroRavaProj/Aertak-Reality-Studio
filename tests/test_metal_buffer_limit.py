# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Every compute kernel binds at most 31 buffers, the most Metal takes (#151).

Metal gives a kernel buffer slots 0 to 30, and the entry point's uniform values take one of them. A kernel past
that compiles on Vulkan and Direct3D 12 and fails only on a Mac, so this counts the slots from reflection, with
the shaders built as the default and as the fullest training builds them (every depth term and the STBN mask), with
the alignment's real numbers as this device has them (df64 on Metal).
"""
from __future__ import annotations

import re

import pytest
import slangpy as spy

from engine.backend.compute.device import SHADERS_DIR, create_slang_session
from engine.config.config import ShaderSpecialization
from engine.frontend.factory import shader_defines
from engine.sfm.precision import real64_defines

pytestmark = pytest.mark.gpu

METAL_BUFFER_SLOTS = 31
_ENTRY = re.compile(r'\[shader\("compute"\)\](?:\s*\[[^\]]*\])*\s*void\s+(\w+)\s*\(')
_FULLEST = ShaderSpecialization(stbn_enabled=True, raster_depth=True, depth_distortion=True, depth_normals=True)
_BUFFERS = (spy.TypeReflection.ResourceShape.structured_buffer, spy.TypeReflection.ResourceShape.byte_address_buffer)


def _entries() -> list[tuple[str, str]]:
    found = []
    for path in sorted(SHADERS_DIR.rglob("*.slang")):
        for entry in _ENTRY.findall(path.read_text(encoding="utf-8")):
            found.append((path.relative_to(SHADERS_DIR).as_posix(), entry))
    return found


def _slots(program: spy.SlangProgram) -> int:
    """Metal's buffer slots: each buffer, constant buffer and parameter block, and one for the uniform values."""
    buffers, uniforms = 0, False
    for parameter in program.layout.entry_points[0].parameters:
        kind = parameter.type_layout.type.kind
        if kind == spy.TypeReflection.Kind.resource:
            buffers += parameter.type_layout.type.resource_shape in _BUFFERS
        elif kind in (spy.TypeReflection.Kind.constant_buffer, spy.TypeReflection.Kind.parameter_block):
            buffers += 1
        elif parameter.type_layout.size > 0:
            uniforms = True
    return buffers + uniforms


def test_the_shaders_have_compute_kernels() -> None:
    assert len(_entries()) > 100


@pytest.mark.parametrize("build", ["default", "fullest"])
def test_every_kernel_fits_metals_buffer_slots(gpu_device, build) -> None:
    defines = {**real64_defines(gpu_device), **((shader_defines(_FULLEST) or {}) if build == "fullest" else {})}
    session = create_slang_session(gpu_device, defines)
    over, unbuilt = [], []
    for path, entry in _entries():
        try:
            slots = _slots(session.load_program(path, [entry]))
        except RuntimeError as error:
            lines = str(error).splitlines()
            unbuilt.append(f"{path}:{entry}: " + next((line for line in lines if "error[" in line), lines[0]))
            continue
        if slots > METAL_BUFFER_SLOTS:
            over.append(f"{path}:{entry} needs {slots}")
    assert not unbuilt, "kernels that do not build here: " + "; ".join(unbuilt)
    assert not over, f"more than {METAL_BUFFER_SLOTS} buffer slots, which Metal refuses: " + "; ".join(over)
