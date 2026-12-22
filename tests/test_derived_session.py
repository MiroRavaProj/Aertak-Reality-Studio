# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""A derived session copies only the compiler options this SlangPy has (#151)."""
from __future__ import annotations

from types import SimpleNamespace

import slangpy as spy

from engine.backend.compute import device as device_module


class _Device:
    def __init__(self) -> None:
        self.options = None

    def create_slang_session(self, compiler_options):
        self.options = compiler_options
        return object()


def test_a_slangpy_without_shader_model_still_derives_sessions() -> None:
    """The Mac's SlangPy has no shader_model in its compiler options: copying it failed every lens test."""
    real = spy.SlangCompilerOptions()
    fields = {name: getattr(real, name) for name in device_module._COMPILER_OPTIONS
              if name != "shader_model" and hasattr(real, name)}
    own = SimpleNamespace(**fields, defines={"OWN": "1"})
    session = SimpleNamespace(desc=SimpleNamespace(compiler_options=own))
    device = _Device()
    try:
        device_module.derived_session(device, session, {"ADDED": "2"})
    finally:
        device_module._DERIVED.pop((id(session), (("ADDED", "2"),)), None)
    assert dict(device.options.defines) == {"OWN": "1", "ADDED": "2"}
