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


def test_metal_compiles_every_shader_without_fast_math(monkeypatch) -> None:
    """Metal's fast math may take every value as finite, which folds Adam's isfinite() guard away (#151)."""
    opened = {}
    monkeypatch.setattr(device_module, "pick_adapter", lambda backend: None)
    monkeypatch.setattr(device_module.spy, "Device", lambda **kwargs: opened.setdefault(kwargs["type"], kwargs))
    for backend in ("metal", "vulkan"):
        device_module._open_device(backend, False, False, None)
    precise = spy.SlangFloatingPointMode.precise
    assert opened[spy.DeviceType.metal]["compiler_options"]["floating_point_mode"] == precise
    assert "floating_point_mode" not in opened[spy.DeviceType.vulkan]["compiler_options"]


def test_a_session_with_its_own_defines_keeps_the_devices_floating_point_mode(monkeypatch) -> None:
    monkeypatch.setattr(device_module, "device_shader_defines", lambda device: {})
    real = spy.SlangCompilerOptions()
    own = SimpleNamespace(include_paths=[], disable_warnings=[], debug_info=real.debug_info, defines={},
                          floating_point_mode=spy.SlangFloatingPointMode.precise)
    device = _Device()
    device.slang_session = SimpleNamespace(desc=SimpleNamespace(compiler_options=own))
    device_module.create_slang_session(device, {"ADDED": "1"})
    assert device.options.floating_point_mode == spy.SlangFloatingPointMode.precise
