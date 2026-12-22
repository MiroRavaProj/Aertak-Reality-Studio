# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Session-scoped GPU device and Slang session pool for tests.

Reusing one device per backend across the pytest session avoids hundreds of
repeated Vulkan/D3D12 device creations and shader recompilations, keeping the
GPU suite fast and stable within a single process.
"""

from __future__ import annotations

import os
import sys

import pytest
import slangpy as spy

from engine.backend.compute.device import create_device, create_slang_session
from engine.backend.compute.kernels import KernelLibrary

BACKENDS = ("metal",) if sys.platform == "darwin" else (("vulkan", "d3d12") if os.name == "nt" else ("vulkan",))
# Vulkan first: Direct3D 12 is tested in a later pass, when asked for with --require-backends vulkan,d3d12.
DEFAULT_BACKENDS = BACKENDS[:1]

_devices: dict[str, spy.Device] = {}
_errors: dict[str, str] = {}
_sessions: dict[tuple[int, tuple[tuple[str, str], ...]], spy.SlangSession] = {}
_kernels: dict[tuple[int, int, str, str], spy.ComputeKernel] = {}
_orig_kernel_method = None
_required_backends: frozenset[str] = frozenset()
_enabled_backends: frozenset[str] = frozenset(DEFAULT_BACKENDS)


def configure_required_backends(raw: str) -> None:
    """Record backends that must fail (not skip) if device creation fails.

    They are also the backends the GPU tests run on; without any, only ``DEFAULT_BACKENDS``.
    """
    global _required_backends, _enabled_backends
    names = [part.strip().lower() for part in raw.split(",") if part.strip()]
    unknown = sorted(set(names) - set(BACKENDS))
    if unknown:
        raise pytest.UsageError(
            f"Unknown --require-backends value(s): {', '.join(unknown)}. "
            f"Expected a comma-separated subset of: {', '.join(BACKENDS)}."
        )
    _required_backends = frozenset(names)
    _enabled_backends = frozenset(names) if names else frozenset(DEFAULT_BACKENDS)


def backend_enabled(backend: str) -> bool:
    """Whether the GPU tests run on ``backend`` in this session."""
    return backend in _enabled_backends


def unrequested_backends(params: object) -> list[str]:
    """The known backends named in a test's parameters that this session does not run."""
    values = params if isinstance(params, (tuple, list)) else (params,)
    return [v for v in values if isinstance(v, str) and v in BACKENDS and not backend_enabled(v)]


def skip_unrequested_backend(backend: str) -> None:
    if not backend_enabled(backend):
        pytest.skip(f"backend {backend!r} not requested (Vulkan first; add it with --require-backends)")


def require_or_skip_backend(backend: str, exc: BaseException) -> None:
    """Fail if ``backend`` was explicitly required via CLI, otherwise skip."""
    message = f"backend {backend!r} unavailable: {exc}"
    if backend in _required_backends:
        pytest.fail(f"Required GPU {message}")
    pytest.skip(message)


def get_gpu_device(backend: str) -> spy.Device:
    """Return the session-scoped default ``spy.Device`` for ``backend``."""
    skip_unrequested_backend(backend)
    if backend in _devices:
        return _devices[backend]
    if backend in _errors:
        require_or_skip_backend(backend, RuntimeError(_errors[backend]))
    try:
        device = create_device(backend=backend)
    except Exception as exc:  # noqa: BLE001
        _errors[backend] = str(exc)
        require_or_skip_backend(backend, exc)
    _devices[backend] = device
    return device


def get_slang_session(
    device: spy.Device,
    defines: dict[str, str] | None,
) -> spy.SlangSession:
    """Return a cached Slang session on ``device`` for the given shader defines."""
    if not defines:
        return device.slang_session
    key = (id(device), tuple(sorted((str(k), str(v)) for k, v in defines.items())))
    session = _sessions.get(key)
    if session is None:
        session = create_slang_session(device, defines)
        _sessions[key] = session
    return session


def use_fp32_sums() -> None:
    """Every device adds up its gradients in fp32 atomics, as Metal does (``--fp32-sums``)."""
    import engine.backend.compute.fixed_point as fixed_point

    int64, fp32 = fixed_point.supports_int64_atomics, fixed_point._uses_fp32_accumulator
    fixed_point.supports_int64_atomics = lambda device: not isinstance(device, spy.Device) and int64(device)
    fixed_point._uses_fp32_accumulator = lambda device: isinstance(device, spy.Device) or fp32(device)


def exact_sums(device: spy.Device, defines: dict[str, str] | None = None) -> spy.SlangSession:
    """A session with ``defines`` whose gradient sums do not depend on the order the GPU adds them in.

    Metal adds them up in fp32 atomics, and a float sum changes with the order of its terms, so two runs of the
    same step differ in the last bits there (#151). A test that compares two runs bit for bit, or within one
    fixed-point quantum, runs on the int32 fixed point on such a device; elsewhere on the device's own."""
    from engine.backend.compute.fixed_point import FIXED_POINT_FP32, INT32_DEFINE, fixed_point_format

    if fixed_point_format(device) is FIXED_POINT_FP32:
        return get_slang_session(device, {**(defines or {}), INT32_DEFINE: "1"})
    return get_slang_session(device, defines)


def exact_app_sums(monkeypatch: pytest.MonkeyPatch, device: spy.Device) -> None:
    """:func:`exact_sums` for a training application on ``device``: its sessions take the int32 fixed point."""
    from engine.backend.compute.fixed_point import FIXED_POINT_FP32, INT32_DEFINE, fixed_point_format
    from engine.frontend import factory

    if fixed_point_format(device) is FIXED_POINT_FP32:
        defines = factory.shader_defines
        monkeypatch.setattr(factory, "shader_defines", lambda spec: {**(defines(spec) or {}), INT32_DEFINE: "1"})


def pooled_devices() -> frozenset[spy.Device]:
    return frozenset(_devices.values())


def install_kernel_cache() -> None:
    """Reuse compiled ``ComputeKernel`` objects across tests on pooled devices."""
    global _orig_kernel_method
    if _orig_kernel_method is not None:
        return
    orig = KernelLibrary.kernel
    _orig_kernel_method = orig

    def cached_kernel(self: KernelLibrary, path: str, entry: str) -> spy.ComputeKernel:
        if self.device not in _devices.values():
            return orig(self, path, entry)
        key = (id(self.device), id(self.session), path, entry)
        kernel = _kernels.get(key)
        if kernel is None:
            kernel = orig(self, path, entry)
            _kernels[key] = kernel
        self._kernels[(path, entry)] = kernel
        return kernel

    KernelLibrary.kernel = cached_kernel  # type: ignore[method-assign]


def close_pooled_devices() -> None:
    global _orig_kernel_method
    if _orig_kernel_method is not None:
        KernelLibrary.kernel = _orig_kernel_method  # type: ignore[method-assign]
        _orig_kernel_method = None
    _kernels.clear()
    _sessions.clear()
    _errors.clear()
    for device in list(_devices.values()):
        try:
            device.close()
        except Exception:  # noqa: BLE001
            pass
    _devices.clear()
