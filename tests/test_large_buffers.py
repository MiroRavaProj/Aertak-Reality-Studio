# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""What one buffer past 2 GiB does on this API (#99): the limit in budget.max_buffer_bytes rests on it.

Measured on an RTX 4090 (Vulkan, 2026-12-18): a buffer just under 4 GiB is written and read whole, element
2^29 + 7 (past 2 GiB in bytes) and the last one included. At 4 GiB + 4 KiB the buffer is created without an error,
but its last element lands on element 1023: byte offsets wrap at 2^32, silently. Direct3D 12 is held below 2 GiB
until this test runs there (--require-backends vulkan,d3d12).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import slangpy as spy

from engine.backend.memory import budget

GIB = budget.GIB


def _kernels(device: spy.Device) -> tuple[spy.ComputeKernel, spy.ComputeKernel]:
    path = str(Path(__file__).with_name("shaders") / "large_buffer.slang")
    return tuple(device.create_compute_kernel(device.load_program(path, [entry]))
                 for entry in ("writeAt", "readAt"))


def test_one_buffer_up_to_the_limit_is_addressed_whole(gpu_device) -> None:
    device = gpu_device
    limit = budget.max_buffer_bytes(device.info.type)
    words = (limit + 1 - 4096) // 4                  # just under the limit, a whole number of pages
    free = budget.available_bytes(0, device.info.adapter_name)
    if free is not None and free < limit + 2 * GIB:
        pytest.skip(f"needs {(limit + 2 * GIB) / GIB:.1f} GiB free on the graphics card, {free / GIB:.1f} GiB is")
    write, read = _kernels(device)
    usage = spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource
    big = device.create_buffer(size=words * 4, struct_size=4, usage=usage, label="test.large_buffer")
    out = device.create_buffer(size=16, struct_size=4, usage=usage | spy.BufferUsage.copy_source,
                               data=np.zeros(4, np.uint32))
    try:
        # Past 2 GiB in bytes. 2^30 + 7 lay past the buffer's end: Vulkan read it back, Metal does not (#151).
        probes = {0: 0x11111111, 2**29 + 7: 0x22222222, words - 1: 0x33333333}
        assert max(probes) < words
        for index, value in probes.items():
            write.dispatch(thread_count=[1, 1, 1], big=big, index=index, value=value)
        for slot, index in enumerate(probes):
            read.dispatch(thread_count=[1, 1, 1], big=big, out=out, index=index, slot=slot)
        device.wait_for_idle()
        got = out.to_numpy().view(np.uint32)[:3]
        assert got.tolist() == list(probes.values()), f"{words * 4 / GIB:.2f} GiB buffer read back {got}"
    finally:
        del big
