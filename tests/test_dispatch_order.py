# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Each dispatch sees what the dispatches before it wrote, in one command buffer and across them (#151).

Results that changed from run to run only on an M5 Max, and faults at the first step of a training, would fit a
dispatch that starts before the previous one's writes are visible. These chains are recorded as the trainer records
its steps: dispatches of two pipelines and the same one again, one in place, a buffer copy, an upload, and indirect
dispatches whose group counts the dispatch before wrote. Each thread reads elements other groups wrote. numpy
does the same steps, and the results must match exactly.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import slangpy as spy

from engine.backend.compute.gpu import CommandRecorder, GpuRuntime

pytestmark = pytest.mark.gpu

SHADER = Path(__file__).parent / "shaders" / "ordering_tests.slang"
N = 1 << 16
OPS = ("add", "add", "mul", "scale", "copy", "indirect", "upload")
_USAGE = (spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access | spy.BufferUsage.copy_source
          | spy.BufferUsage.copy_destination | spy.BufferUsage.indirect_argument)


def _other(step: int) -> np.ndarray:
    return ((np.arange(N, dtype=np.uint64) * 7919 + step * 104729) & (N - 1)).astype(np.int64)


def _chain(device: spy.Device, rounds: int, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """``rounds`` command buffers of ``steps`` steps each: what the GPU has at the end, and what numpy has."""
    k = SimpleNamespace(**{name: device.create_compute_kernel(device.slang_session.load_program(str(SHADER), [entry]))
                           for name, entry in (("add", "addFrom"), ("mul", "mulFrom"), ("scale", "scaleInPlace"),
                                               ("args", "writeArgs"), ("count", "countGroups"))})
    rng = np.random.default_rng(1)
    host = [rng.integers(0, 1 << 32, N, dtype=np.uint64).astype(np.uint32), np.zeros(N, np.uint32)]
    bufs = [device.create_buffer(size=N * 4, struct_size=4, usage=_USAGE, data=h) for h in host]
    args = device.create_buffer(size=12, struct_size=4, usage=_USAGE, data=np.ones(3, np.uint32))
    recorder = CommandRecorder(GpuRuntime(device))
    cur, step = 0, 0
    for _ in range(rounds):
        with recorder.recording("dispatch_order"):
            for _ in range(steps):
                op, nxt, at = OPS[step % len(OPS)], 1 - cur, _other(step)
                if op in ("add", "mul"):
                    recorder.dispatch(getattr(k, op), op, thread_count=[N, 1, 1], src=bufs[cur], dst=bufs[nxt],
                                      n=N, step=step)
                    host[nxt] = (host[cur][at] + np.uint32(step + 1) if op == "add"
                                 else host[cur][at] * np.uint32(3) + np.uint32(step))
                    cur = nxt
                elif op == "scale":
                    recorder.dispatch(k.scale, op, thread_count=[N, 1, 1], data=bufs[cur], n=N, step=step)
                    host[cur][at] = host[cur][at] * np.uint32(5) + np.uint32(step)
                elif op == "copy":
                    recorder.batch.encoder.copy_buffer(bufs[nxt], 0, bufs[cur], 0, N * 4)
                    host[nxt] = host[cur].copy()
                    cur = nxt
                elif op == "indirect":
                    recorder.dispatch(k.args, "args", thread_count=[1, 1, 1], data=bufs[cur], args=args)
                    recorder.dispatch_indirect(k.count, op, SimpleNamespace(storage=args), data=bufs[cur])
                    host[cur][:64 * (1 + int(host[cur][0]) % 61)] += np.uint32(1)
                else:   # an upload into the other buffer, read at once
                    fresh = rng.integers(0, 1 << 32, N, dtype=np.uint64).astype(np.uint32)
                    recorder.batch.encoder.upload_buffer_data(bufs[nxt], 0, fresh)
                    recorder.dispatch(k.add, "add", thread_count=[N, 1, 1], src=bufs[nxt], dst=bufs[cur],
                                      n=N, step=step)
                    host[cur] = fresh[at] + np.uint32(step + 1)
                step += 1
    recorder.runtime.wait_for_idle()
    return bufs[cur].to_numpy().view(np.uint32), host[cur]


@pytest.mark.parametrize(("rounds", "steps"), [(30, 70), (1, 2100)], ids=["many-command-buffers", "one"])
def test_each_dispatch_reads_what_the_ones_before_it_wrote(gpu_device, rounds, steps) -> None:
    got, expected = _chain(gpu_device, rounds, steps)
    wrong = np.flatnonzero(got != expected)
    assert len(wrong) == 0, f"{len(wrong)} of {N} values differ, the first at {wrong[:5].tolist()}"
