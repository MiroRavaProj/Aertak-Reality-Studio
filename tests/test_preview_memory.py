"""The preview of a training in Studio: it must never stop the training, and must read only what it shows."""
from __future__ import annotations

import contextlib
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import slangpy as spy

from aertak.work import gaussians as G

_REFUSED = "readBuffer failed with error: -2147024882 (SLANG_E_OUT_OF_MEMORY)"


class _Primitives:
    def __init__(self, refusals: int) -> None:
        self.refusals = refusals

    def count(self) -> int:
        return 3

    def read(self) -> np.ndarray:
        if self.refusals:
            self.refusals -= 1
            raise RuntimeError(_REFUSED)
        return np.zeros(3, np.dtype([("mean", np.float32, 3)]))


def _pipeline(refusals: int):
    runtime = SimpleNamespace(queue_scope=contextlib.nullcontext, wait_for_idle=lambda: None)
    return SimpleNamespace(runtime=runtime, primitives=_Primitives(refusals))


def test_a_preview_without_memory_is_skipped_and_the_next_one_tried(tmp_path, capsys) -> None:
    emitted = []
    job = SimpleNamespace(stop=threading.Event(), watch=threading.Event(), temp=tmp_path,
                          emit=lambda kind, **info: emitted.append(kind), progress=lambda *a, **k: None)
    link = G._session(job)
    pipeline = _pipeline(refusals=1)

    link.preview(pipeline)
    assert emitted == []
    assert "too little memory was free to read a preview" in capsys.readouterr().out

    link.preview(pipeline)
    assert emitted == ["preview"]


def test_a_preview_that_fails_otherwise_still_stops_the_training(tmp_path) -> None:
    job = SimpleNamespace(stop=threading.Event(), watch=threading.Event(), temp=tmp_path,
                          emit=lambda kind, **info: None, progress=lambda *a, **k: None)
    pipeline = _pipeline(refusals=0)
    pipeline.primitives.read = lambda: (_ for _ in ()).throw(RuntimeError("device lost"))
    with pytest.raises(RuntimeError, match="device lost"):
        G._session(job).preview(pipeline)


def test_reading_the_splats_reads_only_the_live_ones(gpu_device) -> None:
    from _pipeline_testkit import TestPipeline

    pipeline = TestPipeline(device=gpu_device, width=16, height=16, max_splats=4096)
    means = np.arange(9, dtype=np.float32).reshape(3, 3)
    pipeline.set_primitive_from_numpy(
        means=means, log_scales=np.zeros((3, 3), np.float32),
        rot_quats=np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (3, 1)),
        opacities=np.full(3, 0.5, np.float32), color_logits=np.zeros((3, 3), np.float32))
    pipeline.runtime.wait_for_idle()
    io = pipeline.primitives
    runtime = io._commands.runtime
    staged = []

    class Device:
        def create_buffer(self, **desc):
            staged.append((desc["size"], desc["memory_type"]))
            return runtime.device.create_buffer(**desc)

    io._commands = SimpleNamespace(runtime=SimpleNamespace(
        device=Device(), command_batch=runtime.command_batch, submit=runtime.submit,
        wait_for_submit=runtime.wait_for_submit))

    splats = io.read()
    np.testing.assert_array_equal(splats["mean"], means)
    # On the graphics card, then read as a whole buffer: a mapped read-back buffer read black on Metal (#150).
    assert staged == [(3 * io.dtype.itemsize, spy.MemoryType.device_local)]


@pytest.mark.parametrize("count", [1, 1000, 2047, 2048, 4096])
def test_the_splats_read_are_the_ones_written_record_by_record(gpu_device, count) -> None:
    """Through the copy (under half the room) and through the whole buffer (half or more), every byte of every
    field of every live record comes back, and nothing after them (#150)."""
    from _pipeline_testkit import TestPipeline

    pipeline = TestPipeline(device=gpu_device, width=16, height=16, max_splats=4096)
    io = pipeline.primitives
    rng = np.random.default_rng(150)
    records = np.zeros(count, io.dtype)
    for name in io.dtype.names:
        field = records[name]
        records[name] = rng.standard_normal(field.shape).astype(field.dtype)
    io.write(records)
    pipeline.runtime.wait_for_idle()

    read = io.read()
    assert read.dtype == io.dtype and len(read) == count
    for name in io.dtype.names:
        np.testing.assert_array_equal(read[name], records[name], err_msg=name)
