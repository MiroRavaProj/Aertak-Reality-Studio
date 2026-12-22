# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The indirect dispatch on Metal, where slang-rhi does not run it (#151): the batch flushes what it recorded, reads
the group counts back and dispatches them directly in a new command buffer. Each command buffer must close the
marker groups it opened, and training must not change."""

from __future__ import annotations

import numpy as np
import pytest

import engine.backend.compute.gpu as gpu


class _Encoder:
    def __init__(self, log: list) -> None:
        self.log, self.open, self.finished = log, 0, False

    def push_debug_group(self, label, colour) -> None:
        self._usable()
        self.open += 1

    def pop_debug_group(self) -> None:
        self._usable()
        assert self.open > 0, "a marker group closed in a command buffer that did not open it"
        self.open -= 1

    def _usable(self) -> None:
        if self.finished:
            raise RuntimeError("Command encoder is finished")

    def insert_debug_marker(self, label, colour) -> None:
        pass

    def finish(self):
        self.log.append(self.open)
        self.finished = True


class _Runtime:
    def __init__(self, fault: str | None = None) -> None:
        self.closed: list[int] = []      # the groups left open in each finished command buffer
        self.device = self
        self.fault = fault

    def create_command_encoder(self) -> _Encoder:
        return _Encoder(self.closed)

    def flush_encoder(self, encoder: _Encoder) -> int:
        encoder.finish()
        return 0

    def wait_for_submit(self, handle) -> None:
        if self.fault:
            raise RuntimeError(self.fault)


def test_marker_groups_stay_in_the_command_buffer_that_opened_them(monkeypatch) -> None:
    monkeypatch.setattr(gpu, "indirect_supported", lambda runtime: False)
    monkeypatch.setattr(gpu, "read_dispatch_args", lambda args, offset: (0, 1, 1))
    runtime = _Runtime()
    batch = gpu.CommandBatch(runtime.create_command_encoder(), "step", runtime=runtime)
    with batch.marker_group("densify"), batch.marker_group("count"):
        batch.dispatch_indirect(None, "compact", args_buf=None)
    batch.finish()
    assert runtime.closed == [0, 0]


def test_a_failed_wait_in_a_marker_group_reports_the_failure(monkeypatch) -> None:
    """The wait raised in a marker group, and the group's close then raised on the finished command buffer
    ("Command encoder is finished"), which hid the GPU's own error."""
    monkeypatch.setattr(gpu, "indirect_supported", lambda runtime: False)
    runtime = _Runtime(fault="GPU Address Fault")
    batch = gpu.CommandBatch(runtime.create_command_encoder(), "step", runtime=runtime)
    with pytest.raises(RuntimeError, match="GPU Address Fault"):
        with batch.marker_group("densify"):
            batch.dispatch_indirect(None, "compact", args_buf=None)


@pytest.mark.gpu
def test_the_readback_path_trains_like_the_native_one(gpu_device, monkeypatch) -> None:
    from engine.config.config import AdamLRs
    from test_pair_growth import _camera, _pipeline

    lrs = AdamLRs(mean=1e-3, scale=5e-3, rot=1e-3, opacity=2.5e-2, color=2.5e-3)

    def trained():
        p = _pipeline(gpu_device, 1 << 14)
        for k in range(4):
            p.train_step(_camera(k), lrs=lrs)
        p.device.wait_for_idle()
        return p.primitives.read()

    native = trained()
    monkeypatch.setattr(gpu, "indirect_supported", lambda runtime: False)
    assert np.array_equal(trained(), native)
