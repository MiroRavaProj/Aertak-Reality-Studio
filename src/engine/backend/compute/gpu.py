# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""GPU runtime (queue + submission) and command recording: each recorded batch
becomes one command buffer submitted under the shared queue lock."""

from __future__ import annotations

import contextlib
import hashlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import slangpy as spy

from engine.backend.compute.indirect import indirect_supported, read_dispatch_args


@lru_cache(maxsize=None)
def marker_color(name: str) -> tuple[float, float, float]:
    """Run-stable RGB for a debug-marker name (blake2s: builtin hash() is salted per process)."""
    digest = hashlib.blake2s(name.encode("utf-8"), digest_size=3).digest()
    # Bias into [0.35, 1.0] so colors stay legible (never near-black).
    return tuple(0.35 + (b / 255.0) * 0.65 for b in digest)  # type: ignore[return-value]


@dataclass(frozen=True)
class SubmitHandle:
    """A submitted command buffer; wait on it to bound queue depth without a full device idle."""
    submit_id: int


class CommandBatch:
    """One command buffer's worth of recorded GPU work (wraps a ``spy.CommandEncoder``)."""

    def __init__(self, encoder: spy.CommandEncoder, label: str = "",
                 runtime: "GpuRuntime | None" = None) -> None:
        self._encoder = encoder
        self._label = label
        self._runtime = runtime
        self._groups: list[str] = []   # the marker groups open now, outermost first

    @property
    def encoder(self) -> spy.CommandEncoder:
        return self._encoder

    def dispatch(self, kernel, marker: str, **kwargs) -> None:
        self._encoder.insert_debug_marker(marker, spy.math.float3(*marker_color(marker)))
        kernel.dispatch(command_encoder=self._encoder, **kwargs)

    def dispatch_indirect(self, kernel, marker: str, args_buf: spy.Tensor,
                          offset: int = 0, **kwargs) -> None:
        """Record an indirect dispatch; groups_x/y/z are uint32s at ``offset`` in ``args_buf``.

        No barrier before the fetch: sgl's resource tracking covers the ``args_buf`` write.
        """
        if self._runtime is not None and not indirect_supported(self._runtime):
            self._dispatch_indirect_readback(kernel, marker, args_buf, offset, kwargs)
            return
        self._encoder.insert_debug_marker(marker, spy.math.float3(*marker_color(marker)))
        pass_enc = self._encoder.begin_compute_pass()
        try:
            shader_obj = pass_enc.bind_pipeline(kernel.pipeline)
            cursor = spy.ShaderCursor(shader_obj).find_entry_point(0)
            cursor.write(kwargs)
            pass_enc.dispatch_compute_indirect(spy.BufferOffsetPair(args_buf.storage, offset))
        finally:
            pass_enc.end()

    @contextlib.contextmanager
    def render_pass(self, marker: str, desc: dict):
        """The graphics pipeline's encoder for the attachments in ``desc``, ended with the block."""
        self._encoder.insert_debug_marker(marker, spy.math.float3(*marker_color(marker)))
        encoder = self._encoder.begin_render_pass(desc)
        try:
            yield encoder
        finally:
            encoder.end()

    def _dispatch_indirect_readback(self, kernel, marker: str, args_buf: spy.Tensor,
                                    offset: int, kwargs) -> None:
        """Indirect dispatch on backends where slang-rhi does not implement it (Metal).

        Flushes and waits on everything recorded so far (it produces the arguments),
        reads the group counts back and records an equivalent direct dispatch into a
        fresh encoder. Correct at the price of a queue sync per indirect dispatch;
        the native path returns on its own once the probe starts passing. The open
        marker groups close in the flushed command buffer and open again in the new
        one: Metal pops a group from the command buffer it was pushed in (#151). The new one opens before the
        wait, so that a wait that fails leaves the groups to close where they are open, and its error is told.
        """
        for _ in self._groups:
            self._encoder.pop_debug_group()
        handle = self._runtime.flush_encoder(self._encoder)
        self._encoder = self._runtime.device.create_command_encoder()
        for label in self._groups:
            self._encoder.push_debug_group(label, spy.math.float3(*marker_color(label)))
        self._runtime.wait_for_submit(handle)
        groups_x, groups_y, groups_z = read_dispatch_args(args_buf, offset)
        if groups_x == 0 or groups_y == 0 or groups_z == 0:
            return  # zero groups: no work either way
        self._encoder.insert_debug_marker(marker, spy.math.float3(*marker_color(marker)))
        pass_enc = self._encoder.begin_compute_pass()
        try:
            shader_obj = pass_enc.bind_pipeline(kernel.pipeline)
            cursor = spy.ShaderCursor(shader_obj).find_entry_point(0)
            cursor.write(kwargs)
            pass_enc.dispatch_compute(spy.math.uint3(groups_x, groups_y, groups_z))
        finally:
            pass_enc.end()

    @contextlib.contextmanager
    def marker_group(self, label: str):
        self._encoder.push_debug_group(label, spy.math.float3(*marker_color(label)))
        self._groups.append(label)
        try:
            yield
        finally:
            self._groups.pop()
            self._encoder.pop_debug_group()

    def finish(self):
        return self._encoder.finish()


class GpuRuntime:
    """Owns the device and hands out CommandBatches; submissions serialize under ``gpu_lock``.

    The lock (shared with the viewer; a no-op by default) covers submits and ``wait_for_idle``,
    not single-submission fence waits or the viewer's ``present``.
    """

    def __init__(self, device: spy.Device,
                 gpu_lock: "contextlib.AbstractContextManager | None" = None) -> None:
        self.device = device
        self.gpu_lock = gpu_lock if gpu_lock is not None else contextlib.nullcontext()
        # Told of every wait that failed. The failed work can be another runtime's on the same device.
        self.on_failure: Callable[[Exception], None] | None = None

    def command_batch(self, label: str) -> CommandBatch:
        return CommandBatch(self.device.create_command_encoder(), label, runtime=self)

    def submit(self, batch: CommandBatch,
               after_submit: Callable[[], None] | None = None) -> SubmitHandle:
        """Submit under the queue lock; ``after_submit`` (viewer present, serialized by sgl)
        runs after unlocking, so a stalled present cannot hold the queue against the trainer.
        """
        cmd = batch.finish()
        with self.gpu_lock:
            submit_id = self.device.submit_command_buffer(cmd)
        if after_submit is not None:
            after_submit()
        return SubmitHandle(submit_id)

    def flush_encoder(self, encoder: spy.CommandEncoder) -> SubmitHandle:
        """Finish and submit ``encoder`` under the queue lock (mid-batch indirect fallback)."""
        cmd = encoder.finish()
        with self.gpu_lock:
            submit_id = self.device.submit_command_buffer(cmd)
        return SubmitHandle(submit_id)

    def wait_for_submit(self, handle: SubmitHandle | int) -> None:
        """Wait for one submission's fence; not under ``gpu_lock``, which would serialize
        the viewer and the trainer for the whole GPU wait.
        """
        submit_id = handle.submit_id if isinstance(handle, SubmitHandle) else handle
        with self._failures_told():
            self.device.wait_for_submit(submit_id)

    def wait_for_idle(self) -> None:
        """Queue-wide idle wait; a queue operation, so it takes the lock."""
        with self.gpu_lock, self._failures_told():
            self.device.wait_for_idle()

    @contextlib.contextmanager
    def _failures_told(self):
        try:
            yield
        except Exception as error:
            if self.on_failure is not None:
                self.on_failure(error)
            raise

    def queue_scope(self):
        """Lock scope for compound queue-adjacent operations (reload/reconfigure)."""
        return self.gpu_lock


class RecordingTransaction:
    """A recorded batch plus host-state commits that run once its submit succeeds."""

    def __init__(self, batch: CommandBatch) -> None:
        self.batch = batch
        self._commits: list[Callable[[], None]] = []

    def after_submit(self, commit: Callable[[], None]) -> None:
        self._commits.append(commit)

    def commit(self) -> None:
        for commit in self._commits:
            commit()


class CommandRecorder:
    """Records GPU work into the active batch, or submits each dispatch on its own.

    Shared by every GPU component, so a training step is one command buffer; ``timer``
    (a ``StepTimer``) is set only while profiling and timestamps every marker group.
    """

    def __init__(self, runtime: GpuRuntime) -> None:
        self.runtime = runtime
        self.batch: CommandBatch | None = None
        self._transaction: RecordingTransaction | None = None
        self.timer = None
        self.last_submit_id = 0

    def after_submit(self, commit: Callable[[], None]) -> None:
        """Run ``commit`` once the active recording submits (or immediately if unbatched)."""
        if self._transaction is not None:
            self._transaction.after_submit(commit)
        else:
            commit()

    def dispatch(self, kernel, marker: str, **kwargs) -> None:
        if self.batch is not None:
            self.batch.dispatch(kernel, marker, **kwargs)
            return
        transient = self.runtime.command_batch(marker)
        transient.dispatch(kernel, marker, **kwargs)
        self.last_submit_id = self.runtime.submit(transient).submit_id

    def dispatch_indirect(self, kernel, marker: str, args_buf: spy.Tensor,
                          offset: int = 0, **kwargs) -> None:
        if self.batch is not None:
            self.batch.dispatch_indirect(kernel, marker, args_buf, offset, **kwargs)
            return
        transient = self.runtime.command_batch(marker)
        transient.dispatch_indirect(kernel, marker, args_buf, offset, **kwargs)
        self.last_submit_id = self.runtime.submit(transient).submit_id

    @contextlib.contextmanager
    def render_pass(self, marker: str, desc: dict):
        """:meth:`CommandBatch.render_pass`, in the active batch or submitted on its own."""
        batch = self.batch if self.batch is not None else self.runtime.command_batch(marker)
        with batch.render_pass(marker, desc) as encoder:
            yield encoder
        if self.batch is None:
            self.last_submit_id = self.runtime.submit(batch).submit_id

    @contextlib.contextmanager
    def marker_group(self, label: str):
        if self.batch is None:
            yield
            return
        batch, timer = self.batch, self.timer
        interval = timer.open(label, batch.encoder) if timer is not None else -1
        with batch.marker_group(label):
            try:
                yield
            finally:
                if timer is not None:
                    timer.close(interval, batch.encoder)

    @contextlib.contextmanager
    def recording(self, label: str):
        """Record into a fresh batch and submit it once, only if the body succeeds."""
        batch = self.runtime.command_batch(label)
        transaction = RecordingTransaction(batch)
        self.batch = batch
        self._transaction = transaction
        try:
            yield transaction
            self.last_submit_id = self.runtime.submit(batch).submit_id
            transaction.commit()
        finally:
            self.batch = None
            self._transaction = None

    @contextlib.contextmanager
    def attached(self, batch: CommandBatch):
        """Record into a batch the caller owns and submits (the viewer frame)."""
        previous, previous_tx = self.batch, self._transaction
        self.batch, self._transaction = batch, None
        try:
            yield
        finally:
            self.batch, self._transaction = previous, previous_tx

    def upload_texture(self, texture: spy.Texture, pixels) -> None:
        if self.batch is not None:
            self.batch.encoder.upload_texture_data(texture, 0, 0, pixels)
        else:
            texture.copy_from_numpy(pixels)
