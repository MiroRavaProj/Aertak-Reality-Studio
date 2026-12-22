# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""No kernel writes past the end of a buffer (#151).

Vulkan and Direct3D 12 drop such a write, so nothing shows there. Metal does not: the write lands in whatever lies
behind the buffer, or faults. Clearing the gradients ran over the room for every splat, also in the ten buffers the
fused step keeps at one element: with room for 3 million splats, 12 MB of zeros past the end of each, right after the
first splats were written. Here every buffer of the pipeline gets a tail of known bytes, which must still be there
after a training with its densify ticks.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import slangpy as spy

from engine.backend.memory import arena, budget, buffers
from engine.config.config import DensificationMode
from engine.frontend.app import TrainingApplication
from engine.frontend.cli import build_parser
from engine.frontend.factory import TrainingPipeline
from test_repeatable_training import _write_scene

pytestmark = pytest.mark.gpu

TAIL = 4096


class _Tails:
    """Gives every buffer of the pipelines built from now on ``TAIL`` more bytes than it asked for, all ``byte``."""

    def __init__(self, monkeypatch, byte: int) -> None:
        self.byte, self.made = byte, []
        complete, commit = buffers._Alloc.complete, arena.ArenaCommitter.commit

        def make(device, dtype, shape, label, usage):
            element = spy.Tensor.empty(device, shape=(1,), dtype=dtype, usage=usage).dtype
            size = math.prod(shape) * int(element.buffer_layout.reflection.stride)
            buffer = device.create_buffer(size=size + TAIL, usage=usage, label=label)
            self.made.append((label, buffer, size))
            return spy.Tensor(storage=buffer, dtype=element, shape=tuple(shape))

        def complete_with_tails(alloc, commands):
            complete(alloc, commands)   # clears whole buffers, tails too
            created = {id(b) for b in alloc.created}
            with commands.recording("tails"):
                for _, buffer, size in self.made:
                    if id(buffer) in created:
                        commands.batch.encoder.upload_buffer_data(buffer, size, np.full(TAIL, byte, np.uint8))

        def commit_without_tail(committer, dst, live_count, *, nbytes=None, **kwargs):
            if nbytes is None:   # the whole buffer, as it asked for it
                nbytes = dst.storage.size - TAIL
            commit(committer, dst, live_count, nbytes=nbytes, **kwargs)

        monkeypatch.setattr(buffers, "_make_labeled_tensor", make)
        monkeypatch.setattr(buffers._Alloc, "complete", complete_with_tails)
        monkeypatch.setattr(arena.ArenaCommitter, "commit", commit_without_tail)

    def changed(self) -> list[str]:
        return [label for label, buffer, size in self.made
                if (buffer.to_numpy().view(np.uint8).reshape(-1)[size:] != self.byte).any()]


@pytest.mark.parametrize("room", [600_000, 3_000_000, 6_000_000])
def test_the_first_splats_arrive_whole(gpu_device, room) -> None:
    """Setting up a training leaves the splats it was given as they were. On an M5 Max a run started with thousands
    of them zeroed: a zero rotation projects to a splat over the whole picture. Only a graphics card that lets a
    write past an end land can fail here, and only when the splats lie behind that buffer."""
    n = 457_061
    free = budget.available_bytes(0, gpu_device.info.adapter_name)
    if free is not None and free < 600 * room:
        pytest.skip(f"needs {600 * room / budget.GIB:.1f} GiB free on the graphics card, {free / budget.GIB:.1f} GiB is")
    rng = np.random.default_rng(151)
    means = rng.uniform(1.0, 9.0, (n, 3)).astype(np.float32)
    log_scales = rng.uniform(-4.0, -1.0, (n, 3)).astype(np.float32)
    rot_quats = np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1))
    for _ in range(3):
        pipeline = None   # one at a time in memory
        pipeline = TrainingPipeline(
            gpu_device, 640, 360, room, 2_000_000, fused_step=True, densify_mode=DensificationMode.STRUCTURE_AWARE,
            initial_state=dict(means=means, log_scales=log_scales, rot_quats=rot_quats,
                               opacities=np.full(n, 0.1, np.float32), color_logits=np.ones((n, 3), np.float32)))
        assert pipeline.fused_step
        records = pipeline.primitives.read()
        zeroed = int((records["rot_quat"] == 0).all(axis=1).sum())
        splats = pipeline.buffers.primitive.values.storage.device_address
        ahead = [splats - pipeline.buffers.gradients.params[name].storage.device_address
                 for name in buffers.GRAD_GEOMETRY_COMPONENTS]
        print(f"[ends] room {room:,}: {len(records):,} splats, {zeroed:,} zeroed; the one-element gradients lie "
              f"{min(ahead):,} to {max(ahead):,} bytes ahead of them, a clear over the room is "
              f"{room * pipeline.buffers.gradients.params['mean_x'].storage.size:,} long", flush=True)
        assert len(records) == n and zeroed == 0
        assert (records["mean"] == means).all() and (records["log_scale"] == log_scales).all()


@pytest.mark.parametrize("mode", [DensificationMode.SIMPLE, DensificationMode.STRUCTURE_AWARE])
def test_a_training_writes_nothing_past_the_end_of_its_buffers(gpu_device, mode, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    tails = _Tails(monkeypatch, 0xA5)
    args = build_parser().parse_args([
        "--scene", str(_write_scene(tmp_path / "scene")), "--no-viewer", "--iters", "70", "--max-splats", "60000",
        "--max-sort-pairs", "2000000", "--sh-degree", "1", "--seed", "3", "--no-evaluation",
        "--no-write-ground-truths", "--preview-every", "0", "--densify-mode", mode.value, "--grad-thresh", "0.00005",
        "--densify-from", "10", "--densify-to", "55", "--densify-every", "20", "--reset-every", "60", "--morton-every", "25",
        "--sad-accum-every", "1", "--sad-structure-every", "20", "--sad-tau-split", "0.2", "--sad-tau-prune", "1.0",
        "--sad-grad-threshold", "0", "--sad-max-split-factor", "4", "--sad-structure-min-opacity", "0",
        "--sad-freq-grad-threshold", "0",
        "--dead-weight", "0"])   # main's floor of 0.02 prunes most of this small scene
    monkeypatch.setattr("engine.frontend.app.create_training_device", lambda _args: gpu_device)
    monkeypatch.setattr("engine.frontend.app.available_bytes", lambda *_: None)
    app = TrainingApplication(args)
    app.prepare_training_context()
    try:
        app.pipeline.runtime.wait_for_idle()
        assert app.pipeline.fused_step and len(tails.made) > 50
        assert tails.changed() == [], "written past their end while the pipeline was set up"
        started = app.pipeline.primitives.count()
        app.build_training_loop().launch_training_loop()
        app.pipeline.runtime.wait_for_idle()
        assert app.pipeline.primitives.count() > started, "the densify ticks should have added splats"
        assert tails.changed() == [], "written past their end while training"
    finally:
        app.runtime.artifacts.close_all()
