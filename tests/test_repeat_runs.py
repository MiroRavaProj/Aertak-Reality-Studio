# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Trainings one after another in one process, as a survey trains its tiles (#151).

On an M5 Max the third tile faulted at its first wait (a GPU address fault), while the same tile trained in a new
process. The first and the third tile kept their photos and structure fields on the GPU, the second streamed them:
these runs do the same, and each must train, leave nothing of itself behind and give the memory back.
"""

from __future__ import annotations

import weakref

import pytest

from engine.backend.platform import query_video_memory
from engine.frontend.app import TrainingApplication
from engine.frontend.cli import build_parser
from test_repeatable_training import _write_scene

pytestmark = pytest.mark.gpu

MIB = 1 << 20


def test_runs_after_a_streamed_run_train_and_give_their_memory_back(gpu_device, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    scene = _write_scene(tmp_path / "scene")
    args = build_parser().parse_args([
        "--scene", str(scene), "--no-viewer", "--iters", "60", "--max-splats", "200000", "--seed", "3",
        "--eval-holdout-stride", "8", "--no-write-ground-truths", "--preview-every", "0",
        "--densify-mode", "structure_aware", "--densify-from", "10", "--densify-to", "50", "--densify-every", "20",
        "--dead-weight", "0",   # main's floor of 0.02 prunes most of this small scene at its second tick
    ])
    monkeypatch.setattr("engine.frontend.app.create_training_device", lambda _args: gpu_device)
    monkeypatch.setattr("engine.frontend.app.available_bytes", lambda *_: None)
    app = TrainingApplication(args)
    app._create_device()
    left = []
    for residency in ("gpu", "stream", "gpu", "gpu"):
        app.args.image_residency = residency
        app._begin_repeat_run()
        app.prepare_run(scene)
        assert app._stream_targets == (residency == "stream")
        assert len(app.structure_textures) > 0
        app.run_training_and_post(hold_viewer=False)
        assert app.pipeline.primitives.count() > 20_000, "the densify ticks should have added splats"
        pipeline = weakref.ref(app.pipeline)
        app._release_run_resources()
        assert pipeline() is None, "the run's pipeline outlived its release"
        measured = query_video_memory(gpu_device.info.adapter_name)
        if measured is not None:
            left.append(measured[1])
    if left:
        assert max(left) - left[0] < 64 * MIB, f"MiB left after each run: {[round(b / MIB) for b in left]}"
