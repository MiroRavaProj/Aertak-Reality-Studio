# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""What a short training holds just before its second densify tick, printed for comparison across backends (#151).

GitHub's Mac pruned 78% of this scene's splats by their peak at that tick, where Vulkan pruned none. This trains
the scene of test_repeat_runs.py to the step before, prints the spread of every value the dead-splat test and
the densify ticks read (opacity, peak, last rendered step, screen gradient, visibility) and checks they are
finite. Run with -s on two backends and compare the lines.
"""

from __future__ import annotations

import numpy as np
import pytest

from engine.backend.compute.fixed_point import fixed_point_format
from engine.frontend.app import TrainingApplication
from engine.frontend.cli import build_parser
from test_repeatable_training import _write_scene

pytestmark = pytest.mark.gpu


def _spread(name: str, values: np.ndarray) -> str:
    values = np.asarray(values, np.float64)
    finite = np.isfinite(values)
    shown = values[finite] if finite.any() else np.zeros(1)
    p = np.percentile(shown, (0, 10, 50, 90, 100))
    return (f"[state] {name}: n {values.size}, not finite {int((~finite).sum())}, "
            f"min/p10/p50/p90/max {p[0]:.4g}/{p[1]:.4g}/{p[2]:.4g}/{p[3]:.4g}/{p[4]:.4g}, "
            f"zero {int((values == 0).sum())}")


def test_the_state_before_the_second_densify_tick_is_finite(gpu_device, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    scene = _write_scene(tmp_path / "scene")
    args = build_parser().parse_args([
        "--scene", str(scene), "--no-viewer", "--iters", "29", "--max-splats", "200000", "--seed", "3",
        "--eval-holdout-stride", "8", "--no-write-ground-truths", "--preview-every", "0", "--no-evaluation",
        "--densify-mode", "structure_aware", "--densify-from", "10", "--densify-to", "50", "--densify-every", "20",
        "--dead-splat-stats",
    ])
    monkeypatch.setattr("engine.frontend.app.create_training_device", lambda _args: gpu_device)
    monkeypatch.setattr("engine.frontend.app.available_bytes", lambda *_: None)
    app = TrainingApplication(args)
    app._create_device()
    app.prepare_run(scene)
    app.run_training_and_post(hold_viewer=False)
    pipeline = app.pipeline
    pipeline.runtime.wait_for_idle()
    records = pipeline.primitives.read()
    n = records.shape[0]
    tracker = pipeline.peak
    tracker.rebase_now(pipeline.iteration)
    peaks, last = tracker.read(n)
    tracking = pipeline.buffers.densification
    fmt = fixed_point_format(pipeline.kernels.session)
    grad = tracking.grad_mean_2d_mag.storage.to_numpy().view(fmt.dtype)[:n].astype(np.float64) / fmt.scale
    visible = tracking.visibility_count.storage.to_numpy().view(np.uint32)[:n]
    lines = [f"[state] step {pipeline.iteration}, {n:,} splats, sums {fmt.dtype.__name__} at scale {fmt.scale:g}",
             _spread("opacity", 1.0 / (1.0 + np.exp(-records["opacity"].astype(np.float64)))),
             _spread("peak", peaks), _spread("last rendered", last), _spread("screen gradient", grad),
             _spread("visibility", visible), _spread("log scale", records["log_scale"]),
             _spread("mean", records["mean"])]
    print("\n".join(lines), flush=True)
    for field in ("mean", "log_scale", "rot_quat", "opacity", "sh0"):
        assert np.isfinite(records[field]).all(), f"{field} is not finite"
    assert np.isfinite(peaks).all() and np.isfinite(grad).all()
