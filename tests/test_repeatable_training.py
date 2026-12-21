# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""A fixed seed trains the same splats every time.

New splats used to take their slots from an atomic counter, so the order in which the GPU ran the
parents decided where each child went: every later step then saw the splats in another order. And new GPU
memory holds what was there before, so whatever training read before writing differed from run to run.
"""

from __future__ import annotations

import numpy as np
import pytest

from _gpu_testkit import exact_app_sums
from _pipeline_testkit import TestPipeline
from engine.backend.compute.fixed_point import fixed_point_format
from engine.config.config import AppearanceConfig, DensificationMode, DensifyConfig, StructureConfig
from engine.frontend.app import TrainingApplication
from engine.frontend.cli import build_parser
from engine.frontend.factory import TrainingPipeline

SPACING = 10.0          # parents sit this far apart on x; their children stay within a few units


def _u32(buffer, n: int) -> np.ndarray:
    return np.frombuffer(buffer.storage.to_numpy().tobytes(), dtype=np.uint32)[:n]


def _parents(p: TestPipeline, n: int) -> None:
    """Every third parent keeps, then a small one (clones) and a large one (splits)."""
    kind = np.arange(n) % 3
    scale = np.where(kind == 2, 0.5, 0.05).astype(np.float32)
    means = np.zeros((n, 3), np.float32)
    means[:, 0] = np.arange(n) * SPACING
    means[:, 2] = 3.0
    p.set_gaussians(means=means, log_scales=np.log(np.repeat(scale[:, None], 3, axis=1)),
                    rot_quats=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
                    opacities=np.full(n, 0.9, np.float32), color_logits=np.zeros((n, 3), np.float32))
    b, fmt = p.buffers, fixed_point_format(p.kernels.session)
    grows = np.zeros(p.max_splats, bool)
    grows[:n] = kind != 0
    b.densification.visibility_count.storage.copy_from_numpy(grows.astype(np.uint32))
    b.densification.grad_mean_2d_mag.storage.copy_from_numpy(grows.astype(fmt.dtype) * int(fmt.scale))
    if b.eta is not None:
        b.eta.n_total.storage.copy_from_numpy(grows.astype(np.uint32) * 10)
        b.eta.components["n_high"].storage.copy_from_numpy(grows.astype(np.uint32) * 10)
        # Split factors from 2x1x1 to 4x2x1, so parents ask for different numbers of slots.
        eta_x = np.zeros(p.max_splats, np.uint32)
        eta_y = np.zeros(p.max_splats, np.uint32)
        eta_x[:n] = (np.array([4.0, 9.0, 16.0])[np.arange(n) % 3] * 65536).astype(np.uint32)
        eta_y[:n] = (np.array([1.0, 4.0])[np.arange(n) % 2] * 65536).astype(np.uint32)
        b.eta.components["max_x"].storage.copy_from_numpy(eta_x)
        b.eta.components["max_y"].storage.copy_from_numpy(eta_y)


@pytest.mark.parametrize("sh_degree", [0, 3])
@pytest.mark.parametrize("mode", ["simple", "structure"])
def test_children_take_their_slots_in_parent_order(gpu_device, mode, sh_degree) -> None:
    """The k-th growing parent's children fill the tail right after those of the parents before it."""
    n = 30_000
    p = TestPipeline(device=gpu_device, width=64, height=64, max_splats=n * 4,
                     max_sort_pairs=1024, appearance_config=AppearanceConfig(sh_degree=sh_degree))
    _parents(p, n)
    if mode == "simple":
        p.simple_densifier.run(DensifyConfig(), grad_thresh=0.0, scale_thresh=0.2, allow_scale_prune=False)
    else:
        p.structure_densifier.densify(StructureConfig(dense_scale=0.2, grad_threshold=0.0, max_split_factor=4,
                                                      split_power=0.5, opacity_cap=0))
    p.runtime.wait_for_idle()

    action = _u32(p.buffers.densification.actions, n)
    if mode == "simple":
        growth = ((action == 1) | (action == 2)).astype(np.int64)
    else:
        s = p.buffers.structure
        factors = (_u32(s.split_factor_x, n).astype(np.int64) * _u32(s.split_factor_y, n)
                   * _u32(s.split_factor_z, n))
        growth = np.where(action == 2, 1, np.where(action == 1, factors - 1, 0))
    assert growth.sum() > n // 2
    owners = np.repeat(np.arange(n), growth)
    means = p.primitives.read()["mean"]
    assert len(means) == n + len(owners)
    np.testing.assert_array_equal(np.rint(means[n:, 0] / SPACING).astype(np.int64), owners)


@pytest.mark.parametrize("sh_degree", [0, 3])
@pytest.mark.parametrize("mode", ["simple", "structure"])
def test_a_densify_tick_repeats(gpu_device, mode, sh_degree) -> None:
    """The same splats, densified again from the same state, come out the same, SH coefficients too."""
    results = set()
    for _ in range(4):
        p = TestPipeline(device=gpu_device, width=64, height=64, max_splats=12_000,
                         max_sort_pairs=1024, appearance_config=AppearanceConfig(sh_degree=sh_degree))
        _parents(p, 3_000)
        if sh_degree:
            sh = p.buffers.sh
            rest = np.random.default_rng(1).standard_normal(3_000 * sh.feat_uints * 2).astype(np.float16)
            words = np.zeros(p.max_splats * sh.feat_uints, np.uint32)
            words[:rest.size // 2] = rest.view(np.uint32)
            p.buffers.sh.features_rest.storage.copy_from_numpy(words)
        if mode == "simple":
            p.simple_densifier.run(DensifyConfig(), grad_thresh=0.0, scale_thresh=0.2, allow_scale_prune=False)
        else:
            p.structure_densifier.densify(StructureConfig(dense_scale=0.2, grad_threshold=0.0, max_split_factor=4,
                                                          split_power=0.5, opacity_cap=0))
        p.runtime.wait_for_idle()
        count = p.primitives.count()
        rest = p.buffers.sh.features_rest.storage.to_numpy().tobytes()[:count * p.buffers.sh.feat_uints * 4] \
            if sh_degree else b""
        results.add(p.primitives.read().tobytes() + rest)
    assert len(results) == 1, f"{len(results)} different results from 4 runs of the same densify tick"


def test_the_last_free_slots_go_to_parents_in_index_order(gpu_device) -> None:
    """Ranked split families over budget (the quality presets): every parent asks for one slot with the same
    evidence, so all of them fall in the cutoff bin, and there is room for half. The first half by index gets it,
    not whichever parents the graphics card ran first."""
    n = 30_000
    p = TestPipeline(device=gpu_device, width=64, height=64, max_splats=n + n // 2, max_sort_pairs=1024)
    means = np.zeros((n, 3), np.float32)
    means[:, 0] = np.arange(n) * SPACING
    means[:, 2] = 3.0
    p.set_gaussians(means=means, log_scales=np.full((n, 3), np.log(0.5), np.float32),
                    rot_quats=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
                    opacities=np.full(n, 0.9, np.float32), color_logits=np.zeros((n, 3), np.float32))
    b, fmt = p.buffers, fixed_point_format(p.kernels.session)
    seen = np.zeros(p.max_splats, np.uint32)
    seen[:n] = 1
    b.densification.visibility_count.storage.copy_from_numpy(seen)
    b.densification.grad_mean_2d_mag.storage.copy_from_numpy(seen.astype(fmt.dtype) * int(fmt.scale))
    b.eta.n_total.storage.copy_from_numpy(seen * 10)
    b.eta.components["n_high"].storage.copy_from_numpy(seen * 10)
    b.eta.components["max_x"].storage.copy_from_numpy(seen * np.uint32(4 * 65536))   # a 2x1x1 split each
    p.structure_densifier.densify(StructureConfig(dense_scale=0.2, grad_threshold=0.0, max_split_factor=4,
                                                  split_power=0.5, opacity_cap=0, rank_split_families=True))
    p.runtime.wait_for_idle()
    assert p.primitives.count() == n + n // 2
    owners = np.rint(p.primitives.read()["mean"][n:, 0] / SPACING).astype(np.int64)
    np.testing.assert_array_equal(owners, np.arange(n // 2))


def _write_scene(root, views: int = 8, size: int = 256, points: int = 20_000):
    """A small textured scene: enough gradient for every densify tick to add thousands of splats."""
    import cv2

    rng = np.random.default_rng(7)
    sparse, images = root / "sparse" / "0", root / "images"
    sparse.mkdir(parents=True)
    images.mkdir()
    cameras, poses = ["# cameras"], ["# images"]
    for i in range(1, views + 1):
        cameras.append(f"{i} PINHOLE {size} {size} {size} {size} {size / 2} {size / 2}")
        poses.append(f"{i} 1 0 0 0 {0.2 * i} 0 0 {i} {i}.png")
        poses.append("0.0 0.0 -1")
        cv2.imwrite(str(images / f"{i}.png"),
                    cv2.GaussianBlur(rng.integers(0, 256, (size, size, 3), dtype=np.uint8), (3, 3), 0))
    (sparse / "cameras.txt").write_text("\n".join(cameras) + "\n")
    (sparse / "images.txt").write_text("\n".join(poses) + "\n")
    xyz = rng.uniform([-1.5, -0.6, 2.0], [0.3, 0.6, 3.0], (points, 3))
    rgb = rng.integers(0, 256, (points, 3))
    rows = ["# points"] + [f"{k} {x:.4f} {y:.4f} {z:.4f} {r} {g} {b} 0.5 0"
                           for k, ((x, y, z), (r, g, b)) in enumerate(zip(xyz, rgb, strict=True))]
    (sparse / "points3D.txt").write_text("\n".join(rows) + "\n")
    return root


def _train(device, scene, mode: DensificationMode, monkeypatch) -> tuple[bytes, bytes, int]:
    args = build_parser().parse_args([
        "--scene", str(scene), "--no-viewer", "--iters", "120", "--max-splats", "1000000",
        "--sh-degree", "1", "--seed", "3", "--eval-holdout-stride", "8", "--grad-thresh", "0.00005",
        "--no-evaluation", "--no-write-ground-truths", "--preview-every", "0",
        "--densify-mode", mode.value, "--densify-from", "10", "--densify-to", "110",
        "--densify-every", "25", "--sad-accum-every", "1", "--sad-structure-every", "25",
        # Loose gates, so each structure pass splits thousands of parents into up to 4x4x4 children.
        "--sad-tau-split", "0.2", "--sad-tau-prune", "1.0", "--sad-grad-threshold", "0",
        "--sad-max-split-factor", "4", "--sad-structure-min-opacity", "0", "--sad-freq-grad-threshold", "0",
    ])
    exact_app_sums(monkeypatch, device)
    monkeypatch.setattr("engine.frontend.app.create_training_device", lambda _args: device)
    monkeypatch.setattr("engine.frontend.app.available_bytes", lambda *_: None)
    monkeypatch.setattr("engine.frontend.factory.TrainingPipeline",
                        lambda **kwargs: TrainingPipeline(max_sort_pairs=1 << 20, **kwargs))
    app = TrainingApplication(args)
    app.prepare_training_context()
    try:
        app.build_training_loop().launch_training_loop()
        pipeline = app.pipeline
        pipeline.runtime.wait_for_idle()
        count = pipeline.primitives.count()
        sh = pipeline.buffers.sh
        rest = sh.features_rest.storage.to_numpy().tobytes()[:count * sh.feat_uints * 4]
        return pipeline.primitives.read().tobytes(), rest, count
    finally:
        app.runtime.artifacts.close_all()


@pytest.mark.parametrize("mode", [DensificationMode.SIMPLE, DensificationMode.STRUCTURE_AWARE])
def test_the_same_seed_trains_the_same_splats(gpu_device, mode, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    scene = _write_scene(tmp_path / "scene")
    first = _train(gpu_device, scene, mode, monkeypatch)
    second = _train(gpu_device, scene, mode, monkeypatch)
    assert first[2] > 6_000, "the densify ticks should have added thousands of splats"
    assert first[2] == second[2]
    assert first[0] == second[0], "the splats differ between two runs with the same seed"
    assert first[1] == second[1], "the SH coefficients differ between two runs with the same seed"


def _poison_new_buffers(monkeypatch, byte: int = 0xFF) -> None:
    """Fill every new device buffer with ``byte``: what another program or an earlier free may leave there."""
    import slangpy as spy

    create = spy.Device.create_buffer

    def create_buffer(self, *args, **kwargs):
        buffer = create(self, *args, **kwargs)
        if (kwargs.get("data") is None and buffer.size > 0
                and kwargs.get("memory_type", spy.MemoryType.device_local) == spy.MemoryType.device_local):
            buffer.copy_from_numpy(np.full(buffer.size, byte, np.uint8))
        return buffer

    monkeypatch.setattr(spy.Device, "create_buffer", create_buffer)


def test_memory_left_by_earlier_work_does_not_change_training(gpu_device, tmp_path, monkeypatch) -> None:
    """New GPU memory is not zero: it holds what was there before, which differs from run to run. Training read
    some of it before writing it (the 3D filter before its first computation), so a run now and then trained
    other splats from the same seed (#107)."""
    monkeypatch.chdir(tmp_path)
    scene = _write_scene(tmp_path / "scene")
    clean = _train(gpu_device, scene, DensificationMode.STRUCTURE_AWARE, monkeypatch)
    _poison_new_buffers(monkeypatch)
    poisoned = _train(gpu_device, scene, DensificationMode.STRUCTURE_AWARE, monkeypatch)
    assert clean[2] == poisoned[2]
    assert clean[0] == poisoned[0], "leftover memory changed the splats"
    assert clean[1] == poisoned[1], "leftover memory changed the SH coefficients"
