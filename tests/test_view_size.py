# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The view-relative size limit per splat (#71): the view size, the soft hinge in adamStep, the hard clip on
densify ticks, the settings and flags, and the debug statistics.

The CPU tests pin the Python mirror of common/view_size.slang against the analytic angle, the hinge and clip
rules, the config and the CLI. The GPU tests dispatch the kernels on a known state: projection_backward keeps
the nearest rendering camera, Adam folds and resets it, the hinge matches its formula and does nothing under
the limit, the clip shrinks a splat (and its children inherit the new size), everything at off leaves a step
bit-identical, and a synthetic splat 1 m in front of a camera is brought under the limit within 200 steps.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

from engine.backend.compute.device import SHADERS_DIR
from engine.backend.densify.view_size import (
    THRESHOLDS,
    clip_opacity,
    clip_shrink,
    distances_from_bits,
    extent_radius,
    format_view_size_statistics,
    hinge_push,
    view_size_at,
    view_size_statistics,
)
from engine.backend.memory.buffers import VIEW_DISTANCE_UNSEEN
from engine.backend.optimize.adam import view_size_adam_fields
from engine.config.config import ViewSizeConfig
from engine.config.resolve import RunConfig
from engine.frontend.cli import build_parser
from engine.frontend.settings import SETTINGS_MAP, TrainingSetup



def _bits(distance: float) -> int:
    return int(np.float32(distance).view(np.uint32))


# --- CPU: the view size ---------------------------------------------------------------------------

@pytest.mark.parametrize("radius, distance", [(0.01, 100.0), (0.5, 3.0), (1.0, 1.5), (2.0, 2.0001)])
def test_view_size_is_tan_of_half_the_angle(radius: float, distance: float) -> None:
    """Outside the sphere: tan(theta / 2) with sin(theta) = R / d."""
    expected = math.tan(math.asin(radius / distance) / 2.0)
    assert view_size_at(radius, distance) == pytest.approx(expected, rel=1e-6)


def test_view_size_inside_tangent_and_far() -> None:
    assert view_size_at(2.0, 1.0) == 1.0                    # the camera is inside the splat
    assert view_size_at(1.0, 1.0) == 1.0                    # tangent: theta = 90 degrees
    assert view_size_at(1.0, 1.0 + 1e-9) == pytest.approx(1.0, abs=1e-4)   # continuous there
    assert view_size_at(0.0, 5.0) == 0.0
    # Far: R / (2 d), the same for every image size and field of view.
    assert view_size_at(1e-3, 10.0) == pytest.approx(1e-3 / 20.0, rel=1e-6)
    # Monotonic in d, so the nearest camera gives the largest view size.
    d = np.linspace(1.01, 50.0, 200)
    assert np.all(np.diff(view_size_at(1.0, d)) < 0.0)


def test_extent_radius_reaches_one_over_255() -> None:
    log_scales = np.log(np.array([[0.1, 0.4, 0.2]]))
    logit = np.array([2.0])
    alpha = 1.0 / (1.0 + math.exp(-2.0))
    radius = extent_radius(log_scales, logit)[0]
    # At distance R along the largest axis the Gaussian times alpha is 1/255.
    assert alpha * math.exp(-0.5 * (radius / 0.4) ** 2) == pytest.approx(1.0 / 255.0, rel=1e-9)
    # Fainter than 1/255: no extent at all.
    assert extent_radius(log_scales, np.array([-8.0]))[0] == 0.0


def test_hinge_is_a_no_op_under_the_limit() -> None:
    log_scales = np.log([0.01, 0.02, 0.005])
    assert view_size_at(extent_radius(log_scales, np.float64(1.0))[0], 10.0) < 0.3
    assert np.all(hinge_push(log_scales, 1.0, 10.0, limit=0.3, penalty=1.0) == 0.0)
    # Over it, but no penalty: nothing either.
    assert np.all(hinge_push(log_scales, 1.0, 0.05, limit=0.3, penalty=0.0) == 0.0)


def test_hinge_pushes_the_largest_axis_most() -> None:
    log_scales = np.log([0.5, 0.25, 0.05])
    push = hinge_push(log_scales, 2.0, 1.0, limit=0.1, penalty=2.0)
    rho = view_size_at(extent_radius(log_scales, np.float64(2.0))[0], 1.0)
    assert push[0] == pytest.approx(2.0 * math.log2(rho / 0.1))
    np.testing.assert_allclose(push[1:] / push[0], [0.25, 0.01], rtol=1e-12)   # exp(2 (l_a - l_max))


def test_clip_and_its_opacity_rule() -> None:
    assert clip_shrink(0.2, 0.3, 1.5) == 0.0
    assert clip_shrink(0.36, 0.3, 1.5) == pytest.approx(math.log(1.2))
    assert clip_shrink(0.9, 0.3, 1.5) == pytest.approx(math.log(1.5))
    assert clip_shrink(0.9, 0.3, 1.0) == 0.0
    shrink = math.log(1.5)
    assert clip_opacity(0.0, shrink) == pytest.approx(3.0 * shrink)
    assert clip_opacity(4.5, shrink) == 5.0          # up, but not beyond 5
    assert clip_opacity(7.0, shrink) == 7.0          # already above 5: kept


def test_shader_mirrors_the_python_formulas() -> None:
    text = (SHADERS_DIR / "common/view_size.slang").read_text(encoding="utf-8")
    assert "d > R ? R / (d + sqrt((d - R) * (d + R))) : 1.0" in text
    assert "s_max * sqrt(2.0 * log(max(255.0 * sigmoid(logit_opacity), 1.0)))" in text
    assert "penalty * log2(rho / limit) * exp(2.0 * (log_scale - l_max))" in text
    assert re.search(r"VIEW_DISTANCE_UNSEEN\s*=\s*0xFFFFFFFFu", text)
    assert VIEW_DISTANCE_UNSEEN == 0xFFFFFFFF
    clip = (SHADERS_DIR / "densify/view_size.slang").read_text(encoding="utf-8")
    assert "log(min(rho / limit, max_factor))" in clip
    assert "min(g.opacity + 3.0 * shrink, max(g.opacity, 5.0))" in clip


def test_new_shader_code_needs_no_fixed_point_or_64_bit_atomics() -> None:
    """The INT32 fixed-point build compiles it unchanged: no fixed_t, no 64-bit types."""
    for name in ("common/view_size.slang", "densify/view_size.slang"):
        code = re.sub(r"//[^\n]*", "", (SHADERS_DIR / name).read_text(encoding="utf-8"))
        assert "fixed_t" not in code and not re.search(r"(int|uint)64|64_t|double", code), name


def test_adam_config_fields_match_the_shader() -> None:
    """AdamConfig in adam.slang and the fields AdamOptimizer sends change together."""
    text = (SHADERS_DIR / "optimizers/adam.slang").read_text(encoding="utf-8")
    body = re.search(r"struct AdamConfig\s*\{(.*?)\};", text, re.S).group(1)
    fields = re.findall(r"^\s*(?:float|uint)\s+(\w+);", body, re.M)
    sent = set(view_size_adam_fields(ViewSizeConfig(limit=0.3)))
    assert sent <= set(fields)
    assert fields[-4:] == ["view_size_track", "view_size_limit", "view_size_penalty", "view_size_coupled"]


# --- CPU: config, settings, flags ----------------------------------------------------------------

def test_off_by_default_and_every_off_value_sends_zeros() -> None:
    off = {"view_size_track": 0, "view_size_limit": 0.0, "view_size_penalty": 0.0, "view_size_coupled": 0}
    assert view_size_adam_fields(None) == off
    assert view_size_adam_fields(ViewSizeConfig()) == off
    config = ViewSizeConfig()
    assert not config.enabled and not config.tracked
    assert config.hinge_penalty == 0.0 and config.clip_factor == 1.0
    # Statistics only: the distances are kept, the parameters are not touched.
    stats = view_size_adam_fields(ViewSizeConfig(stats=True))
    assert stats == {**off, "view_size_track": 1}
    # The limit on with no penalty: no hinge.
    assert view_size_adam_fields(ViewSizeConfig(limit=0.3, penalty=0.0))["view_size_limit"] == 0.0


def test_on_sends_the_hinge() -> None:
    fields = view_size_adam_fields(ViewSizeConfig(limit=0.2, penalty=1.5, hinge="coupled"))
    assert fields == {"view_size_track": 1, "view_size_limit": pytest.approx(0.2),
                      "view_size_penalty": 1.5, "view_size_coupled": 1}
    config = ViewSizeConfig(limit=0.1, clip=1.1)
    assert config.tracked and config.clip_factor == pytest.approx(1.1)
    assert ViewSizeConfig(limit=0.1, clip=1.0).clip_factor == 1.0
    with pytest.raises(ValueError):
        ViewSizeConfig(hinge="sideways")


def test_flags_reach_the_run_config() -> None:
    default = RunConfig.from_args(build_parser().parse_args([]), 1.0).view_size
    # The default: 0.3, the hinge in the gradient, the clip raising opacity.
    assert default == ViewSizeConfig(limit=0.3, hinge="coupled", clip_opacity=True)
    off = RunConfig.from_args(build_parser().parse_args(["--max-view-size", "0"]), 1.0).view_size
    assert not off.enabled and not off.tracked
    on = RunConfig.from_args(build_parser().parse_args(
        ["--max-view-size", "0.1", "--view-size-penalty", "2", "--view-size-clip", "1.1",
         "--view-size-hinge", "coupled", "--view-size-clip-opacity", "--view-size-stats"]), 526.0).view_size
    assert on == ViewSizeConfig(limit=0.1, penalty=2.0, clip=1.1, hinge="coupled", clip_opacity=True,
                                stats=True)
    # No length in it: the scene extent does not change it.
    assert RunConfig.from_args(build_parser().parse_args(["--max-view-size", "0.1"]), 1.0).view_size.limit \
        == RunConfig.from_args(build_parser().parse_args(["--max-view-size", "0.1"]), 1e4).view_size.limit


def test_settings_are_listed_and_old_setups_read() -> None:
    limit, penalty, clip = (SETTINGS_MAP[name] for name in ("max_view_size", "view_size_penalty",
                                                            "view_size_clip"))
    assert (limit.flag, limit.default, limit.group) == ("--max-view-size", 0.3, "densify")
    assert (penalty.flag, penalty.default) == ("--view-size-penalty", 1.0)
    assert (clip.flag, clip.default) == ("--view-size-clip", 1.5)
    assert limit.about and penalty.about and clip.about
    setup = TrainingSetup({"sh_degree": 3})          # saved before these settings existed: today's default
    assert setup.get("max_view_size") == 0.3
    assert TrainingSetup({"max_view_size": 0.0}).get("max_view_size") == 0.0
    assert TrainingSetup({"max_view_size": -1.0}).get("max_view_size") == 0.0


# --- CPU: the statistics -------------------------------------------------------------------------

def test_statistics_count_and_weigh_the_oversize_splats() -> None:
    log_scales = np.log(np.array([[0.01] * 3, [0.2] * 3, [0.5] * 3, [0.5] * 3]))
    logits = np.array([2.0, 2.0, 2.0, 2.0])
    bits = np.array([_bits(10.0), _bits(1.0), _bits(1.0), VIEW_DISTANCE_UNSEEN], np.uint32)
    distance = distances_from_bits(bits)
    assert distance[0] == pytest.approx(10.0) and np.isnan(distance[3])

    stats = view_size_statistics(log_scales, logits, bits)
    rho = view_size_at(extent_radius(log_scales[:3], logits[:3]), distance[:3])
    assert stats["splats"] == 4 and stats["seen"] == 3
    assert stats["max"] == pytest.approx(rho.max())
    for t in THRESHOLDS:
        hit = rho > t
        assert stats["over"][t]["count"] == int(hit.sum())
        assert stats["over"][t]["share"] == pytest.approx(hit.sum() / 3)
        assert stats["over"][t]["area_share"] == pytest.approx((rho[hit] ** 2).sum() / (rho ** 2).sum())
    line = format_view_size_statistics(700, stats)
    assert line.startswith("[view-size-stats] step 700: 3 of 4 splats seen")

    empty = view_size_statistics(np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.uint32))
    assert empty["seen"] == 0 and all(o["share"] == 0.0 for o in empty["over"].values())


# --- GPU ---------------------------------------------------------------------------------------------

def _pipeline(gpu_device, view_size: ViewSizeConfig | None, *, size: int = 32, max_splats: int = 16,
              slang_session=None):
    from _pipeline_testkit import TestPipeline
    from engine.config.config import LossConfig

    return TestPipeline(device=gpu_device, width=size, height=size, max_splats=max_splats,
                        loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
                        view_size_config=view_size, slang_session=slang_session)


def _splats(p, means, scales, logits=None, colour=0.0) -> None:
    n = len(means)
    p.set_primitive_from_numpy(
        means=np.asarray(means, np.float32),
        log_scales=np.log(np.asarray(scales, np.float32).reshape(n, 3)),
        rot_quats=np.tile(np.float32([1, 0, 0, 0]), (n, 1)),
        opacities=np.full(n, 0.9, np.float32),
        color_logits=np.full((n, 3), colour, np.float32))
    if logits is not None:
        records = p.primitives.read()
        records["opacity"][:n] = logits
        p.primitives.write(records)


def _u32(buffer) -> np.ndarray:
    return np.frombuffer(buffer.storage.to_numpy().tobytes(), dtype=np.uint32)


def _camera(size: int = 32, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0)):
    from engine.data.dataset import simple_camera
    return simple_camera(size, size, eye=eye, target=target, fovy_degrees=60.0)


def _dispatch_adam(p, cfg_extra: dict, *, lr_scale: float = 1e-2) -> None:
    from engine.backend.optimize.adam import AdamOptimizer

    cfg = {"lr_mean": 0.0, "lr_scale": lr_scale, "lr_rot": 0.0, "lr_opacity": 0.0, "lr_color": 0.0,
           "bias_correction1": 0.1, "bias_correction2": 0.001, "step": 1, **cfg_extra}
    p.commands.dispatch(p.kernels.kernel(*AdamOptimizer.KERNELS["adam"]), "adam",
        thread_count=[p.max_splats, 1, 1],
        gaussians=p.buffers.primitive.values.storage,
        adam_state=p.buffers.adam.state.storage,
        num_gaussians_counter=p.buffers.primitive.active_count.storage,
        **p.buffers.gradients.param_kwargs(),
        cluster_visible=p.buffers.raster.cluster_visible.storage,
        **p.optimizer.view_size_kwargs(),
        last_rendered=p.buffers.densification.last_rendered.storage,
        **p.optimizer.mean_noise_kwargs(),
        cfg=cfg, pixels_per_step=float(p.width * p.height))
    p.runtime.wait_for_idle()


def _prime(p, distances) -> None:
    """Zero gradients and moments, all clusters visible, and this step's nearest distances."""
    p.optimizer.clear_state()
    p.optimizer.zero_grad()
    visible = p.buffers.raster.cluster_visible.storage
    visible.copy_from_numpy(np.ones(visible.size // 4, np.uint32))
    step = np.full(p.max_splats, VIEW_DISTANCE_UNSEEN, np.uint32)
    step[:len(distances)] = [VIEW_DISTANCE_UNSEEN if d is None else _bits(d) for d in distances]
    p.buffers.densification.view_distance.storage.copy_from_numpy(step)
    p.buffers.densification.view_distance_window.storage.copy_from_numpy(
        np.full(p.max_splats, VIEW_DISTANCE_UNSEEN, np.uint32))
    p.runtime.wait_for_idle()


def _masked_target(p) -> None:
    """A photo masked out everywhere (alpha 0, not sky): no photo gradient at all, but the splats render."""
    p.targets.select(p.targets.pack(np.zeros((p.height, p.width, 4), np.float32)))


def _log_scales(p, n: int) -> np.ndarray:
    return p.primitives.read()["log_scale"][:n].astype(np.float64)


def test_allocation_is_measured_with_the_view_distances(gpu_device) -> None:
    """Two uint per splat when the run tracks them, one element each when it does not."""
    from engine.backend.render.pipeline import _module_for_reflection, estimate_pipeline_bytes

    module = _module_for_reflection(gpu_device)
    shape = dict(max_splats=100_000, width=64, height=64, sh_degree=0)
    off = estimate_pipeline_bytes(module, **shape)
    on = estimate_pipeline_bytes(module, tracking={"view_size": True}, **shape)
    assert on - off == 2 * 4 * (100_000 - 1)
    p = _pipeline(gpu_device, ViewSizeConfig(limit=0.3), max_splats=64)
    assert p.buffers.densification.view_distance.storage.size == 64 * 4
    assert _pipeline(gpu_device, None).buffers.densification.view_distance.storage.size == 4


def test_a_step_keeps_the_nearest_rendering_camera(gpu_device) -> None:
    """projection_backward writes the distance of every splat the view rendered; Adam folds it into the
    window and resets it. A splat behind the camera is not seen."""
    from engine.config.config import AdamLRs

    p = _pipeline(gpu_device, ViewSizeConfig(stats=True))
    _splats(p, [[0.1, 0.0, 3.0], [0.0, 0.2, 2.0], [0.0, 0.0, -4.0]], [0.1] * 9)
    p.targets.set_image(np.full((32, 32, 3), 0.3, np.float32))
    p.train_step(_camera(), lrs=AdamLRs())
    p.train_step(_camera(eye=(0.0, 0.0, 1.0), target=(0.0, 0.0, 2.0)), lrs=AdamLRs())
    p.runtime.wait_for_idle()

    assert np.all(_u32(p.buffers.densification.view_distance)[:3] == VIEW_DISTANCE_UNSEEN)
    window = distances_from_bits(_u32(p.buffers.densification.view_distance_window)[:3])
    means = p.primitives.read()["mean"][:3].astype(np.float64)
    # The second camera, 1 unit nearer, is the nearest for both splats in front.
    np.testing.assert_allclose(window[:2], np.linalg.norm(means[:2] - [0.0, 0.0, 1.0], axis=1), rtol=1e-3)
    assert np.isnan(window[2])

    # A new densify window forgets them.
    p.densify_stats.clear()
    p.runtime.wait_for_idle()
    assert np.all(_u32(p.buffers.densification.view_distance_window)[:3] == VIEW_DISTANCE_UNSEEN)


def test_decoupled_hinge_matches_its_formula_and_leaves_the_moments(gpu_device) -> None:
    """With no photo gradient Adam does not move the scales; the hinge moves them by exactly
    lr * P * log2(r / limit) * exp(2 (l_a - l_max)), and the moments stay zero."""
    limit, penalty, lr = 0.3, 1.5, 1e-2
    p = _pipeline(gpu_device, ViewSizeConfig(limit=limit, penalty=penalty))
    scales = [[0.5, 0.25, 0.1], [0.01, 0.01, 0.01], [0.5, 0.5, 0.5]]
    _splats(p, [[0, 0, 1.0], [0, 0, 1.0], [0, 0, 5.0]], scales)
    _prime(p, [1.0, 1.0, None])        # the third is over the limit, but no camera rendered it
    before = _log_scales(p, 3)
    logit = float(p.primitives.read()["opacity"][0])
    _dispatch_adam(p, view_size_adam_fields(p.view_size_config), lr_scale=lr)

    after = _log_scales(p, 3)
    expected = before[0] - lr * hinge_push(before[0], logit, 1.0, limit, penalty)
    np.testing.assert_allclose(after[0], expected, rtol=0, atol=2e-6)
    assert np.all(after[0] < before[0])
    assert np.array_equal(after[1:], before[1:])          # under the limit, and not rendered
    adam = np.frombuffer(p.buffers.adam.state.storage.to_numpy().tobytes(), np.float32)
    if adam.size >= 28 * p.max_splats:                    # fp32 moments: log-scale m, v are floats 6:12
        assert np.all(adam.reshape(-1, 28)[:3, 6:12] == 0.0)
    # Adam folded the distances into the window and reset the step's.
    window = _u32(p.buffers.densification.view_distance_window)[:3]
    assert list(window) == [_bits(1.0), _bits(1.0), VIEW_DISTANCE_UNSEEN]
    assert np.all(_u32(p.buffers.densification.view_distance)[:3] == VIEW_DISTANCE_UNSEEN)


def test_coupled_hinge_goes_through_the_moments(gpu_device) -> None:
    p = _pipeline(gpu_device, ViewSizeConfig(limit=0.3, hinge="coupled"))
    _splats(p, [[0, 0, 1.0]], [0.5, 0.25, 0.1])
    _prime(p, [1.0])
    before = _log_scales(p, 1)
    _dispatch_adam(p, view_size_adam_fields(p.view_size_config))
    assert np.all(_log_scales(p, 1) < before)
    adam = np.frombuffer(p.buffers.adam.state.storage.to_numpy().tobytes(), np.float32)
    if adam.size >= 28 * p.max_splats:
        assert np.all(adam.reshape(-1, 28)[0, 6:9] > 0.0)   # first moments of the log-scales


def test_every_off_value_leaves_the_adam_step_bit_identical(gpu_device) -> None:
    """Fields left out (older callers), all zero, tracking only, or a limit with penalty 0: the same bytes."""
    from engine.backend.compute.fixed_point import fixed_point_format

    variants = ({}, view_size_adam_fields(None), view_size_adam_fields(ViewSizeConfig(stats=True)),
                view_size_adam_fields(ViewSizeConfig(limit=0.3, penalty=0.0)))
    results = set()
    for extra in variants:
        p = _pipeline(gpu_device, ViewSizeConfig(stats=True))
        _splats(p, [[0, 0, 1.0], [0.2, 0, 2.0], [0, 0.3, 4.0], [0, 0, 1.5]], [0.5] * 12)
        _prime(p, [1.0, 2.0, None, 1.5])
        fmt = fixed_point_format(p.slang_session)
        rng = np.random.default_rng(3)
        for buffer in p.buffers.gradients.params.values():
            fixed = np.zeros(p.max_splats, dtype=fmt.dtype)
            fixed[:4] = np.round(rng.uniform(-0.5, 0.5, 4) * fmt.scale).astype(fmt.dtype)
            buffer.storage.copy_from_numpy(fixed)
        _dispatch_adam(p, extra)
        results.add(p.buffers.primitive.values.storage.to_numpy().tobytes()
                    + p.buffers.adam.state.storage.to_numpy().tobytes())
    assert len(results) == 1


def test_tracking_only_trains_like_off(gpu_device) -> None:
    """--view-size-stats keeps the distances and changes nothing else."""
    from _gpu_testkit import exact_sums
    from engine.config.config import AdamLRs

    models = []
    for config in (None, ViewSizeConfig(stats=True)):
        p = _pipeline(gpu_device, config, slang_session=exact_sums(gpu_device))
        _splats(p, [[0.1, 0.0, 1.5], [-0.2, 0.1, 2.5]], [0.3] * 6, colour=0.5)
        p.targets.set_image(np.full((32, 32, 3), 0.2, np.float32))
        for _ in range(10):
            p.train_step(_camera(), lrs=AdamLRs())
        p.runtime.wait_for_idle()
        models.append(np.frombuffer(p.buffers.primitive.values.storage.to_numpy().tobytes(), np.float32)
                      .reshape(-1, 14)[:2].copy())
    np.testing.assert_allclose(models[0], models[1], rtol=1e-5, atol=1e-6)


def _simulate_hinge(log_scales, logit: float, distance: float, limit: float, penalty: float, lr: float,
                    steps: int) -> list[float]:
    """The decoupled hinge alone, in float64: the view size after each step."""
    log_scales = np.asarray(log_scales, np.float64).copy()
    sizes = []
    for _ in range(steps):
        log_scales = log_scales - lr * hinge_push(log_scales, logit, distance, limit, penalty)
        sizes.append(view_size_at(extent_radius(log_scales, np.float64(logit))[0], distance))
    return sizes


@pytest.mark.parametrize("enabled", [True, False])
def test_a_blob_in_front_of_the_camera_comes_under_the_limit(gpu_device, enabled: bool) -> None:
    """A splat 1 m in front of a camera whose photo is masked out: the photo asks nothing of it, so only the
    hinge acts. With the limit it is under limit * 1.05 within 200 steps, on the trajectory the formula gives
    (the same on Vulkan and Direct3D 12); without it, it keeps its size."""
    from engine.config.config import AdamLRs

    limit, lr, steps = 0.3, 1e-2, 200
    p = _pipeline(gpu_device, ViewSizeConfig(limit=limit, penalty=1.0, clip=1.0) if enabled
                  else ViewSizeConfig(stats=True))
    _splats(p, [[0.0, 0.0, 1.0]], [0.25] * 3)
    _masked_target(p)
    start = _log_scales(p, 1)[0]
    logit = float(p.primitives.read()["opacity"][0])
    r0 = view_size_at(extent_radius(start, np.float64(logit))[0], 1.0)
    assert r0 > 1.5 * limit

    lrs = AdamLRs(mean=0.0, scale=lr, rot=0.0, opacity=0.0, color=0.0, sh_rest=0.0)
    sizes = []
    for _ in range(steps):
        p.train_step(_camera(), lrs=lrs)
        p.runtime.wait_for_idle()
        sizes.append(view_size_at(extent_radius(_log_scales(p, 1)[0], np.float64(logit))[0], 1.0))
    if enabled:
        assert sizes[-1] < limit * 1.05
        np.testing.assert_allclose(sizes, _simulate_hinge(start, logit, 1.0, limit, 1.0, lr, steps), rtol=1e-4)
    else:
        assert sizes[-1] == pytest.approx(r0, rel=1e-6)


@pytest.mark.parametrize("raise_opacity", [False, True])
def test_clip_shrinks_before_the_split_and_children_inherit(gpu_device, raise_opacity: bool) -> None:
    """On a tick a splat over the limit shrinks by f = min(r / limit, h); a split then makes its children
    from the clipped size. Splats under the limit, or unseen in the window, are left alone."""
    from engine.backend.compute.fixed_point import fixed_point_format
    from engine.config.config import DensifyConfig

    limit, h = 0.3, 1.5
    results = {}
    for clip in (False, True):
        config = ViewSizeConfig(limit=limit, clip=h, clip_opacity=raise_opacity) if clip \
            else ViewSizeConfig(stats=True)
        p = _pipeline(gpu_device, config)
        # 0: over the limit and split; 1: over by a little (f < h), kept; 2: under the limit; 3: unseen.
        _splats(p, [[0, 0, 1.0], [5, 0, 3.0], [-5, 0, 10.0], [0, 5, 1.0]],
                [[0.5] * 3, [0.24] * 3, [0.05] * 3, [0.5] * 3], logits=[0.0, 3.0, 3.0, 0.0])
        window = np.full(p.max_splats, VIEW_DISTANCE_UNSEEN, np.uint32)
        window[:3] = [_bits(1.0), _bits(1.4), _bits(10.0)]
        p.buffers.densification.view_distance_window.storage.copy_from_numpy(window)
        fmt = fixed_point_format(p.kernels.session)
        grows = np.zeros(p.max_splats, bool)
        grows[0] = True
        p.buffers.densification.visibility_count.storage.copy_from_numpy(grows.astype(np.uint32))
        p.buffers.densification.grad_mean_2d_mag.storage.copy_from_numpy(grows.astype(fmt.dtype) * int(fmt.scale))
        before = p.primitives.read()[:4].copy()
        p.simple_densifier.run(DensifyConfig(), grad_thresh=0.0, scale_thresh=0.01, allow_scale_prune=False)
        p.runtime.wait_for_idle()
        results[clip] = (before, p.primitives.read())

    before, off = results[False]
    _, on = results[True]
    assert len(off) == len(on) == 5                       # splat 0 split into slots 0 and 4 either way
    rho = [view_size_at(extent_radius(before["log_scale"][i], before["opacity"][i])[0], d)
           for i, d in ((0, 1.0), (1, 1.4))]
    shrink = [clip_shrink(rho[0], limit, h), clip_shrink(rho[1], limit, h)]
    assert shrink[0] == pytest.approx(math.log(h)) and 0.0 < shrink[1] < math.log(h)
    # The children carry the clipped size: one more ln f below the unclipped ones.
    for slot in (0, 4):
        np.testing.assert_allclose(on["log_scale"][slot], off["log_scale"][slot] - shrink[0], atol=1e-5)
    np.testing.assert_allclose(on["log_scale"][1], before["log_scale"][1] - shrink[1], atol=1e-5)
    assert np.array_equal(on["log_scale"][2:4], before["log_scale"][2:4])
    if raise_opacity:
        assert on["opacity"][1] == pytest.approx(clip_opacity(float(before["opacity"][1]), shrink[1]), abs=1e-5)
    else:
        assert on["opacity"][1] == before["opacity"][1]


def test_int32_fixed_point_build_agrees(gpu_device) -> None:
    """The INT32 fixed-point build compiles the view-size code and brings the blob down the same way."""
    from _gpu_testkit import get_slang_session
    from engine.config.config import AdamLRs

    sizes = []
    for session in (None, get_slang_session(gpu_device, {"FIXED_POINT_INT32": "1"})):
        p = _pipeline(gpu_device, ViewSizeConfig(limit=0.3, clip=1.0), slang_session=session)
        _splats(p, [[0.0, 0.0, 1.0]], [0.25] * 3)
        _masked_target(p)
        lrs = AdamLRs(mean=0.0, scale=1e-2, rot=0.0, opacity=0.0, color=0.0, sh_rest=0.0)
        for _ in range(20):
            p.train_step(_camera(), lrs=lrs)
        p.runtime.wait_for_idle()
        sizes.append(_log_scales(p, 1)[0])
    np.testing.assert_allclose(sizes[0], sizes[1], atol=1e-5)
