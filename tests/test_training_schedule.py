# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Contract test: TrainingSchedule reproduces the frozen inline loop logic.

Slice 3 extracts the v2 loop's inline per-iteration timing into
``engine.frontend.schedule.TrainingSchedule``. This proves the extracted module
matches the ORIGINAL inline logic EXACTLY — both at the hand-verified golden
iterations and EXHAUSTIVELY across the full run for several configs that
exercise preview buffering, the standalone morton / periodic-mip sites, the
psnr-curve, render-all, and structure/mip toggles.
"""

from __future__ import annotations

from dataclasses import asdict

import pytest

from engine.config.config import ScheduleConfig
from engine.config.config_types import DensificationMode
from engine.frontend.schedule import ConvergenceMonitor, TrainingSchedule


def test_quality_plus_needs_three_checks_without_cumulative_gain_on_fixed_train_views():
    train = [i for i in range(100) if i % 8]
    monitor = ConvergenceMonitor(train, ready_step=2100)
    assert len(set(monitor.cameras)) == 8 and set(monitor.cameras) <= set(train)
    assert monitor.interval == len(train) * 4
    assert not monitor.due(2099) and monitor.due(2100 + monitor.interval)
    assert [monitor.observe(x) for x in (28, 28.03, 28.06, 28.08, 28.09, 28.08)] == [
        False, False, False, False, False, True]


def test_quality_plus_small_dataset_uses_every_train_view():
    monitor = ConvergenceMonitor([1, 3], ready_step=0)
    assert monitor.cameras == [1, 3] and monitor.interval == 100 and monitor.first == 1
    with pytest.raises(ValueError, match="nonfinite"):
        monitor.observe(float("nan"))

# Schedule knobs at their CLI defaults.
DEFAULT_KNOBS = dict(
    iterations=3000, densify_from=100, densify_to=1900, densify_every=100,
    reset_every=1200, densify_mode=DensificationMode.STRUCTURE_AWARE,
    sad_structure_every=500,
    sad_accum_every=10, preview_every=3000, log_every=0, render_all_every=0,
    eval_every=3000, psnr_curve_enabled=False, psnr_curve_every=0,
    morton_every=0, stream_every=10, mip_enabled=True,
)

EVENT_FIELDS = ("densify", "opacity_reset", "structure", "preview",
                "render_all", "log", "eval", "psnr_curve", "morton",
                "mip_after_densify", "mip_periodic")


def _schedule(**overrides):
    return TrainingSchedule(ScheduleConfig(**{**DEFAULT_KNOBS, **overrides}))


def _active(ev):
    return {f for f in EVENT_FIELDS if getattr(ev, f)}


DEFAULT_GOLDEN = [
    (1, set()),
    (100, set()),
    (200, {"densify", "mip_after_densify"}),
    (500, {"densify", "structure", "mip_after_densify"}),
    (1000, {"densify", "structure", "mip_after_densify"}),
    (1200, {"opacity_reset"}),
    (1500, {"densify", "structure", "mip_after_densify"}),
    (1900, {"densify", "mip_after_densify"}),
    (2000, {"mip_periodic"}),
    (2900, set()),
    (3000, {"preview", "render_all", "eval"}),
]


@pytest.mark.parametrize("it,expected", DEFAULT_GOLDEN)
def test_module_golden(it, expected) -> None:
    assert _active(_schedule().events_at(it)) == expected


def _inline(it, k):
    """Authoritative replica of the ORIGINAL inline v2_train schedule logic."""
    do_densify = (k["densify_mode"] != DensificationMode.NONE
                  and k["densify_from"] < it <= k["densify_to"]
                  and (it - k["densify_from"]) % k["densify_every"] == 0)
    do_reset = (k["reset_every"] > 0 and it % k["reset_every"] == 0
                and k["densify_from"] <= it <= k["densify_to"])
    if do_densify and do_reset:
        do_densify = False
    do_structure = (k["densify_mode"] == DensificationMode.STRUCTURE_AWARE
                    and do_densify and it % k["sad_structure_every"] == 0)
    do_preview = False
    if k["preview_every"] > 0:
        buffered = [itr + 350 if (k["reset_every"] > 0 and itr % k["reset_every"] == 0)
                    else itr + 50
                    for itr in range(k["preview_every"], k["iterations"],
                                     k["preview_every"])]
        do_preview = (it in buffered) or (it == k["iterations"])
    if k["render_all_every"] > 0:
        do_render_all = (it % k["render_all_every"] == 0) or (it == k["iterations"])
    else:
        do_render_all = do_preview
    do_log = (k["log_every"] > 0
              and ((it % k["log_every"] == 0) or it == 1 or it == k["iterations"]))
    do_eval = k["eval_every"] > 0 and it % k["eval_every"] == 0
    do_psnr = k["psnr_curve_enabled"] and (it + 1) % max(1, k["psnr_curve_every"]) == 0
    do_morton = k["morton_every"] > 0 and it % k["morton_every"] == 0 and not do_densify
    mip_after = k["mip_enabled"] and do_densify
    mip_periodic = (k["mip_enabled"] and it > k["densify_to"]
                    and it % 100 == 0 and it < k["iterations"] - 100)
    return {
        "densify": do_densify, "opacity_reset": do_reset, "structure": do_structure,
        "preview": do_preview, "render_all": do_render_all, "log": do_log,
        "eval": do_eval, "psnr_curve": do_psnr, "morton": do_morton,
        "mip_after_densify": mip_after, "mip_periodic": mip_periodic,
    }


EQUIV_CONFIGS = [
    {},
    {"preview_every": 600},                        # exercises +50 / +350 buffering
    {"morton_every": 100},                         # standalone morton site
    {"psnr_curve_enabled": True, "psnr_curve_every": 100},
    {"render_all_every": 50},
    {"log_every": 25},
    {"mip_enabled": False},
    {"densify_mode": DensificationMode.SIMPLE},
    {"densify_mode": DensificationMode.NONE},
]


@pytest.mark.parametrize("overrides", EQUIV_CONFIGS)
def test_module_matches_inline_exhaustively(overrides) -> None:
    sched = _schedule(**overrides)
    knobs = {**DEFAULT_KNOBS, **overrides}
    for it in range(1, knobs["iterations"] + 1):
        got = {f: getattr(sched.events_at(it), f) for f in EVENT_FIELDS}
        expected = _inline(it, knobs)
        assert got == expected, f"it={it} cfg={overrides}: {got} != {expected}"


def test_events_carry_iteration() -> None:
    ev = _schedule().events_at(1234)
    assert ev.iteration == 1234
    # asdict round-trips cleanly (used by callers that log events).
    assert asdict(ev)["iteration"] == 1234


def test_blend_prune_ticks() -> None:
    """Densify ticks from --prune-blend-from on, minus the one whose window the
    1200 opacity reset depressed; only the last densify tick by default; never
    when the threshold is 0."""
    assert not any(_schedule(prune_blend_weight=0.0, prune_blend_from=100).events_at(it).blend_prune
                   for it in range(1, 3001))
    assert [it for it in range(1, 3001) if _schedule().events_at(it).blend_prune] == [1900]
    schedule = _schedule(prune_blend_weight=0.5, prune_blend_from=1000)
    ticks = [it for it in range(1, 3001) if schedule.events_at(it).blend_prune]
    assert ticks == [1000, 1100, 1400, 1500, 1600, 1700, 1800, 1900]


def _structure_ticks(schedule):
    c = schedule.config
    return [it for it in range(1, c.iterations + 1) if schedule.events_at(it).structure]


def test_standard_structure_ticks_are_unchanged() -> None:
    assert _structure_ticks(_schedule()) == [500, 1000, 1500]
    assert _schedule().last_structure_tick() == 1500


@pytest.mark.parametrize("densify_from,densify_to,iterations,reset_every", [
    (130, 2800, 4700, 700), (180, 6000, 10000, 1500), (240, 12000, 20000, 3000), (130, 2800, 4700, 0)])
def test_scaled_schedules_have_a_structure_pass_every_period(densify_from, densify_to, iterations,
                                                              reset_every) -> None:
    """Scaled presets start their densify ticks off the hundreds: a pass on the first tick at or after each
    multiple of 500 (#66), except where an opacity reset took that tick."""
    schedule = _schedule(densify_from=densify_from, densify_to=densify_to, iterations=iterations,
                         reset_every=reset_every)
    ticks = _structure_ticks(schedule)
    first = densify_from + 100
    periods = range(-(-first // 500) * 500, densify_to + 1, 500)
    expected = []
    for start in periods:
        tick = densify_from + -(-(start - densify_from) // 100) * 100
        if tick <= densify_to and not (reset_every and tick % reset_every == 0):
            expected.append(tick)
    assert ticks == expected and len(ticks) >= (densify_to - first) // 500 - densify_to // max(reset_every, 1)
    assert all(schedule.events_at(it).densify for it in ticks)
    assert schedule.last_structure_tick() == ticks[-1]


def test_no_structure_scores_after_the_last_structure_pass() -> None:
    from types import SimpleNamespace

    from engine.frontend.app import TrainingLoop

    schedule = _schedule(densify_from=130, densify_to=2800, iterations=4700, reset_every=0)
    loop = SimpleNamespace(densify_mode=DensificationMode.STRUCTURE_AWARE, schedule=schedule,
                           args=SimpleNamespace(densify_from=130, densify_to=2800, sad_accum_every=10))
    scored = [it for it in range(1, 4701) if TrainingLoop._should_accumulate_structure(loop, it)]
    assert scored[0] == 140 and scored[-1] == 2530 == schedule.last_structure_tick()
    assert _schedule(densify_mode=DensificationMode.SIMPLE).last_structure_tick() == 0
