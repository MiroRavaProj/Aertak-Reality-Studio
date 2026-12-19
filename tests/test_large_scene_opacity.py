# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The opacity method as a setting, and the Large scene presets' opacity values (#110).

The Large scene presets keep the resets for now (LARGE_SCENE_OPACITY_DEFAULT off: worse on Frana); the tests
below, but the one on what ships, check the sizing with the regularizer on, so it is ready when a benchmark
turns it on."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from aertak.tools import tool
from aertak.work.gaussians import apply_setup, training_setup
from engine.config.validation import ConfigError, validate_training_config
from engine.frontend.cli import parse_args
from engine.frontend.settings import (
    LARGE,
    LARGE_SCENE_OPACITY,
    SCENE_SIZE,
    SETTINGS_MAP,
    SceneScale,
    TrainingSetup,
    apply_scene_scale,
    group_settings,
    preset_values,
    scale_for_scene,
)

KEYS = tuple(LARGE_SCENE_OPACITY)
RESETS = {"opacity_control": "reset", "opacity_reg": 0.0, "dead_weight": 0.0}
LARGE_DEFAULTS = {"opacity_control": "reg", "opacity_reg": 0.01, "dead_weight": 0.02}
TILE = SceneScale(images=274, points=600_000)
PRESETS = ("ultrafast", "balanced", "quality", "quality+")


@pytest.fixture(autouse=True)
def _large_opacity_on(request, monkeypatch) -> None:
    if "shipped" not in request.node.name:
        import engine.frontend.settings as settings
        monkeypatch.setattr(settings, "LARGE_SCENE_OPACITY_DEFAULT", True)


def test_the_shipped_large_presets_keep_the_resets() -> None:
    import engine.frontend.settings as settings
    assert settings.LARGE_SCENE_OPACITY_DEFAULT is False
    for preset in PRESETS:
        assert _opacity(_cli("--preset", preset, "--scene-size", "large")) == RESETS
    assert _opacity(scale_for_scene(dict(RESETS), TILE, "balanced")) == RESETS
    assert _opacity(_studio({"quality": "balanced", "opacity_control": "auto"})) == RESETS
    # The train step's choices still give the regularizer.
    assert _opacity(_studio({"quality": "balanced", "opacity_control": "reg"})) == LARGE_DEFAULTS


def _opacity(values) -> dict:
    get = values.get if isinstance(values, dict) else lambda k: getattr(values, k)
    return {k: get(k) for k in KEYS}


def _cli(*flags: str, scene: SceneScale = TILE):
    args = parse_args(["--scene", "x", *flags])
    apply_scene_scale(args, scene)
    return args


def _studio(settings: dict, scene: SceneScale = TILE):
    """The train step's path: its store, sized and applied, then the run's own scene sizing."""
    args = parse_args(["--no-viewer"])
    setup, fixed, _ = training_setup(settings, args)
    apply_setup(setup, fixed, args, scene.images, scene.points)
    apply_scene_scale(args, scene)
    return args


def test_they_are_settings_of_the_densify_group() -> None:
    densify = {s.setting_name for s in group_settings("densify")}
    assert set(KEYS) <= densify
    assert {k: SETTINGS_MAP[k].default for k in KEYS} == RESETS
    assert LARGE_SCENE_OPACITY == LARGE_DEFAULTS


@pytest.mark.parametrize("preset", PRESETS)
def test_defaults_per_scene_size(preset: str) -> None:
    base = preset_values(preset)
    assert _opacity({k: base.get(k, SETTINGS_MAP[k].default) for k in KEYS}) == RESETS
    standard = _cli("--preset", preset)
    assert _opacity(standard) == RESETS
    large = _cli("--preset", preset, "--scene-size", "large")
    assert _opacity(large) == LARGE_DEFAULTS
    assert _opacity(scale_for_scene(dict(RESETS), TILE, preset)) == LARGE_DEFAULTS
    # A Large preset whose scene is not known yet sizes nothing.
    assert _opacity(scale_for_scene(dict(RESETS), SceneScale(), preset)) == RESETS


def test_the_large_defaults_pass_validation() -> None:
    args = _cli("--scene-size", "large")
    validate_training_config(args, n_cams=274, n_train=240, n_test=34)
    with pytest.raises(ConfigError, match="needs --opacity-reg > 0"):
        validate_training_config(_cli("--scene-size", "large", "--opacity-reg", "0", "--opacity-control", "reg"),
                                 n_cams=274, n_train=240, n_test=34)


@pytest.mark.parametrize("flags,expected", [
    (("--opacity-reg", "0.005"), {**LARGE_DEFAULTS, "opacity_reg": 0.005}),
    (("--dead-weight", "0"), {**LARGE_DEFAULTS, "dead_weight": 0.0}),
    (("--opacity-control", "both"), {**LARGE_DEFAULTS, "opacity_control": "both"}),
    # Resets asked for by name: today's method, without the regularizer or the dead-splat test.
    (("--opacity-control", "reset"), RESETS),
    (("--opacity-control", "reset", "--dead-weight", "0.03"), {**RESETS, "dead_weight": 0.03}),
])
def test_an_explicit_flag_wins(flags, expected) -> None:
    assert _opacity(_cli("--scene-size", "large", *flags)) == expected


def test_old_command_lines_keep_the_resets() -> None:
    args = parse_args(["--scene", "x", "--opacity-reg", "0.005", "--opacity-control", "both"])
    assert args.explicit_settings == ("opacity_control", "opacity_reg")
    apply_scene_scale(args, TILE)
    assert _opacity(args) == {"opacity_control": "both", "opacity_reg": 0.005, "dead_weight": 0.0}
    assert parse_args(["--scene", "x"]).explicit_settings == ()
    assert parse_args(["--scene", "x", "--opacity-control=reset"]).explicit_settings == ("opacity_control",)


def test_an_old_project_reads_as_resets() -> None:
    """A panel project saved before #110 has none of the keys; the store may be on Large already."""
    setup = TrainingSetup()
    setup.set(SCENE_SIZE, LARGE)
    setup.set_scene(TILE)
    assert _opacity(setup.values()) == LARGE_DEFAULTS
    saved = {k: v for k, v in setup.values().items() if k not in KEYS}
    assert setup.restore(saved) == []
    assert _opacity(setup.values()) == RESETS
    # A project saved with them keeps them.
    setup.restore({**saved, "opacity_control": "both", "opacity_reg": 0.002, "dead_weight": 0.01})
    assert _opacity(setup.values()) == {"opacity_control": "both", "opacity_reg": 0.002, "dead_weight": 0.01}


def test_the_panel_sizes_them_and_keeps_edits() -> None:
    setup = TrainingSetup()
    setup.set_scene(TILE)
    assert _opacity(setup.values()) == RESETS
    setup.set(SCENE_SIZE, LARGE)
    assert _opacity(setup.values()) == LARGE_DEFAULTS
    setup.set("opacity_control", "both")
    setup.set_scene(SceneScale(images=900, points=2_000_000))
    assert setup.get("opacity_control") == "both" and setup.get("opacity_reg") == 0.01
    setup.set(SCENE_SIZE, "standard")
    assert setup.get("opacity_control") == "both" and setup.get("opacity_reg") == 0.0
    # The panel's choice of resets survives the run's own sizing.
    setup.set(SCENE_SIZE, LARGE)
    setup.set("opacity_control", "reset")
    args = parse_args(["--scene", "x"])
    setup.apply_to(args)
    apply_scene_scale(args, TILE)
    assert args.opacity_control == "reset"


def test_an_old_studio_step_reads_as_resets() -> None:
    """Steps saved (or queued) before #110, and refinements, have no opacity control."""
    for settings in ({"quality": "ultrafast", "sky": False, "iters": 0, "max_splats": 0},
                     {"quality": "balanced"}, {"photos": "2x", "steps": 4000, "growth": 1.6, "quality": "balanced"}):
        assert _opacity(_studio(settings)) == RESETS


@pytest.mark.parametrize("choice,expected", [
    ("auto", LARGE_DEFAULTS),
    ("reset", RESETS),
    ("reg", LARGE_DEFAULTS),
    ("both", {**LARGE_DEFAULTS, "opacity_control": "both"}),
])
def test_the_studio_choice(choice: str, expected: dict) -> None:
    assert _opacity(_studio({"quality": "balanced", "opacity_control": choice})) == expected


def test_a_new_studio_step_is_automatic() -> None:
    settings = tool("perfgs").clean({"quality": "ultrafast"})
    assert settings["opacity_control"] == "auto"
    assert _opacity(_studio(settings)) == LARGE_DEFAULTS


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("scene", [TILE, SceneScale(images=80, points=50_000), SceneScale(images=1500, points=4_000_000)])
def test_cli_and_studio_agree(preset: str, scene: SceneScale) -> None:
    """--scene-size large and a new Studio train step give the same sized settings."""
    cli = _cli("--preset", preset, "--scene-size", "large", scene=scene)
    studio = _studio(tool("perfgs").clean({"quality": preset}), scene)
    for dest in ("iters", "densify_to", "reset_every", "max_splats", *KEYS):
        assert getattr(studio, dest) == getattr(cli, dest), dest
    assert _opacity(cli) == LARGE_DEFAULTS


def test_cli_and_studio_agree_on_resets() -> None:
    cli = _cli("--scene-size", "large", "--opacity-control", "reset")
    studio = _studio({"quality": "balanced", "opacity_control": "reset"})
    assert _opacity(cli) == _opacity(studio) == RESETS


def test_namespaces_without_the_attribute_still_scale() -> None:
    args = SimpleNamespace(**{s.setting_name: s.default for s in SETTINGS_MAP.values()})
    args.scene_size = "large"
    apply_scene_scale(args, TILE)
    assert _opacity(args) == LARGE_DEFAULTS
