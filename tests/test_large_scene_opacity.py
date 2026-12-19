# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The opacity method as a setting (#110): every preset trains with the opacity regularizer and the dead-splat
test; the periodic resets are the option, and what projects and steps saved before it read as."""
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
    OPACITY_RESETS,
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
DEFAULTS = {"opacity_control": "reg", "opacity_reg": 0.01, "dead_weight": 0.02}
TILE = SceneScale(images=274, points=600_000)
PRESETS = ("ultrafast", "balanced", "quality", "quality+")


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
    assert {k: SETTINGS_MAP[k].default for k in KEYS} == DEFAULTS
    assert LARGE_SCENE_OPACITY == DEFAULTS and OPACITY_RESETS == RESETS


@pytest.mark.parametrize("preset", PRESETS)
def test_every_preset_and_scene_size_defaults_to_the_regularizer(preset: str) -> None:
    base = preset_values(preset)
    assert _opacity({k: base.get(k, SETTINGS_MAP[k].default) for k in KEYS}) == DEFAULTS
    assert _opacity(_cli("--preset", preset)) == DEFAULTS
    assert _opacity(_cli("--preset", preset, "--scene-size", "large")) == DEFAULTS
    # The Large sizing leaves the opacity method as it is.
    assert _opacity(scale_for_scene(dict(RESETS), TILE, preset)) == RESETS
    assert _opacity(scale_for_scene(dict(DEFAULTS), TILE, preset)) == DEFAULTS


def test_the_defaults_pass_validation() -> None:
    validate_training_config(_cli(), n_cams=274, n_train=240, n_test=34)
    validate_training_config(_cli("--scene-size", "large"), n_cams=274, n_train=240, n_test=34)
    with pytest.raises(ConfigError, match="needs --opacity-reg > 0"):
        validate_training_config(_cli("--opacity-reg", "0"), n_cams=274, n_train=240, n_test=34)


@pytest.mark.parametrize("size", [(), ("--scene-size", "large")])
@pytest.mark.parametrize("flags,expected", [
    (("--opacity-reg", "0.005"), {**DEFAULTS, "opacity_reg": 0.005}),
    (("--dead-weight", "0"), {**DEFAULTS, "dead_weight": 0.0}),
    (("--opacity-control", "both"), {**DEFAULTS, "opacity_control": "both"}),
    # Resets asked for by name: the method before #110, without the regularizer or the dead-splat test.
    (("--opacity-control", "reset"), RESETS),
    (("--opacity-control=reset",), RESETS),
    (("--opacity-control", "reset", "--dead-weight", "0.03"), {**RESETS, "dead_weight": 0.03}),
    (("--opacity-control", "reset", "--opacity-reg", "0.01"), {**RESETS, "opacity_reg": 0.01}),
])
def test_an_explicit_flag_wins(size, flags, expected) -> None:
    assert _opacity(_cli(*size, *flags)) == expected


def test_the_given_flags_are_recorded() -> None:
    args = parse_args(["--scene", "x", "--opacity-reg", "0.005", "--opacity-control", "both"])
    assert args.explicit_settings == ("opacity_control", "opacity_reg")
    apply_scene_scale(args, TILE)
    assert _opacity(args) == {"opacity_control": "both", "opacity_reg": 0.005, "dead_weight": 0.02}
    assert parse_args(["--scene", "x"]).explicit_settings == ()
    assert parse_args(["--scene", "x", "--opacity-control=reset"]).explicit_settings == ("opacity_control",)


def test_an_old_project_reads_as_resets() -> None:
    """A panel project saved before #110 has none of the keys: it trained with resets, and keeps them."""
    setup = TrainingSetup()
    assert _opacity(setup.values()) == DEFAULTS                       # a new one has the regularizer
    saved = {k: v for k, v in setup.values().items() if k not in KEYS}
    assert setup.restore(saved) == []
    assert _opacity(setup.values()) == RESETS
    # A project saved with them keeps them.
    setup.restore({**saved, "opacity_control": "both", "opacity_reg": 0.002, "dead_weight": 0.01})
    assert _opacity(setup.values()) == {"opacity_control": "both", "opacity_reg": 0.002, "dead_weight": 0.01}
    setup.restore({**saved, **RESETS})
    assert _opacity(setup.values()) == RESETS


def test_the_panel_keeps_its_choice_through_the_sizing() -> None:
    setup = TrainingSetup()
    setup.set_scene(TILE)
    assert _opacity(setup.values()) == DEFAULTS
    setup.set(SCENE_SIZE, LARGE)
    assert _opacity(setup.values()) == DEFAULTS
    setup.set("opacity_control", "both")
    setup.set_scene(SceneScale(images=900, points=2_000_000))
    assert setup.get("opacity_control") == "both" and setup.get("opacity_reg") == 0.01
    setup.set(SCENE_SIZE, "standard")
    assert setup.get("opacity_control") == "both" and setup.get("opacity_reg") == 0.01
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
    ("auto", DEFAULTS),
    ("reset", RESETS),
    ("reg", DEFAULTS),
    ("both", {**DEFAULTS, "opacity_control": "both"}),
])
def test_the_studio_choice(choice: str, expected: dict) -> None:
    assert _opacity(_studio({"quality": "balanced", "opacity_control": choice})) == expected
    assert _opacity(_studio({"quality": "balanced", "opacity_control": choice}, SceneScale(80, 50_000))) == expected


def test_a_new_studio_step_is_automatic() -> None:
    settings = tool("perfgs").clean({"quality": "ultrafast"})
    assert settings["opacity_control"] == "auto"
    assert _opacity(_studio(settings)) == DEFAULTS


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("scene", [TILE, SceneScale(images=80, points=50_000), SceneScale(images=1500, points=4_000_000)])
def test_cli_and_studio_agree(preset: str, scene: SceneScale) -> None:
    """--scene-size large and a new Studio train step give the same sized settings."""
    cli = _cli("--preset", preset, "--scene-size", "large", scene=scene)
    studio = _studio(tool("perfgs").clean({"quality": preset}), scene)
    for dest in ("iters", "densify_to", "reset_every", "max_splats", *KEYS):
        assert getattr(studio, dest) == getattr(cli, dest), dest
    assert _opacity(cli) == DEFAULTS


def test_cli_and_studio_agree_on_resets() -> None:
    cli = _cli("--scene-size", "large", "--opacity-control", "reset")
    studio = _studio({"quality": "balanced", "opacity_control": "reset"})
    assert _opacity(cli) == _opacity(studio) == RESETS


def test_namespaces_without_the_attribute_still_scale() -> None:
    args = SimpleNamespace(**{s.setting_name: s.default for s in SETTINGS_MAP.values()})
    args.scene_size = "large"
    apply_scene_scale(args, TILE)
    assert _opacity(args) == DEFAULTS
