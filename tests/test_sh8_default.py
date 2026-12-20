# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""8-bit colour-detail Adam moments by default (#98), and what existing projects get."""

from __future__ import annotations

from engine.frontend.cli import parse_args
from engine.frontend.settings import TrainingSetup


def test_studio_steps_train_with_sh8() -> None:
    """A Studio or service step stores no moments choice, so it trains with the default."""
    from aertak.work.gaussians import apply_setup, training_setup

    args = parse_args(["--no-viewer"])
    setup, fixed, _ = training_setup({"quality": "balanced", "opacity_control": "auto"}, args)
    apply_setup(setup, fixed, args, photos=100, points=50_000)
    assert args.adam_moments == "sh8"


def test_trainer_projects_keep_the_moments_they_saved() -> None:
    saved = TrainingSetup.from_args(parse_args(["--no-viewer"])).values()
    for choice in ("fp32", "bf16", "sh8"):
        setup = TrainingSetup.from_args(parse_args(["--no-viewer"]))
        assert setup.restore(saved | {"adam_moments": choice}) == []
        assert setup.get("adam_moments") == choice
    older = TrainingSetup.from_args(parse_args(["--no-viewer"]))
    older.restore({k: v for k, v in saved.items() if k != "adam_moments"})  # saved before the setting existed
    assert older.get("adam_moments") == "sh8"
