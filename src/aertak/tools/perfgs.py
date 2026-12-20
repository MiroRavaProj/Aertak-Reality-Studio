"""Trains the Gaussian splats."""
from aertak import sky
from aertak.tools.base import TRAIN, Setting, Tool


def _run(job) -> None:
    from aertak.work.gaussians import train
    train(job)


TOOL = Tool(
    name="perfgs", title="Gaussian splatting", step=TRAIN, run=_run,
    about="Trains the Gaussian splat model, in tiles when there are more than 250 photos, and "
          "in smaller ones on graphics cards of 8 GB or less.",
    licence="BSD-3-Clause (Electronic Arts). The ultrafast quality uses NVIDIA's noise file, "
            "for non-commercial use, unless the free pattern is turned on. " + sky.LICENCE,
    gpu_gb=lambda facts: 12.0,
    settings=(
        Setting("quality", "Quality", "balanced", ("ultrafast", "balanced", "quality", "quality+"),
                ("Ultrafast", "Balanced", "Quality", "Quality+"),
                about="How long it trains and how detailed the model gets."),
        sky.SETTING,
        Setting("iters", "Steps", 0, minimum=0, maximum=200_000, advanced=True,
                about="Training steps per tile; 0 follows the quality."),
        Setting("max_splats", "Most splats", 0, minimum=0, maximum=40_000_000, advanced=True,
                about="Splats per tile; 0 follows the quality."),
        Setting("opacity_control", "Faint splats", "auto", ("auto", "reset", "reg", "both"),
                ("Automatic", "Opacity resets", "Opacity regularizer", "One reset, then the regularizer"),
                advanced=True,
                about="How splats that are not needed fade and get removed. Automatic: the "
                      "opacity regularizer and the dead-splat test, cleaner with fewer floaters. Opacity resets: "
                      "the older method, sometimes a little sharper on videos."),
        Setting("face_sets", "360° face sets", 2, minimum=1, maximum=2, advanced=True,
                about="Only for 360° panoramas: 2 trains on the cube's six faces and on six more, turned so that "
                      "no direction is always at a face's edge. 1 trains on the cube alone, as before."),
    ))
