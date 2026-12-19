# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""scripts/compare_release.py: the parts that need no graphics card."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "compare_release.py"
_spec = importlib.util.spec_from_file_location("compare_release", _PATH)
cr = sys.modules.setdefault("compare_release", importlib.util.module_from_spec(_spec))
_spec.loader.exec_module(cr)


def _run(side: str, seed: int, dataset: str = "charlie", **values) -> dict:
    base = {"side": side, "seed": seed, "dataset": dataset, "commit": side * 5, "api": "vulkan", "shared": False,
            "align_wall_s": 20.0, "registered": 88, "points": 1000, "train_wall_s": 17.0, "splats": 2_540_000,
            "psnr": 23.82, "ssim": 0.719, "peak_vram_bytes": 4 * 2**30, "allocated_mb": 2677.0, "photos": 88}
    return {**base, **values}


def test_counter_instances_are_read_per_process() -> None:
    memory = cr.per_process_memory([("pid_12_luid_0x0_0x1_phys_0", 100.0), ("pid_12_luid_0x0_0x2_phys_0", 5.0),
                                    ("pid_7_luid_0x0_0x1_phys_0", 3.0), ("_Total", 9.0)])
    assert memory == {12: 105, 7: 3}
    busy = cr.per_process_busy([("pid_12_luid_0x0_0x1_phys_0_eng_0_engtype_3D", 20.0),
                                ("pid_12_luid_0x0_0x1_phys_0_eng_1_engtype_Compute_0", 70.0)])
    assert busy == {12: 70.0}
    assert cr.others_busy({12: 70.0, 13: 2.0, 4: 50.0}, own={12}) == 2.0


def test_the_verdict_follows_the_campaign_limits() -> None:
    before = [_run("before", 0), _run("before", 1)]
    assert cr.verdict(before, [_run("after", 0), _run("after", 1)]) == []
    assert cr.verdict(before, [_run("after", 0, psnr=23.70), _run("after", 1)]) == ["PSNR -0.060 dB"]
    slower = cr.verdict(before, [_run("after", 0, train_wall_s=17.6), _run("after", 1, train_wall_s=17.6)])
    assert slower == ["training time +3.5%"]
    assert cr.verdict(before, [_run("after", 0, registered=87), _run("after", 1)]) == ["registered -0.5"]
    assert cr.verdict(before, [_run("after", 0, peak_vram_bytes=5 * 2**30), _run("after", 1)]) == [
        "peak VRAM +12.5%"]
    assert cr.verdict(before, [_run("after", 0, ssim=0.715), _run("after", 1)]) == []      # -0.002: at the limit
    assert cr.verdict(before, [_run("after", 0, ssim=0.713), _run("after", 1)]) == ["SSIM -0.0030"]


def test_repeats_report_any_difference_but_time() -> None:
    same = [_run("after", 0), {**_run("after", 0), "train_wall_s": 99.0}]
    assert cr.repeats(same) == ["- charlie, seed 0, afterafte: identical"]
    differ = [_run("after", 0), _run("after", 0, psnr=23.83)]
    assert "DIFFERENT: psnr 23.82 vs 23.83" in cr.repeats(differ)[0]
    # A commit in the checkout during the benchmark does not hide the repeat.
    assert cr.repeats([_run("after", 0), _run("after", 0, commit="later0000")]) == [
        "- charlie, seed 0, later0000: identical"]


def test_repeats_compare_the_trained_models(tmp_path) -> None:
    ply = tmp_path / "output.ply"
    ply.write_bytes(b"ply\n" + bytes(range(256)) * 9000)
    digest = cr._model_digest(ply)
    assert len(digest) == 64 and not ply.exists()
    assert cr._model_digest(ply) == ""
    same = [_run("after", 0, model_sha256=digest), _run("after", 0, model_sha256=digest)]
    assert cr.repeats(same) == ["- charlie, seed 0, afterafte: identical, the same model byte for byte"]
    other = [_run("after", 0, model_sha256=digest), _run("after", 0, model_sha256="f" * 64)]
    assert cr.repeats(other) == [f"- charlie, seed 0, afterafte: DIFFERENT: model_sha256 {digest[:12]} vs ffffffffffff"]


@pytest.mark.parametrize("after_psnr,word", [(23.82, "**PASS**"), (23.5, "**FAIL**")])
def test_results_table(tmp_path, after_psnr, word) -> None:
    runs = [_run("before", 0), _run("before", 1), _run("after", 0, psnr=after_psnr), _run("after", 1, psnr=after_psnr)]
    text = cr.write_results(tmp_path, runs, {"before": "v0.5.2 1f31a65", "after": "campaign/g0"}, "0.5.3")
    assert (tmp_path / "results.md").read_text(encoding="utf-8") == text
    assert "# Release benchmark 0.5.3" in text and "| **difference** |" in text and word in text
    assert "| before 0 | 20.0 | 88 | 17.0 | 2,540,000 | 23.820 | 0.7190 | 4,096 |  |" in text


def test_progress_shows_each_tenth_of_the_training(tmp_path, capsys) -> None:
    (tmp_path / "config.json").write_text('{"iters": 3000}', encoding="utf-8")
    progress = cr.Progress("[run 3/15] paestum seed 1 after")
    progress.say("training")
    progress.read(f"[diagnostics] run folder: {tmp_path}\n")
    for step in range(10, 3001, 10):
        progress.read(f"iter {step}: train step done. It/s:125.0 total training time:0min 1.0sec\n")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "[run 3/15] paestum seed 1 after: training"
    assert "[run 3/15] paestum seed 1 after: step 2400/3000 (80%)" in lines
    assert len(lines) == 12 and lines[-1].endswith("step 3000/3000 (100%)")
    cr.Progress().read("iter 10: train step done.\n")         # no label: says nothing
    assert capsys.readouterr().out == ""


def test_frana_is_imported_as_each_sides_studio_would(tmp_path) -> None:
    import os
    src = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")]),
               AERTAK_HOME=str(tmp_path / "home"))
    from aertak.studio.ui import StudioPanels
    settings = StudioPanels._video_settings(StudioPanels._video_choices())
    flags = cr.studio_video_flags(Path(sys.executable), env)
    assert flags[:2] == ["--video-rate", f"{settings['video_rate']:g}"]
    assert dict(zip(flags[::2], flags[1::2])) == {cr.STUDIO_FLAGS[k]: f"{v:g}" for k, v in settings.items()
                                                  if k in cr.STUDIO_FLAGS}
    # A checkout whose Studio cannot say: the command line's defaults.
    assert cr.studio_video_flags(tmp_path / "no-python.exe", env) == []
