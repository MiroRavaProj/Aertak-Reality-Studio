# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""scripts/compare_release.py: the parts that need no graphics card."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "compare_release.py"
_spec = importlib.util.spec_from_file_location("compare_release", _PATH)
cr = sys.modules.setdefault("compare_release", importlib.util.module_from_spec(_spec))
_spec.loader.exec_module(cr)


@pytest.fixture(autouse=True)
def _no_real_cache(monkeypatch, tmp_path) -> None:
    """No test reads or writes the real cache of measured runs."""
    monkeypatch.setattr(cr, "CACHE", tmp_path / "default-cache")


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
    assert "| before 0 | 20.0 | 88 | 17.0 | 2,540,000 | 23.820 | 0.7190 |  |  |  | 4,096 |  |" in text


def test_colour_corrected_scores_are_shown_and_never_judged(tmp_path) -> None:
    """#73: the corrected scores sit beside the raw ones; a release before them has none, and they do not
    enter the verdict."""
    runs = [_run("before", 0), _run("before", 1),
            *(_run("after", s, psnr_cc=26.5 + s, ssim_cc=0.75, psnr_isp=25.0) for s in (0, 1))]
    text = cr.write_results(tmp_path, runs, {"before": "v0.5.9", "after": "campaign/g4"}, "0.5.10")
    assert "PSNR cc dB" in text and "| after 0 | 20.0 | 88 | 17.0 | 2,540,000 | 23.820 | 0.7190 | 26.500 | 0.7500 | 25.000 |" in text
    assert "| **after, mean** | 20.0 | 88 | 17.0 | 2,540,000 | 23.820 | 0.7190 | 27.000 | 0.7500 | 25.000 |" in text
    assert "| **difference** | +0.0 (+0.0%) | +0 | +0.0 (+0.0%) | +0 | +0.000 | +0.0000 |  |  |  |" in text
    assert "**PASS**" in text
    worse = [_run("before", 0, psnr_cc=30.0), _run("after", 0, psnr_cc=20.0)]
    assert cr.verdict(worse[:1], worse[1:]) == []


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


# ---------------------------------------------------------------- the cache of measured runs

GPU = {"name": "NVIDIA GeForce RTX 4090", "driver": "581.57"}


def _measured(side: str, seed: int, dataset: str = "charlie", **values) -> dict:
    return _run(side, seed, dataset, model_sha256="a" * 64, **values)


def _key(**changes) -> dict:
    values = {"commit": "c" * 40, "dataset": "charlie", "seed": 0, "api": "vulkan", "gpu": GPU,
              "fingerprint": "f" * 64}
    values.update(changes)
    return cr.cache_key(**values)


def test_the_cache_key_covers_what_decides_the_numbers() -> None:
    key = _key()
    assert key == _key()
    for change in ({"commit": "d" * 40}, {"seed": 1}, {"dataset": "papi"}, {"api": "d3d12"},
                   {"gpu": {**GPU, "driver": "582.00"}}, {"gpu": {**GPU, "name": "RTX 4060"}},
                   {"fingerprint": "e" * 64}):
        assert _key(**change) != key, change
    assert key["cache_version"] == cr.CACHE_VERSION and key["train_args"] == list(cr.TRAIN_ARGS)


def test_a_cached_run_is_reused_only_with_the_same_key(tmp_path) -> None:
    record = _measured("before", 0)
    assert cr.cache_store(record, _key(), tmp_path, measured="2026-12-19")
    hit = cr.cache_load(_key(), tmp_path)
    assert hit["psnr"] == record["psnr"] and hit["cached"] == "2026-12-19"
    assert cr.cache_load(_key(gpu={**GPU, "driver": "582.00"}), tmp_path) is None     # another driver
    assert cr.cache_load(_key(seed=1), tmp_path) is None                              # nothing stored
    # The settings or the cache's version changed since: the stored key no longer matches.
    stored = cr.cache_path(_key(), tmp_path)
    entry = json.loads(stored.read_text(encoding="utf-8"))
    entry["key"]["train_args"] = ["--preset", "fast"]
    stored.write_text(json.dumps(entry), encoding="utf-8")
    assert cr.cache_load(_key(), tmp_path) is None


def test_a_run_that_shared_the_card_or_lacks_a_field_is_not_cached(tmp_path) -> None:
    assert not cr.cache_store(_measured("before", 0, shared=True), _key(), tmp_path)
    assert not cr.cache_store(_run("before", 0), _key(), tmp_path)                    # no model digest
    assert not cr.cache_store(_measured("before", 0), _key(gpu={}), tmp_path)         # card unknown
    assert not any(tmp_path.rglob("*.json"))
    # Nor reused, if one was written by hand.
    path = cr.cache_path(_key(), tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"key": _key(), "record": _measured("before", 0, shared=True)}), encoding="utf-8")
    assert cr.cache_load(_key(), tmp_path) is None


def test_drift_is_more_than_three_percent_either_way() -> None:
    cached = _measured("before", 0)
    assert cr.drift(_measured("before", 0, train_wall_s=17.5), cached) == []          # +2.9%
    assert cr.drift(_measured("before", 0, align_wall_s=20.0 * 0.96), cached) == [
        "alignment 19.2 s against 20.0 s cached"]
    assert len(cr.drift(_measured("before", 0, train_wall_s=18.0), cached)) == 1


class _Fake:
    """run() with no graphics card: each run gives a fixed record and is counted."""

    def __init__(self, monkeypatch, tmp_path, times: dict | None = None, shared: bool = False) -> None:
        self.calls: list[tuple] = []
        self.data = tmp_path / "data"
        for name in ("charlie", "papi"):
            (self.data / name / "photos").mkdir(parents=True, exist_ok=True)
            (self.data / name / "photos" / "a.jpg").write_bytes(b"x" * 10)
        monkeypatch.setattr(cr, "CACHE", tmp_path / "cache")
        monkeypatch.setattr(cr, "prepare", lambda data, frana=False, optional=(): {n: self.data / n for n in ("charlie", "papi")})
        monkeypatch.setattr(cr, "checkout", lambda side, spec, out, python: cr.Checkout(
            side, tmp_path, Path(sys.executable), ("b" if side == "before" else "a") * 40, f"{spec} x"))
        monkeypatch.setattr(cr, "GpuCounters", lambda: type("C", (), {"ok": True})())
        monkeypatch.setattr(cr, "gpu_identity", lambda: dict(GPU))
        times = times or {}

        def one_run(c, dataset, folder, seed, where, api, counters, wait_s, progress=None):
            self.calls.append((c.side, dataset, seed))
            return _measured(c.side, seed, dataset, commit=c.commit, label=c.label, api=api,
                             shared=shared and c.side == "before", **times.get(c.side, {}))
        monkeypatch.setattr(cr, "one_run", one_run)

    def args(self, out: Path, **changes):
        values = dict(before="v1", after="v2", out=out, data=self.data, datasets=["charlie", "papi"], seeds=[0, 1],
                      api="vulkan", before_python="", after_python="", wait_minutes=0.0, repeat=False,
                      frana=False, version="", fresh_before=False)
        values.update(changes)
        return type("A", (), values)()


def test_the_second_benchmark_runs_one_before_run_and_reuses_the_rest(monkeypatch, tmp_path) -> None:
    fake = _Fake(monkeypatch, tmp_path)
    cr.run(fake.args(tmp_path / "first"))
    assert sum(side == "before" for side, _, _ in fake.calls) == 4
    assert len(list((tmp_path / "cache").rglob("*.json"))) == 4
    fake.calls.clear()
    cr.run(fake.args(tmp_path / "second"))
    assert [c for c in fake.calls if c[0] == "before"] == [("before", "charlie", 0)]     # the speed check
    assert sum(side == "after" for side, _, _ in fake.calls) == 4
    text = (tmp_path / "second" / "results.md").read_text(encoding="utf-8")
    assert text.count("(cached, ") == 3 and "within 3%" in text and "**PASS**" in text
    assert "Repeatability" not in text                                                  # repeats are off


def test_a_drifted_card_runs_the_before_side_again(monkeypatch, tmp_path) -> None:
    cr.run(_Fake(monkeypatch, tmp_path).args(tmp_path / "first"))
    slower = _Fake(monkeypatch, tmp_path, times={"before": {"train_wall_s": 18.0}})
    cr.run(slower.args(tmp_path / "second"))
    assert sum(side == "before" for side, _, _ in slower.calls) == 4
    assert "(cached, " not in (tmp_path / "second" / "results.md").read_text(encoding="utf-8")
    entry = json.loads(next((tmp_path / "cache").rglob("papi-seed1.json")).read_text(encoding="utf-8"))
    assert entry["record"]["train_wall_s"] == 18.0                                     # refreshed


def test_fresh_before_and_shared_runs_skip_the_cache(monkeypatch, tmp_path) -> None:
    shared = _Fake(monkeypatch, tmp_path, shared=True)
    cr.run(shared.args(tmp_path / "shared"))
    assert not (tmp_path / "cache").exists()                                          # nothing kept
    cr.run(_Fake(monkeypatch, tmp_path).args(tmp_path / "first"))
    again = _Fake(monkeypatch, tmp_path)
    cr.run(again.args(tmp_path / "fresh", fresh_before=True))
    assert sum(side == "before" for side, _, _ in again.calls) == 4


def test_seed_keeps_a_release_commit_as_the_measured_one(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(cr, "gpu_identity", lambda: dict(GPU))
    monkeypatch.setattr(cr, "same_code", lambda commit, other, repo: commit == "a" * 40)
    monkeypatch.setattr(cr, "_git", lambda folder, *args: "r" * 40)
    data = tmp_path / "data"
    (data / "papi-45" / "photos").mkdir(parents=True)
    done = tmp_path / "bench"
    done.mkdir()
    runs = [_measured("after", 0, "papi", commit="a" * 40), _measured("before", 0, "papi", commit="b" * 40),
            _measured("after", 1, "papi", commit="a" * 40, shared=True)]
    (done / "runs.json").write_text(json.dumps(runs), encoding="utf-8")
    assert cr.seed([done], data, as_ref="v9", root=tmp_path / "cache") == 1
    assert (tmp_path / "cache" / ("r" * 40) / "papi-seed0.json").is_file()
