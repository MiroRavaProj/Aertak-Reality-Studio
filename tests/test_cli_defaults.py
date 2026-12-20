# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Characterization test: freeze the v2 trainer CLI surface + effective defaults.

The refactor brief lists "CLI flag names or acceptance surface" and "effective
defaults" as NON-NEGOTIABLE. This asserts the FULL parsed-default namespace of
``build_parser()``, so any added / removed / renamed flag or changed default
fails loudly and forces a conscious update.

The parser now lives in ``engine.frontend.cli`` (it was a scripts shim), so the
import below points there rather than at ``v2_train`` — which keeps this contract
test independent of the whole application's import graph. ``EXPECTED_DEFAULTS``
stays the contract the extracted parser must reproduce byte-for-byte, including for
the flags ``cli.py`` mounts from the shared ``engine.frontend.settings`` table.
"""

from __future__ import annotations

from engine.backend.compute.device import default_backend
from engine.frontend.cli import build_parser

# dest -> default, exactly as build_parser() defines today. This is the frozen
# CLI contract. The former quirky `store_true, default=True` flags were fixed by
# the CLI/config-correctness refactor: cluster_cull / sad_relative_reset are now
# BooleanOptionalAction (still default True, but --no-... can disable them), and
# the three overlapping densify booleans (simple / importance / structure) were
# replaced by the single --densify-mode choice (default "structure_aware").
EXPECTED_DEFAULTS = {
    "scene": "datasets/360_v2/bicycle",
    "preset": "balanced",
    "iters": 3000,
    "scene_size": "standard",
    "scene_extent": 0.0,
    "lr_recipe": "short",
    "stereo_init": True,
    # 0 == follow --iters (app._resolve_position_lr_max_steps). It used to be a
    # hard 3000 that silently disagreed with any other --iters.
    "position_lr_max_steps": 0,
    "scale_lr_final_ratio": 0.25,
    "downsample": None,
    "width": None,
    "height": None,
    "face_sets": 2,
    "eval_face_set": 0,
    "common_size": False,
    "preview_every": 0,
    # Loss/PSNR sampling for the viewer's LOSS graph and log lines; each tick re-renders. 0 = off.
    "log_every": 0,
    "render_all_every": 0,
    "evaluation": False,
    "eval_every": None,
    "eval_holdout": 1,
    "eval_holdout_stride": 8,
    "psnr_curve": False,
    "psnr_curve_every": 0,
    "densify_every": 100,
    "densify_from": 100,
    "densify_to": 1900,
    "n_scoring_views": 10,
    "t_opacity": 0.005,
    "t_big_scale": 0.1,
    "prune_scale3d": 0.1,
    "prune_blend_weight": 0.2,
    "prune_blend_from": 900,
    # The dead-splat test (#68) is off until a benchmark chooses its defaults.
    "dead_weight": 0.02,
    "dead_after_epochs": 2.0,
    "max_dead_fraction": 0.02,
    "dead_splat_stats": False,
    # The long-axis split and dead-splat recycling (#69) are off until the baseline chooses.
    "split_rule": "long-axis",
    "densify_growth": "recycle",
    "recycle_churn": 0.0,
    "budget_factor": 0.0,
    "reset_every": 1200,
    "opacity_reg": 0.01,
    # The opacity regularizer (#70) and its decay; resets stay the default until a benchmark decides.
    "opacity_reg_decay": 1.0,
    "opacity_control": "reg",
    # Exploration noise on faint splats (#72), off until a benchmark decides; 0 = until --densify-to.
    "mean_noise": 0.0,
    "mean_noise_until": 0,
    "mean_noise_opacity": 0.005,
    "mean_noise_gate": "opacity",
    "fused_step": "on",
    # Training-core switches for recipe sweeps, each at today's value.
    "adam_eps": 1e-15,
    "alpha_cap": 0.999,
    "scale_reg": 0.0,
    "anisotropy_reg": 0.0,
    "max_anisotropy": 10.0,
    "export_cleanup": False,
    "sky_model": "",
    "w_alpha": 0.0,
    "w_solid": 0.1,
    "depth_points": 0.0,
    "depth_distortion": 0.0,
    "normal_consistency": 0.0,
    "flatness_reg": 0.0,
    "lambda_ssim": 0.2,
    "max_splats": 2_600_000,
    "max_sort_pairs": None,
    "final_splat_fraction": 1.0,
    "z_near_cull": None,   # 1e-4 of the scene extent (#105)
    "profile_every": 0,
    "morton_every": 0,
    "cluster_cull": True,
    "densify_mode": "structure_aware",
    "sad_tau_split": 0.64,
    "sad_tau_prune": 0.8,
    "sad_grad_threshold": 1e-5,
    "sad_accum_every": 10,
    "sad_structure_every": 500,
    "sad_freq_grad_threshold": 0.00002,
    "sad_split_power": 0.5,
    "sad_max_split_factor": 2,
    "sad_ks_scale_power": 1.0,
    "sad_structure_min_opacity": 0.1,
    "sad_opacity_cap": 0.8,
    "sad_relative_reset": True,
    "sad_reset_decay": 0.1,
    "densify_diag": False,
    "sad_match_loss_lrs": 1,
    "sad_lambda_l2": 0.0,
    "lambda_l2": 0.0,
    "grad_thresh": 0.00058,
    "no_viewer": False,
    "launch_viewer": False,
    "wait_for_viewer": False,
    "hub": False,
    "stream_every": 10,
    "vram_budget_gib": 0.0,
    "image_residency": "auto",
    "adam_moments": "sh8",
    "splat_kernel": "gaussian",
    "splat_profile_power": 1.0,
    "splat_profile_onset": 0.0,
    "backend": default_backend(),  # metal on macOS (the only GPU API it has), vulkan elsewhere
    "seed": 0,
    "mip_splatting": True,
    "mip_kernel_size": 0.1,
    "sh_degree": 2,
    "sh_band_interval": 0,
    # Both colour terms of the Adam step are off until a benchmark chooses their defaults.
    "sh_smoothness": 0.0,
    "colour_range": True,
    "colour_range_weight": 6.3e-3,
    "colour_grad_stats": "",
    # The view-relative size limit (#71) is off until a benchmark chooses its defaults.
    "max_view_size": 0.3,
    "view_size_penalty": 1.0,
    "view_size_clip": 1.5,
    "view_size_hinge": "coupled",
    "view_size_clip_opacity": True,
    "view_size_stats": False,
    "ppisp": True,
    "ppisp_colour": "chroma",
    "ppisp_gauge": "gain",
    "ppisp_response": True,
    "ppisp_chroma_lr": 0.01,
    "ppisp_optimizer": "adagrad",
    # The bilateral grid (#76) is off until a benchmark shows it helps.
    "ppisp_grid": False,
    "ppisp_grid_tv": 10.0,
    "ppisp_grid_lr": 0.04,
    "ppisp_grid_start": 1000,
    # The calibration warp (#77) is off until a benchmark shows it helps.
    "calibration_warp": False,
    "calibration_warp_grid": 9,
    "calibration_warp_start": 1000,
    "calibration_warp_step": 0.5,
    "calibration_warp_smooth": 0.05,
    "eval_align": "auto",
    "appearance_start": "anchor",
    "sample_mode": "sadgs",
    "run_name": None,
    "natural_vignetting": False, "lens_strength": None, "auto_lens": True,
    "init_opacity": 0.1,
    "grow_scale3d": 0.001,
    "opacity_reset_value": 0.01,
    "profile_run": False,
    "capture_iter": 0,
    "capture_external": False,
    "capture_frames": 240,
    "nsight_debug_names": None,
    "flat_bucket_backward": True,
    "backward_pixel_stride": 1,
    # STBN sparse supervision: 1.0 = every pixel (bit-identical to no STBN); see docs/stbn_pixel_sampling.md.
    # stbn_max_fraction 0 = the diagnostic staged-array override off.
    "stbn_pixel_fraction": 1.0,
    "stbn_warmup_iters": 0,
    "stbn_max_fraction": 0.0,
    "stbn_source": "nvidia",
    "stbn_file": "",
    # Global slice threshold: the faithful reading of the NVIDIA asset. The
    # per-tile-rank variant is kept as a selectable ablation.
    "stbn_select_mode": "global",
    "stbn_seed": 0,
    "stbn_independent": False,
    "extinction_hardness": 1.0,
    "extinction_hardness_warmup": 500,
    "final_test_psnr": False,
    "compute_final_metrics": False,
    "save_ply": False,
    "survey": None,
    "survey_out": None,
    "survey_steps": ("align", "train", "ortho"),
    "survey_image_size": 1600,
    "survey_video_stride": 2,
    "survey_exclude": [],
    "survey_aligner": "gps",
    "survey_panoramas": "auto",
    "survey_hide_below": 0.0,
    "survey_lens": "remove",
    "survey_pictures": "copies",
    # Evaluation and profiling are opt-in.
    "run_report": False,
    "save_test_renders": False,
    "render_fps_frames": 0,
    "stage_timing_every": 0,
    # None (not ()) so "no explicit ladder" is distinguishable from "an empty
    # one was passed"; ScheduleConfig.from_args normalizes both to ().
    "eval_iters": None,
    "eval_lpips": False,
    "write_ground_truths": False,
}


def test_cli_defaults_frozen() -> None:
    """Every CLI default matches the frozen contract (values AND flag set)."""
    args = build_parser().parse_args([])
    assert vars(args) == EXPECTED_DEFAULTS


def test_cli_flag_set_frozen() -> None:
    """The exact set of dest names is frozen — catches a flag added or removed
    even independently of its default value."""
    args = build_parser().parse_args([])
    assert set(vars(args)) == set(EXPECTED_DEFAULTS)


def test_cli_backend_choices() -> None:
    """Backend is restricted to the supported RHI backends."""
    assert build_parser().parse_args(["--backend", "d3d12"]).backend == "d3d12"
    assert build_parser().parse_args(["--backend", "vulkan"]).backend == "vulkan"
    assert build_parser().parse_args(["--backend", "metal"]).backend == "metal"
