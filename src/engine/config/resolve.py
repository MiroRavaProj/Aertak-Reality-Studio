# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The one place parsed CLI arguments become the run's config objects."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from engine.config.config import (
    ADAM_EPS,
    ALPHA_CAP,
    NEAR_PER_EXTENT,
    AdamLRs,
    AppearanceConfig,
    DeadSplatConfig,
    DensifyConfig,
    IspConfig,
    LossConfig,
    MeanNoiseConfig,
    RasterConfig,
    RecycleConfig,
    RegularizationConfig,
    ScheduleConfig,
    ShaderSpecialization,
    StbnConfig,
    StructureConfig,
    ViewSizeConfig,
    WarpConfig,
)
from engine.config.config_types import DensificationMode, LearningRateRecipe, SplatKernel

if TYPE_CHECKING:
    import argparse

# The quality recipe: measured +0.37 dB at SH0 for ~11% more training time.
QUALITY_OPACITY_LR_FACTOR = 0.7
QUALITY_SCALE_ROTATION_DECAY = (3.0, 0.5)


def shader_specialization(args: argparse.Namespace) -> ShaderSpecialization:
    """Compile-time policy; needed before the scene, when the device is created."""
    fraction = float(args.stbn_pixel_fraction)
    enabled = fraction < 1.0
    # A warmup starts at full density, which a shrunken stage could not hold.
    staged = 0.0 if int(args.stbn_warmup_iters) > 0 else float(args.stbn_max_fraction or 0.0)
    return ShaderSpecialization(
        backward_pixel_stride=args.backward_pixel_stride,
        hardness_is_one=float(args.extinction_hardness) <= 1.0,
        raster_depth=(float(args.depth_points) > 0.0 or float(args.depth_distortion) > 0.0
                      or float(args.normal_consistency) > 0.0),
        depth_distortion=float(args.depth_distortion) > 0.0,
        depth_normals=float(args.normal_consistency) > 0.0,
        stbn_enabled=enabled,
        stbn_staged_fraction=(max(staged, fraction) if enabled and staged else 0.0),
        adam_bf16=args.adam_moments in ("bf16", "sh8"),
        adam_sh8=args.adam_moments == "sh8",
        splat_kernel=SplatKernel(args.splat_kernel),
        splat_profile_power=float(args.splat_profile_power),
        splat_profile_onset=float(args.splat_profile_onset),
        adam_eps=float(getattr(args, "adam_eps", ADAM_EPS)),
        alpha_cap=float(getattr(args, "alpha_cap", ALPHA_CAP)),
    )


@dataclass(frozen=True)
class RunConfig:
    """Every config object of one run, resolved from its arguments and scene extent."""

    densify_mode: DensificationMode
    schedule: ScheduleConfig
    raster: RasterConfig
    loss: LossConfig
    regularization: RegularizationConfig
    appearance: AppearanceConfig
    stbn: StbnConfig
    densify: DensifyConfig
    structure: StructureConfig
    base_lrs: AdamLRs
    position_lr_max_steps: int
    # Scale and rotation LR multipliers at the first and the last step.
    scale_rotation_lr_decay: tuple[float, float]
    # The scale LR's own exponential decay over the run, to this times its start (--scale-lr-final-ratio; 1 = off).
    scale_lr_final_ratio: float = 1.0
    ppisp: bool = False
    isp: IspConfig = IspConfig()
    warp: WarpConfig = WarpConfig()
    view_size: ViewSizeConfig = ViewSizeConfig()
    dead_splats: DeadSplatConfig = DeadSplatConfig()
    recycle: RecycleConfig = RecycleConfig()
    mean_noise: MeanNoiseConfig = MeanNoiseConfig()
    # The fused per-splat step (#94), on by default on the command line; arguments without it read as off.
    fused_step: bool = False

    @classmethod
    def from_args(cls, args: argparse.Namespace, scene_extent: float) -> RunConfig:
        mode = DensificationMode(args.densify_mode)
        loss, base_lrs = _loss_and_lrs(args, mode)
        base_lrs, scale_rotation_lr_decay = _apply_recipe(
            base_lrs, LearningRateRecipe(args.lr_recipe))
        schedule = _schedule(args, mode)
        return cls(
            densify_mode=mode,
            schedule=schedule,
            raster=RasterConfig(
                z_near_cull=(args.z_near_cull if getattr(args, "z_near_cull", None) is not None
                             else NEAR_PER_EXTENT * scene_extent),
                cluster_cull=args.cluster_cull,
                mip_enabled=args.mip_splatting,
                kernel_size=(args.mip_kernel_size if args.mip_splatting
                             else RasterConfig.kernel_size),
            ),
            loss=loss,
            regularization=RegularizationConfig(opacity_weight=args.opacity_reg,
                                                scale_weight=args.scale_reg,
                                                anisotropy_weight=args.anisotropy_reg,
                                                max_anisotropy=args.max_anisotropy,
                                                flatness_weight=float(args.flatness_reg),
                                                sh_smoothness=args.sh_smoothness,
                                                colour_range=args.colour_range,
                                                colour_range_weight=args.colour_range_weight,
                                                opacity_decay=float(getattr(args, "opacity_reg_decay", 1.0))),
            appearance=AppearanceConfig(sh_degree=args.sh_degree,
                                        band_interval=_sh_band_interval(args, schedule.optimization_steps)),
            stbn=_stbn(args),
            densify=DensifyConfig(
                t_opacity=args.t_opacity,
                t_big_scale=args.t_big_scale * scene_extent,
                t_opacity_reset_value=args.opacity_reset_value,
                reset_relative=args.sad_relative_reset,
                reset_decay=args.sad_reset_decay,
            ),
            structure=StructureConfig(
                n_scoring_views=args.n_scoring_views,
                tau_split=args.sad_tau_split,
                tau_prune=args.sad_tau_prune,
                grad_threshold=args.sad_grad_threshold,
                split_power=args.sad_split_power,
                max_split_factor=args.sad_max_split_factor,
                ks_scale_power=args.sad_ks_scale_power,
                t_opacity=args.sad_structure_min_opacity,
                opacity_cap=args.sad_opacity_cap,
                dense_scale=args.grow_scale3d * scene_extent,
                rank_split_families=args.preset in ("quality", "quality+"),
                detailed_diagnostics=bool(args.densify_diag),
            ),
            base_lrs=base_lrs,
            position_lr_max_steps=(schedule.optimization_steps if args.position_lr_max_steps <= 0
                                   else args.position_lr_max_steps),
            scale_rotation_lr_decay=scale_rotation_lr_decay,
            scale_lr_final_ratio=float(getattr(args, "scale_lr_final_ratio", 1.0)),
            ppisp=args.ppisp,
            isp=_isp(args),
            warp=_warp(args),
            view_size=_view_size(args),
            dead_splats=_dead_splats(args),
            recycle=_recycle(args),
            mean_noise=_mean_noise(args),
            fused_step=getattr(args, "fused_step", "off") == "on",
        )


def _isp(args: argparse.Namespace) -> IspConfig:
    """The per-photo ISP (#75); arguments a caller does not have read as the defaults."""
    d = IspConfig()
    return IspConfig(gauge=str(getattr(args, "ppisp_gauge", d.gauge)),
                     colour=str(getattr(args, "ppisp_colour", d.colour)),
                     response=bool(getattr(args, "ppisp_response", d.response)),
                     chroma_lr=float(getattr(args, "ppisp_chroma_lr", d.chroma_lr)),
                     optimizer=str(getattr(args, "ppisp_optimizer", d.optimizer)),
                     grid=bool(getattr(args, "ppisp_grid", d.grid)),
                     grid_tv=float(getattr(args, "ppisp_grid_tv", d.grid_tv)),
                     grid_lr=float(getattr(args, "ppisp_grid_lr", d.grid_lr)),
                     grid_start=int(getattr(args, "ppisp_grid_start", d.grid_start)))


def _warp(args: argparse.Namespace) -> WarpConfig:
    """The calibration warp (#77); arguments a caller does not have read as the defaults (off)."""
    d = WarpConfig()
    return WarpConfig(enabled=bool(getattr(args, "calibration_warp", d.enabled)),
                      grid=int(getattr(args, "calibration_warp_grid", d.grid)),
                      start=int(getattr(args, "calibration_warp_start", d.start)),
                      step=float(getattr(args, "calibration_warp_step", d.step)),
                      smooth=float(getattr(args, "calibration_warp_smooth", d.smooth)))


def _view_size(args: argparse.Namespace) -> ViewSizeConfig:
    """The view-relative size limit (#71); arguments a caller does not have read as off."""
    defaults = ViewSizeConfig()
    return ViewSizeConfig(
        limit=max(float(getattr(args, "max_view_size", defaults.limit)), 0.0),
        penalty=max(float(getattr(args, "view_size_penalty", defaults.penalty)), 0.0),
        clip=float(getattr(args, "view_size_clip", defaults.clip)),
        hinge=getattr(args, "view_size_hinge", defaults.hinge),
        clip_opacity=bool(getattr(args, "view_size_clip_opacity", defaults.clip_opacity)),
        stats=bool(getattr(args, "view_size_stats", defaults.stats)),
    )


def end_of_run_cadence(every: int | None, iters: int) -> int:
    """A pass's cadence in iterations; None (the default) runs it once, on the last step."""
    return iters if every is None else every


def _schedule(args: argparse.Namespace, mode: DensificationMode) -> ScheduleConfig:
    return ScheduleConfig(
        iterations=args.iters,
        densify_from=args.densify_from,
        densify_to=args.densify_to,
        densify_every=args.densify_every,
        reset_every=args.reset_every,
        densify_mode=mode,
        sad_structure_every=args.sad_structure_every,
        sad_accum_every=args.sad_accum_every,
        preview_every=end_of_run_cadence(args.preview_every, args.iters),
        log_every=args.log_every,
        render_all_every=args.render_all_every,
        eval_every=end_of_run_cadence(args.eval_every, args.iters) if args.evaluation else 0,
        psnr_curve_enabled=bool(args.psnr_curve),
        psnr_curve_every=args.psnr_curve_every,
        morton_every=args.morton_every,
        stream_every=args.stream_every,
        mip_enabled=bool(args.mip_splatting),
        eval_iters=tuple(sorted(set(args.eval_iters or ()))) if args.evaluation else (),
        prune_blend_weight=float(args.prune_blend_weight),
        prune_blend_from=int(args.prune_blend_from),
        render_all_on_preview=bool(args.evaluation),
        until_convergence=args.preset == "quality+",
        opacity_control=str(getattr(args, "opacity_control", "reset")),
    )


def _loss_and_lrs(args: argparse.Namespace,
                  mode: DensificationMode) -> tuple[LossConfig, AdamLRs]:
    """SAD-GS runs train with SADGS's loss and learning rates unless told otherwise."""
    if mode == DensificationMode.STRUCTURE_AWARE and args.sad_match_loss_lrs:
        print(f"[SAD] matching SADGS loss + LRs: lambda_l2={args.sad_lambda_l2}, "
              f"lambda_ssim={args.lambda_ssim}, scale_lr=0.01, rot_lr=0.002, "
              f"opacity_lr=0.05, sh0_lr=0.0025")
        return (LossConfig(alpha_weight=args.w_alpha, ssim_weight=args.lambda_ssim,
                           l2_weight=args.sad_lambda_l2, solid_weight=args.w_solid,
                           depth_points_weight=float(args.depth_points),
                           depth_distortion_weight=float(args.depth_distortion),
                           normal_consistency_weight=float(args.normal_consistency)),
                AdamLRs(scale=0.01, rot=0.002, opacity=0.05, color=0.0025))
    return (LossConfig(alpha_weight=args.w_alpha, ssim_weight=args.lambda_ssim,
                       l2_weight=args.lambda_l2, solid_weight=args.w_solid,
                       depth_points_weight=float(args.depth_points),
                       depth_distortion_weight=float(args.depth_distortion),
                       normal_consistency_weight=float(args.normal_consistency)),
            AdamLRs())


def _apply_recipe(lrs: AdamLRs, recipe: LearningRateRecipe) -> tuple[AdamLRs, tuple[float, float]]:
    if recipe == LearningRateRecipe.QUALITY:
        return (replace(lrs, opacity=lrs.opacity * QUALITY_OPACITY_LR_FACTOR),
                QUALITY_SCALE_ROTATION_DECAY)
    return lrs, (1.0, 1.0)


def _sh_band_interval(args: argparse.Namespace, optimization_steps: int) -> int:
    """0 = auto: the last SH band turns on by half the run.

    The 3DGS constant (1000) assumes 30k iterations; a 3k run would barely train degree 3.
    """
    if args.sh_band_interval > 0:
        return args.sh_band_interval
    if args.sh_degree <= 0:
        return max(1, optimization_steps)
    return max(1, optimization_steps // (2 * args.sh_degree))


def _dead_splats(args: argparse.Namespace) -> DeadSplatConfig:
    # getattr: namespaces built before #68 (tests, older callers) have none of these flags.
    return DeadSplatConfig(
        weight=float(getattr(args, "dead_weight", 0.0)),
        after_epochs=float(getattr(args, "dead_after_epochs", 0.0)),
        max_dead_fraction=float(getattr(args, "max_dead_fraction", DeadSplatConfig.max_dead_fraction)),
        stats=bool(getattr(args, "dead_splat_stats", False)),
    )


def _recycle(args: argparse.Namespace) -> RecycleConfig:
    # getattr: namespaces built before #69 have none of these flags.
    defaults = RecycleConfig()
    growth = getattr(args, "densify_growth", defaults.growth)
    return RecycleConfig(
        split_rule=getattr(args, "split_rule", defaults.split_rule),
        # --densify-mode none has no densify ticks to recycle on.
        growth=defaults.growth if str(getattr(args, "densify_mode", "")) == "none" else growth,
        churn=float(getattr(args, "recycle_churn", defaults.churn)),
        budget_factor=float(getattr(args, "budget_factor", defaults.budget_factor)),
    )


def _mean_noise(args: argparse.Namespace) -> MeanNoiseConfig:
    # getattr: namespaces built before #72 (tests, older callers) have none of these flags, and read as off.
    until = int(getattr(args, "mean_noise_until", 0) or 0)
    return MeanNoiseConfig(
        scale=max(float(getattr(args, "mean_noise", 0.0)), 0.0),
        until=until if until > 0 else int(args.densify_to),
        opacity=float(getattr(args, "mean_noise_opacity", MeanNoiseConfig.opacity)),
        gate=str(getattr(args, "mean_noise_gate", MeanNoiseConfig.gate)),
        seed=int(getattr(args, "seed", 0)),
    )


def _stbn(args: argparse.Namespace) -> StbnConfig:
    # backward_compacted must match whether STBN_ENABLED was compiled in.
    return StbnConfig(
        pixel_fraction=float(args.stbn_pixel_fraction),
        warmup_iters=int(args.stbn_warmup_iters),
        backward_compacted=shader_specialization(args).stbn_enabled,
        source=str(args.stbn_source),
        file_path=str(args.stbn_file),
        seed=int(args.stbn_seed),
        independent=bool(args.stbn_independent),
        select_mode=str(args.stbn_select_mode),
    )
