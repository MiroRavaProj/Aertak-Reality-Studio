# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Responsibility-specific immutable configuration objects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from engine.config.config_types import DensificationMode, SplatKernel


QUALITY_STEPS = 3500

# --opacity-control (#70): periodic resets (today), the opacity regularizer alone, or one reset and then it.
OPACITY_CONTROLS = ("reset", "reg", "both")

# Training lengths near a camera, per unit of scene extent, so that a model trains the same at any
# scale (#105). Chosen to match the old absolute values (0.01 and 0.2) at an extent of 100.
NEAR_PER_EXTENT = 1e-4             # near plane and bin cull
MIP_MIN_DEPTH_PER_EXTENT = 2e-3    # cameras nearer than this don't set a splat's 3D filter
POSITION_UNIT_PER_EXTENT = 1e-2    # the unit the position gradient is stored and optimised in
KNN_FLOOR_PER_EXTENT_SQ = 1e-11    # smallest squared k-NN distance of an initial splat

# Shader defaults a run can change: Adam's epsilon in every splat Adam step (--adam-eps), and the largest alpha
# one splat has at a pixel, the same in the forward and every backward (--alpha-cap).
ADAM_EPS = 1e-8
ALPHA_CAP = 0.999


@dataclass(frozen=True)
class RasterConfig:
    """Projection, binning, culling, and Mip-Splatting policy."""

    z_near_cull: float = 0.01
    cluster_cull: bool = True
    mip_enabled: bool = False
    kernel_size: float = 0.3


@dataclass(frozen=True)
class AppearanceConfig:

    sh_degree: int = 0
    band_interval: int = 1000

    @property
    def enabled(self) -> bool:
        return self.sh_degree > 0


@dataclass(frozen=True)
class IspConfig:
    """The per-photo ISP of the training loss (#75): its colour model, its gauge and how it learns.

    ``gauge``: "gain" keeps the views' arithmetic mean gain at one, so the canonical model is as bright as
    the average photo; "stops" keeps their mean exposure in stops at zero (the geometric mean gain), which
    makes it darker by the spread of the exposures. ``colour``: "chroma", a homography of chromaticity that
    keeps intensity (8 parameters), or "white_balance", red and blue gains of unit geometric mean."""

    # Measured against "stops", "white_balance" and "adam" (with the anchored start), raw held-out PSNR, mean of
    # seeds 0 and 1: Charlie +0.08 dB, Papi +0.05, Paestum +0.80; SSIM within 0.0015.
    gauge: str = "gain"
    colour: str = "chroma"
    # A tone response per channel, and chroma at a quarter of exposure's rate (AdaGrad takes 2.5 times this).
    # Without the response and at 0.04 (0.1 like exposure), training at 1/100 of the scene's size grows 2 %
    # more splats than at full size (#149); they stay options until that is fixed.
    response: bool = True
    chroma_lr: float = 0.01
    optimizer: str = "adagrad"
    # The per-photo bilateral grid on top of the ISP (#76), after it. Its smoothness (total variation)
    # weight, AdaGrad rate and first step.
    grid: bool = True
    grid_tv: float = 10.0
    grid_lr: float = 0.04
    grid_start: int = 1000

    GAUGES = ("gain", "stops")
    COLOURS = ("chroma", "white_balance")
    OPTIMIZERS = ("adam", "adagrad")


@dataclass(frozen=True)
class WarpConfig:
    """The calibration warp (#77): each training photo is resampled through a small smooth warp fitted to the
    render, so a camera a little off does not blur the model. ``grid`` control points per side, from step
    ``start``; ``step`` is the fraction of each Gauss-Newton step taken, ``smooth`` the neighbour prior
    relative to the photo's curvature."""

    enabled: bool = True
    grid: int = 9
    start: int = 1000
    step: float = 0.5
    smooth: float = 0.05


@dataclass(frozen=True)
class CompositorConfig:
    """Front-to-back extinction/compositing policy."""
    extinction_hardness: float = 1.0


@dataclass(frozen=True)
class DensificationProperties:
    structure_tensor_texture: Any = None
    structure_kwargs: dict[str, Any] | None = None
    # Sum each splat's blend weight into the densify window (blend-weight pruning).
    track_blend_weight: bool = False
    # Accumulate the per-step screen gradient densification thresholds on.
    track_screen_grad: bool = True
    # Keep each splat's decayed peak blend weight max(alpha * T) (the dead-splat test, #68).
    track_peak: bool = False
    # Store the step on each splat the backward renders (the not-rendered test, #68).
    track_rendered: bool = False
            

@dataclass(frozen=True)
class LossConfig:
    """Image-space objective weights owned by :class:`ImageLoss`."""

    alpha_weight: float = 0.0
    ssim_weight: float = 0.2
    l2_weight: float = 0.0
    # Pulls what the photos show to full opacity, whatever its colour; not used with alpha_weight.
    solid_weight: float = 0.0
    # Pulls the rendered surface (the median depth) to the alignment's points seen in each photo (#52); 0 = off.
    depth_points_weight: float = 0.0
    # Keeps the weight along each ray together: the weighted variance of ln(depth) per pixel (#52); 0 = off.
    depth_distortion_weight: float = 0.0
    # Holds the rendered normal (the splats' shortest axes) to the normal of the rendered depth (#52); 0 = off.
    normal_consistency_weight: float = 0.0


# The base-colour range pulls a colour below 0 back this many times harder than one above 1.
COLOUR_RANGE_LOW_FACTOR = 26.0


@dataclass(frozen=True)
class RegularizationConfig:
    """Per-primitive regularization weights: scale and elongation as gradient terms, and the opacity and
    colour terms that the Adam step applies itself."""
    # lambda0 of the opacity regularizer on rendered splats (#70), as lambda * mean(opacity): Adam adds
    # lambda(t) * (x >= 0 ? 0.25 : sigmoid(x)(1 - sigmoid(x))) / N to the opacity logit's gradient, with lambda(t) = lambda0 (p + 1) (1 - t / T)^p. 0 = off.
    opacity_weight: float = 0.0
    scale_weight: float = 0.0
    anisotropy_weight: float = 0.0
    max_anisotropy: float = 10.0
    # w * mean(smallest scale) (#52): flat splats, each with a normal (its shortest axis). 0 = off.
    flatness_weight: float = 0.0
    # Decoupled decay per step of the SH rest coefficients at band 1; band l decays l(l+1)/2 times
    # faster, so the bands that can tell one photo's direction from its neighbours cost most. 0 = off.
    sh_smoothness: float = 0.0
    # Squared hinge that pulls the base colour 0.5 + SH_C0 * sh0 into [0, 1], per channel.
    colour_range: bool = False
    # The hinge's weight above 1; below 0 it is COLOUR_RANGE_LOW_FACTOR times this (a negative colour
    # is never a real surface). 6.3e-3 and 26 give the gradient 0.001 (dc - 0.5 / SH_C0) above and 0.026 below
    # on sh0, the default base-colour pull.
    colour_range_weight: float = 6.3e-3
    # The power p of the opacity regularizer's decay; 0 = a constant weight.
    opacity_decay: float = 1.0

    def opacity_weight_at(self, step: int, steps: int, start: int = 0) -> float:
        """lambda(t) = lambda0 (p + 1) (1 - t / T)^p: its mean over the run is lambda0, and it ends at 0.
        Nothing before ``start`` (the one reset of --opacity-control both)."""
        if self.opacity_weight <= 0.0 or step <= start:
            return 0.0
        p = max(float(self.opacity_decay), 0.0)
        left = 1.0 - min(max(step / max(steps, 1), 0.0), 1.0)
        return float(self.opacity_weight * (p + 1.0) * left ** p) if p > 0.0 else float(self.opacity_weight)

    @property
    def colour_range_weights(self) -> tuple[float, float]:
        """(above 1, below 0) weights of the base-colour hinge; both 0 when it is off."""
        if not self.colour_range or self.colour_range_weight <= 0.0:
            return 0.0, 0.0
        return self.colour_range_weight, COLOUR_RANGE_LOW_FACTOR * self.colour_range_weight


VIEW_SIZE_HINGES = ("decoupled", "coupled")


@dataclass(frozen=True)
class ViewSizeConfig:
    """View-relative size limit per splat (#71): how large a splat's 1/255 sphere may look, as tan(theta / 2),
    from the nearest camera that renders it. A ratio with no length, image size or field of view in it.

    A soft hinge on the log-scales in every Adam step, and a hard clip on densify ticks. ``limit`` 0 = off, and
    every value at off leaves training bit-identical.
    """
    # The largest view size allowed: 0.3 is a sphere spanning about 33 degrees. 0 = off.
    limit: float = 0.0
    # Hinge shrink in scale learning-rate steps per octave over the limit. 0 = no hinge.
    penalty: float = 1.0
    # The most one densify tick shrinks an oversize splat by (a factor). 1 or less = no clip.
    clip: float = 1.5
    # "decoupled": the hinge acts on the log-scales after the Adam update, so the moments describe the photo
    # loss alone. "coupled": added to the gradient, scaled by Adam's denominator.
    hinge: str = "decoupled"
    # A clipped splat's logit opacity rises by 3 ln f, up to max(logit, 5), so it can still be split.
    clip_opacity: bool = False
    # Debug: on every densify tick, log the share of splats over 0.1 / 0.2 / 0.3 (with the limit off too).
    stats: bool = False

    def __post_init__(self) -> None:
        if self.hinge not in VIEW_SIZE_HINGES:
            raise ValueError(f"view-size hinge must be one of {VIEW_SIZE_HINGES}, not {self.hinge!r}")

    @property
    def enabled(self) -> bool:
        return self.limit > 0.0

    @property
    def tracked(self) -> bool:
        """Whether the training keeps each splat's nearest camera distance (one more 8 B per splat)."""
        return self.enabled or self.stats

    @property
    def hinge_penalty(self) -> float:
        return float(self.penalty) if self.enabled and self.penalty > 0.0 else 0.0

    @property
    def clip_factor(self) -> float:
        """The clip's largest shrink factor; 1 = no clip."""
        return float(self.clip) if self.enabled and self.clip > 1.0 else 1.0
# A splat is "large" in the dead-splat statistics above this share of the scene extent (1 m at 100 m).
LARGE_SPLAT_PER_EXTENT = 0.01


@dataclass(frozen=True)
class DeadSplatConfig:
    """The dead-splat test of the densify ticks (#68), off by default.

    A splat is dead when its peak contribution w = max alpha * T, decayed with a half-life of one epoch,
    is under ``weight``; when no view rendered it for ``after_epochs`` epochs; or when its mean, scale
    or rotation is not finite. ``stats`` only measures: a log line per tick, nothing is removed by it.
    """
    weight: float = 0.0               # the starting floor tau on w; 0 = rule 2 off
    after_epochs: float = 0.0         # 0 = rule 3 off
    max_dead_fraction: float = 0.02   # above this share dead by rule 2, the floor backs off
    min_weight: float = 0.005         # the lowest the floor backs off to
    stats: bool = False

    @property
    def tracks_peak(self) -> bool:
        return self.weight > 0.0 or self.stats

    @property
    def prunes(self) -> bool:
        """Whether densify ticks remove dead splats (``stats`` alone only measures)."""
        return self.weight > 0.0 or self.after_epochs > 0.0

    @property
    def enabled(self) -> bool:
        """Whether the backward tracks the peak or the rendered step, for the test or its statistics."""
        return self.tracks_peak or self.after_epochs > 0.0


# --split-rule (#69): how a densify tick splits a splat.
SPLIT_RULES = ("3dgs", "long-axis")
# --densify-growth (#69): "threshold" grows every splat over the gradient threshold and prunes the dead, as
# before; "recycle" makes as many splits, but their second halves fill dead slots first; "budget" recycles too
# and grows the count by a factor per tick instead of by the threshold.
DENSIFY_GROWTHS = ("threshold", "recycle", "budget")
# The long-axis split gives each half k times the parent's opacity, k going linearly from the first to the
# second over the run: the pair is about as opaque as the parent, and the excess fills the dip between halves.
LONG_AXIS_OPACITY = (0.5, 0.55)
# Recycling splits only live splats at least this opaque, so faint ones are not multiplied.
RECYCLE_MIN_OPACITY = 0.05
# Events per tick: c = max(CHURN_FLOOR, g - 1 + CHURN_MARGIN) of the live count, so relocation never starves
# growth. The budget factor g is clamped to BUDGET_FACTOR_RANGE.
CHURN_FLOOR = 0.10
CHURN_MARGIN = 0.05
BUDGET_FACTOR_RANGE = (1.02, 1.35)


@dataclass(frozen=True)
class RecycleConfig:
    """The split rule and dead-splat recycling of the densify ticks (#69). The defaults are today's training.

    ``churn`` caps the events of a tick (relocations, and growth in budget mode) at that share of the live
    splats; 0 = the automatic max(0.10, g - 1 + 0.05). ``budget_factor`` is g, the count's growth per tick;
    0 = what reaches the capacity at the last growth tick, (capacity / initial count)^(1 / ticks).
    """
    split_rule: str = "3dgs"
    growth: str = "threshold"
    churn: float = 0.0
    budget_factor: float = 0.0

    def __post_init__(self) -> None:
        if self.split_rule not in SPLIT_RULES:
            raise ValueError(f"split rule must be one of {SPLIT_RULES}, not {self.split_rule!r}")
        if self.growth not in DENSIFY_GROWTHS:
            raise ValueError(f"densify growth must be one of {DENSIFY_GROWTHS}, not {self.growth!r}")

    @property
    def long_axis(self) -> bool:
        return self.split_rule == "long-axis"

    @property
    def recycles(self) -> bool:
        """Whether densify ticks move dead splats onto splits instead of compacting them away."""
        return self.growth != "threshold"

    @property
    def budget(self) -> bool:
        return self.growth == "budget"


# --mean-noise-gate (#72): what the exploration noise's gate looks at.
MEAN_NOISE_GATES = ("opacity", "peak")


@dataclass(frozen=True)
class MeanNoiseConfig:
    """Exploration noise on the means of faint splats (#72), off by default.

    Each step, after the mean's Adam update, a splat the step rendered moves by
    ``scale_at(t) * gate * R diag(s) eps``, eps ~ N(0, I) from a hash of (seed, step, index): along its own axes, a
    share of its own size, so the same at any model size (#105). The gate is 3DGS-MCMC's
    ``sigmoid(-100 (opacity - self.opacity))``, open only for nearly transparent splats.
    """
    # lambda_n: the noise's standard deviation per axis, as a share of the splat's size along it, at the start
    # of the run and with the gate open (0.1 moves a 1 cm splat about 1 mm per step). It cools with the position
    # learning rate. 0 = off.
    scale: float = 0.0
    # The last step with noise; 0 = the last densify step (resolved by RunConfig).
    until: int = 0
    # The opacity at which the gate is half open.
    opacity: float = 0.005
    # "opacity", or "peak": the gate sees min(opacity, peak alpha * T) (#68), so an opaque splat that stays
    # hidden behind others explores like a faint one. Tracks the peak, 4 B per splat.
    gate: str = "opacity"
    seed: int = 0

    def __post_init__(self) -> None:
        if self.gate not in MEAN_NOISE_GATES:
            raise ValueError(f"mean-noise gate must be one of {MEAN_NOISE_GATES}, not {self.gate!r}")

    @property
    def enabled(self) -> bool:
        return self.scale > 0.0

    @property
    def peak_gate(self) -> bool:
        return self.enabled and self.gate == "peak"

    def active(self, step: int) -> bool:
        return self.enabled and step <= self.until

    def scale_at(self, step: int, mean_lr_ratio: float) -> float:
        """This step's dimensionless scale: lambda_n times the position learning rate over that of the first step
        (``LearningRateSchedule.mean_ratio``), 0 after ``until``."""
        if not self.active(step):
            return 0.0
        return float(self.scale * max(float(mean_lr_ratio), 0.0))


def tracking_buffers(dead: DeadSplatConfig | None, opacity_reg: float = 0.0,
                     view_size: ViewSizeConfig | None = None,
                     mean_noise: MeanNoiseConfig | None = None,
                     depth_loss: bool = False, depth_distortion: bool = False,
                     depth_normals: bool = False) -> dict[str, bool]:
    """Which optional per-splat buffers a run allocates at full size, keyed as ``buffers.allocate`` takes them.

    ``peak_weight`` and ``last_rendered`` (#68) are 4 B per splat each; the opacity regularizer (#70) and the
    exploration noise (#72) act only on the splats rendered this step, so they need the rendered step too, and
    the noise's peak gate the peak. ``view_size`` (#71) is the two view distances, 8 B per splat.
    ``depth_gradients`` (#52), only with a depth loss: its seed, 4 or 8 B per splat, and 16 B per pixel;
    ``depth_distortion`` adds 12 B per pixel and 8 B per checkpoint; ``depth_normals`` 48 B per pixel, 16 B per
    checkpoint and 16 B plus three seeds per splat."""
    dead = dead or DeadSplatConfig()
    noise = mean_noise or MeanNoiseConfig()
    sizes = {"view_size": view_size is not None and view_size.tracked,
             "peak_weight": dead.tracks_peak or noise.peak_gate,
             "last_rendered": dead.enabled or opacity_reg > 0.0 or noise.enabled}
    if depth_loss or depth_distortion or depth_normals:
        sizes["depth_gradients"] = True
    if depth_distortion:
        sizes["depth_distortion"] = True
    if depth_normals:
        sizes["depth_normals"] = True
    return sizes


@dataclass(frozen=True)
class StbnConfig:
    """Spatiotemporal-blue-noise pixel subsampling policy (off at 1.0).

    ``backward_compacted`` records whether STBN_ENABLED was compiled in; when off, the
    loss still zeroes unsampled pixels.
    """

    # Steady-state fraction rho of pixels each backward supervises.
    pixel_fraction: float = 1.0
    # Iterations spent ramping the density from 1.0 down to pixel_fraction.
    warmup_iters: int = 0
    backward_compacted: bool = False
    source: str = "nvidia"
    file_path: str = ""
    seed: int = 0
    # Random slice per step instead of the per-visit temporal walk (the ablation baseline).
    independent: bool = False
    # "global" (NVIDIA's point set) or "tile_rank" (k per 8x8 tile; degrades the blue mask).
    select_mode: str = "global"

    @property
    def enabled(self) -> bool:
        return self.pixel_fraction < 1.0


@dataclass(frozen=True)
class IterationEvents:
    iteration: int
    densify: bool
    opacity_reset: bool
    structure: bool
    preview: bool
    render_all: bool
    log: bool
    eval: bool
    psnr_curve: bool
    morton: bool
    mip_after_densify: bool   # recompute the 3D filter inside the densify block
    mip_periodic: bool         # standalone periodic recompute past densify_to
    blend_prune: bool = False  # this densify tick also prunes by blend weight
    after_reset: bool = False  # an opacity reset fell in the window this densify tick ends

@dataclass(frozen=True)
class StbnVariables:
    """This step's STBN mask slice and per-tile pixel budget.

    ``slice_index`` is the camera's visit count plus a per-camera phase, not the iteration:
    the mask's temporal axis tracks successive evaluations of the same image.
    """
    slice_index: int = 0
    pixels_per_tile: int = 0    # 0 => resolved to TILE_AREA (disabled) downstream


@dataclass(frozen=True)
class IterationContextualVariables:
    hardness_value: float
    sh_degree: int
    densification_variables: DensificationProperties | None = None
    contextual_stbn: StbnVariables | None = None
    ppisp_view_index: int | None = None
    # This step's opacity regularizer weight lambda(t) (#70); 0 = off.
    opacity_reg: float = 0.0
    # This step's exploration-noise scale (#72, MeanNoiseConfig.scale_at); 0 = off.
    mean_noise: float = 0.0


@dataclass
class AdamLRs:
    mean: float = 1.6e-4
    scale: float = 5e-3
    rot: float = 1e-3
    opacity: float = 2.5e-2
    color: float = 2.5e-3  # the SH0 learning rate
    # 6x 3DGS's 0.0025/20, which leaves bands 1-3 undertrained in a 3000-step run.
    sh_rest: float = 0.015 / 20.0


@dataclass(frozen=True)
class ShaderSpecialization:
    """Compile-time shader policy: the device's defines, or a hub run's own Slang session."""

    backward_pixel_stride: int = 1
    # Alpha-over-only compositor when the run's hardness stays <= 1.
    hardness_is_one: bool = False
    # The backward's compacted-visit loop over the STBN-selected pixels.
    stbn_enabled: bool = False
    # Diagnostic (--stbn-max-fraction): staged arrays sized to this tile fraction; 0 = full tile.
    stbn_staged_fraction: float = 0.0
    adam_bf16: bool = False
    # 8-bit SH-rest moments (#98), with bf16 for the others.
    adam_sh8: bool = False
    splat_kernel: SplatKernel = SplatKernel.GAUSSIAN
    splat_profile_power: float = 1.0
    splat_profile_onset: float = 0.0
    # The backward's depth gradient (#50), only with a depth loss: RASTER_DEPTH.
    raster_depth: bool = False
    adam_eps: float = ADAM_EPS      # ADAM_EPS
    alpha_cap: float = ALPHA_CAP    # RASTER_ALPHA_MAX
    # The depth distortion's sums in the depth forward and its terms in the backward (#52): DEPTH_DISTORTION.
    depth_distortion: bool = False
    # The normal consistency's sums and terms (#52): DEPTH_NORMALS.
    depth_normals: bool = False


@dataclass(frozen=True)
class ScheduleConfig:
    """The per-iteration schedule knobs ``TrainingSchedule`` turns into events."""

    iterations: int
    densify_from: int
    densify_to: int
    densify_every: int
    reset_every: int
    densify_mode: DensificationMode
    sad_structure_every: int
    sad_accum_every: int
    preview_every: int
    log_every: int
    render_all_every: int
    eval_every: int
    psnr_curve_enabled: bool
    psnr_curve_every: int
    morton_every: int
    stream_every: int
    mip_enabled: bool
    # Extra eval checkpoints, union-ed with the eval_every cadence.
    eval_iters: tuple[int, ...] = ()
    # Blend-weight pruning on densify ticks, in pixels per megapixel (--prune-blend-weight); 0 = off.
    prune_blend_weight: float = 0.2
    # First pruning tick; 0 = the last densify tick, a single cleanup pass.
    prune_blend_from: int = 0
    # Previews also render every camera; --no-evaluation vetoes that.
    render_all_on_preview: bool = True
    until_convergence: bool = False
    # How opacity is kept honest (#70): "reset" (periodic resets, today), "reg" (no resets, the
    # regularizer alone), "both" (one early reset at reset_every, the regularizer after it).
    opacity_control: str = "reset"

    @property
    def optimization_steps(self) -> int:
        return QUALITY_STEPS if self.until_convergence else self.iterations

    @property
    def blend_prune_start(self) -> int:
        return self.prune_blend_from or self.densify_to


@dataclass
class DensifyConfig:
    """Shared simple-densify and opacity-reset thresholds."""
    # Prune floor; must stay below t_opacity_reset_value or a reset prunes every splat.
    t_opacity: float = 0.005
    t_big_scale: float = 0.1        # prune if max_scale > this (world-space floater removal)
    t_opacity_reset_value: float = 0.01  # reset opacity to this value (clamp mode)
    # True: scale opacity by reset_decay (SADGS, keeps the ordering); False: clamp (gsplat).
    reset_relative: bool = False
    reset_decay: float = 0.1


@dataclass
class StructureConfig:
    """Structure-aware densification (SAD-GS, arXiv 2604.28016), with SADGS's gates.

    split = high_ratio > tau_split and the gradient is high; prune = low_ratio >
    tau_prune; per-axis split factor n_k = ceil(eta_max_k ** split_power).
    """
    n_scoring_views: int = 10        # views sampled per offline scoring step
    tau_split: float = 0.8
    tau_prune: float = 0.8
    grad_threshold: float = 1e-5     # SADGS is_grad_high floor
    split_power: float = 0.5         # 0.5 = sqrt (paper)
    # Per-axis cap on n_k. SADGS uses 8 (max_clones_per_axis); 2 trains 17% faster for 0.04 dB.
    max_split_factor: int = 2
    # Child scale sigma_k / n_k**power: 1.0 for Mip-NeRF 360, 1.2 for T&T / Deep Blending (SADGS).
    ks_scale_power: float = 1.0
    t_opacity: float = 0.005
    opacity_cap: float = 0.8         # post-densify cap on every survivor (SADGS)
    # Clone (max scale <= this) vs anisotropic split, in world units (SADGS dense * extent).
    dense_scale: float = 0.0
    detailed_diagnostics: bool = False  # full eta readback only when requested
    rank_split_families: bool = False  # allocate scarce slots by screen gradient per child
