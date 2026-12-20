// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Adam optimizer step
#include "../common/types.slang"
#include "../common/math.slang"   // SH_C0, shDC
#include "../common/view_size.slang"
#include "mean_noise.slang"

#include "common/execution.slang"

static const float ADAM_BETA1 = 0.9;
static const float ADAM_BETA2 = 0.999;
// The host defines ADAM_EPS for --adam-eps; it reaches every splat Adam step, split, fused and SH rest.
#ifndef ADAM_EPS
#define ADAM_EPS 1e-8
#endif
static const float ADAM_EPSILON = ADAM_EPS;

struct AdamConfig
{
    float lr_mean;
    float lr_scale;
    float lr_rot;
    float lr_opacity;
    float lr_color;
    float bias_correction1;
    float bias_correction2;
    uint step;  // seeds bf16 stochastic rounding
    // Squared-hinge range of the base colour 0.5 + SH_C0 * sh0, per channel: weight above 1 and below 0.
    // Both 0 turns it off. Mirrored by engine.backend.optimize.adam.
    float colour_range_hi;
    float colour_range_lo;
    // lambda(t) of the opacity regularizer on the splats rendered at `step` (#70); 0 turns it off.
    float opacity_reg;
    // Exploration noise on the means of faint rendered splats (#72), see mean_noise.slang. mean_noise is this
    // step's dimensionless scale, lambda_n * lr_mean(t) / lr_mean(0); 0 turns it off. mean_noise_opacity: the
    // opacity at which the gate is half open. mean_noise_peak_scale > 0: the gate sees min(opacity, peak
    // alpha * T), the stored peak times this factor (#68); 0 = opacity alone. mean_noise_seed: the run's seed.
    float mean_noise;
    float mean_noise_opacity;
    float mean_noise_peak_scale;
    uint mean_noise_seed;
    // View-relative size limit (#71). view_size_track != 0: fold this step's nearest camera distance into the
    // densify window and reset it. view_size_limit > 0: the hinge on the log-scales of splats over the limit,
    // view_size_penalty learning-rate steps per octave over it; decoupled (on the parameter, after the Adam
    // update) unless view_size_coupled != 0 (added to the gradient, scaled by Adam's denominator). All 0 = off.
    uint view_size_track;
    float view_size_limit;
    float view_size_penalty;
    uint view_size_coupled;
};

float adam_scalar(
    float param, float grad,
    inout float m, inout float v,
    float lr, float bc1, float bc2)
{
    m = ADAM_BETA1 * m + (1.0 - ADAM_BETA1) * grad;
    v = ADAM_BETA2 * v + (1.0 - ADAM_BETA2) * grad * grad;
    float m_hat = m / bc1;
    float v_hat = v / bc2;
    return param - lr * m_hat / (sqrt(v_hat) + ADAM_EPSILON);
}


float3 adam_vec3(float3 p, float3 g, inout float3 m, inout float3 v,
                 float lr, float bc1, float bc2)
{
    return float3(
        adam_scalar(p.x, g.x, m.x, v.x, lr, bc1, bc2),
        adam_scalar(p.y, g.y, m.y, v.y, lr, bc1, bc2),
        adam_scalar(p.z, g.z, m.z, v.z, lr, bc1, bc2)
    );
}

float4 adam_vec4(float4 p, float4 g, inout float4 m, inout float4 v,
                 float lr, float bc1, float bc2)
{
    return float4(
        adam_scalar(p.x, g.x, m.x, v.x, lr, bc1, bc2),
        adam_scalar(p.y, g.y, m.y, v.y, lr, bc1, bc2),
        adam_scalar(p.z, g.z, m.z, v.z, lr, bc1, bc2),
        adam_scalar(p.w, g.w, m.w, v.w, lr, bc1, bc2)
    );
}

// d/dsh0 of w_hi * max(c - 1, 0)^2 + w_lo * min(c, 0)^2 with c = 0.5 + SH_C0 * sh0, per channel:
// 2 * SH_C0 * (w_hi * max(c - 1, 0) + w_lo * min(c, 0)). Zero for a colour inside [0, 1].
float3 colourRangeGradient(float3 sh0, float w_hi, float w_lo)
{
    float3 c = shDC(sh0);
    return (2.0 * SH_C0) * (w_hi * max(c - 1.0, 0.0) + w_lo * min(c, 0.0));
}

// d/dx of the L1 opacity pull lambda * sigmoid(x), with the tangent at 0 for x >= 0: an opaque splat keeps a
// steady pull of 0.25 lambda instead of one that vanishes as sigmoid -> 1; a faint one is left to the dead test.
float opacityRegGradient(float x, float weight)
{
    float s = sigmoid(x);
    return weight * (x >= 0.0 ? 0.25 : s * (1.0 - s));
}

// Adam visits every splat the step rendered, so it also resets the step's distance: no clear pass. The
// nearest camera distance of this step, folded into the window, or < 0 when not rendered. this_view: the
// distance the fused step found itself (#94), VIEW_DISTANCE_UNSEEN when projectionBackward stored it.
float takeViewDistance(uint idx, RWStructuredBuffer<uint> view_distance, RWStructuredBuffer<uint> view_distance_window,
                       uint this_view, AdamConfig cfg)
{
    if (cfg.view_size_track == 0u)
        return -1.0;
    uint bits = min(view_distance[idx], this_view);
    if (bits == VIEW_DISTANCE_UNSEEN)
        return -1.0;
    view_distance[idx] = VIEW_DISTANCE_UNSEEN;
    view_distance_window[idx] = min(view_distance_window[idx], bits);
    return asfloat(bits);
}

// One splat's Adam update from its float gradients (per pixel, finite), with the colour range, opacity
// regularizer, exploration noise and view-size terms: adamStep's and the fused step's (#94). n: live splats.
void adamApply(uint idx, RWStructuredBuffer<Gaussian3D> gaussians, RWStructuredBuffer<AdamState> adam_state,
               StructuredBuffer<uint> last_rendered, StructuredBuffer<uint> peak_weight, uint n,
               float3 g_mean, float3 g_log_scale, float4 g_rot, float g_op, float3 g_color, float nearest,
               AdamConfig cfg)
{
    Gaussian3D g = gaussians[idx];
    AdamMoments s = loadAdamMoments(adam_state[idx]);

    // The range term is added after the per-pixel scaling, so its weight does not depend on the frame size.
    if (cfg.colour_range_hi > 0.0 || cfg.colour_range_lo > 0.0)
        g_color += colourRangeGradient(g.sh0, cfg.colour_range_hi, cfg.colour_range_lo);
    // The opacity regularizer, in float after the per-pixel scaling: never quantized by the fixed point.
    // lambda * mean over the splats of the pull, as 3DGS-MCMC's lambda * mean(opacity): the photo loss's own
    // gradient on one splat is a per-pixel mean too, so it shrinks as the count grows. A per-splat weight
    // without the 1/N outweighed it by about N and faded every splat within a few hundred steps.
    if (cfg.opacity_reg > 0.0 && last_rendered[idx] == cfg.step)
        g_op += opacityRegGradient(g.opacity, cfg.opacity_reg) / float(n);

    g.mean = adam_vec3(g.mean, g_mean, s.mean_m, s.mean_v,
                       cfg.lr_mean, cfg.bias_correction1, cfg.bias_correction2);

    // Exploration noise (#72), from the shape and opacity the step rendered, on the parameter only: the moments
    // keep describing the photo loss. A splat whose gate is shut is left bit for bit as Adam left it.
    if (cfg.mean_noise > 0.0 && last_rendered[idx] == cfg.step)
    {
        float seen = sigmoid(g.opacity);
        if (cfg.mean_noise_peak_scale > 0.0)
            seen = min(seen, asfloat(peak_weight[idx]) * cfg.mean_noise_peak_scale);
        float gate = meanNoiseGate(seen, cfg.mean_noise_opacity);
        if (gate > MEAN_NOISE_MIN_GATE)
            g.mean += meanNoiseStep(cfg.mean_noise, gate, g.log_scale, g.rot_quat,
                                    meanNoiseNormal(meanNoiseKey(cfg.mean_noise_seed, cfg.step, idx)));
    }

    // The view-size hinge, from the parameters the step rendered (before this update).
    float3 size_push = float3(0.0);
    bool oversize = false;
    if (cfg.view_size_limit > 0.0 && nearest >= 0.0)
    {
        size_push = viewSizeHinge(g.log_scale, g.opacity, nearest, cfg.view_size_limit, cfg.view_size_penalty);
        oversize = any(size_push != 0.0);
    }
    // Coupled: through the gradient, so that after Adam's normalisation it is about the same push.
    if (oversize && cfg.view_size_coupled != 0u)
        g_log_scale += size_push * (sqrt(s.log_scale_v / cfg.bias_correction2) + ADAM_EPSILON);

    g.log_scale = adam_vec3(g.log_scale, g_log_scale, s.log_scale_m, s.log_scale_v,
                            cfg.lr_scale, cfg.bias_correction1, cfg.bias_correction2);

    // Decoupled: on the parameter, so the moments keep describing the photo loss alone.
    if (oversize && cfg.view_size_coupled == 0u)
        g.log_scale -= cfg.lr_scale * size_push;

    g.rot_quat = adam_vec4(g.rot_quat, g_rot, s.rot_m, s.rot_v,
                           cfg.lr_rot, cfg.bias_correction1, cfg.bias_correction2);

    normalizeGaussian3D(g);

    g.opacity = adam_scalar(g.opacity, g_op, s.opacity_m, s.opacity_v,
                            cfg.lr_opacity, cfg.bias_correction1, cfg.bias_correction2);

    g.sh0 = adam_vec3(g.sh0, g_color, s.color_m, s.color_v,
                              cfg.lr_color, cfg.bias_correction1, cfg.bias_correction2);

    gaussians[idx] = g;
    adam_state[idx] = storeAdamMoments(s, adamRoundingSeed(idx, cfg.step));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void adamStep(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    StructuredBuffer<uint> num_gaussians_counter,
    RWStructuredBuffer<fixed_t> grad_mean_x,
    RWStructuredBuffer<fixed_t> grad_mean_y,
    RWStructuredBuffer<fixed_t> grad_mean_z,
    RWStructuredBuffer<fixed_t> grad_log_scale_x,
    RWStructuredBuffer<fixed_t> grad_log_scale_y,
    RWStructuredBuffer<fixed_t> grad_log_scale_z,
    RWStructuredBuffer<fixed_t> grad_rot_w,
    RWStructuredBuffer<fixed_t> grad_rot_x,
    RWStructuredBuffer<fixed_t> grad_rot_y,
    RWStructuredBuffer<fixed_t> grad_rot_z,
    RWStructuredBuffer<fixed_t> grad_opacity,
    RWStructuredBuffer<fixed_t> grad_color_r,
    RWStructuredBuffer<fixed_t> grad_color_g,
    RWStructuredBuffer<fixed_t> grad_color_b,
    // Cluster-cull mask; all ones when culling is disabled.
    StructuredBuffer<uint> cluster_visible,
    // Nearest camera distance of this step (float bits, VIEW_DISTANCE_UNSEEN = not rendered), written by
    // projection_backward, and its minimum over the densify window. Read only with cfg.view_size_track.
    RWStructuredBuffer<uint> view_distance,
    RWStructuredBuffer<uint> view_distance_window,
    // The step the backward last rendered each splat (#68); read only when cfg.opacity_reg > 0 or
    // cfg.mean_noise > 0.
    StructuredBuffer<uint> last_rendered,
    // Float bits of each splat's stored peak alpha * T (#68); read only when cfg.mean_noise_peak_scale > 0.
    StructuredBuffer<uint> peak_weight,
    uniform AdamConfig cfg,
    uniform float pixels_per_step)
{
    uint idx = dtid.x;
    if (idx >= num_gaussians_counter[0]) return;
    if (cluster_visible[idx / CLUSTER_SIZE] == 0u) return;

    float nearest = takeViewDistance(idx, view_distance, view_distance_window, VIEW_DISTANCE_UNSEEN, cfg);

    float inv_pixels = 1.0 / max(pixels_per_step, 1.0);

    float3 g_mean = float3(
        fromFixed(grad_mean_x[idx]), fromFixed(grad_mean_y[idx]), fromFixed(grad_mean_z[idx])
    ) * inv_pixels;

    float3 g_log_scale = float3(
        fromFixed(grad_log_scale_x[idx]), fromFixed(grad_log_scale_y[idx]), fromFixed(grad_log_scale_z[idx])
    ) * inv_pixels;

    float4 g_rot = float4(
        fromFixed(grad_rot_w[idx]), fromFixed(grad_rot_x[idx]),
        fromFixed(grad_rot_y[idx]), fromFixed(grad_rot_z[idx])
    ) * inv_pixels;

    float g_op = fromFixed(grad_opacity[idx]) * inv_pixels;

    float3 g_color = float3(
        fromFixed(grad_color_r[idx]), fromFixed(grad_color_g[idx]), fromFixed(grad_color_b[idx])
    ) * inv_pixels;

    bool any_bad = any(isnan(g_mean)) || any(isinf(g_mean))
                || any(isnan(g_log_scale)) || any(isinf(g_log_scale))
                || any(isnan(g_rot)) || any(isinf(g_rot))
                || isnan(g_op) || isinf(g_op)
                || any(isnan(g_color)) || any(isinf(g_color));
    if (any_bad)
    {
        // The update is skipped, but the bad gradients must not survive: they are
        // atomically accumulated floats now, so a NaN left behind would poison this
        // splat forever (with integer fixed-point a NaN could not exist at all).
        grad_mean_x[idx] = fixed_t(0); grad_mean_y[idx] = fixed_t(0); grad_mean_z[idx] = fixed_t(0);
        grad_log_scale_x[idx] = fixed_t(0); grad_log_scale_y[idx] = fixed_t(0); grad_log_scale_z[idx] = fixed_t(0);
        grad_rot_w[idx] = fixed_t(0); grad_rot_x[idx] = fixed_t(0); grad_rot_y[idx] = fixed_t(0); grad_rot_z[idx] = fixed_t(0);
        grad_opacity[idx] = fixed_t(0);
        grad_color_r[idx] = fixed_t(0); grad_color_g[idx] = fixed_t(0); grad_color_b[idx] = fixed_t(0);
        return;
    }

    adamApply(idx, gaussians, adam_state, last_rendered, peak_weight, num_gaussians_counter[0],
              g_mean, g_log_scale, g_rot, g_op, g_color, nearest, cfg);

    grad_mean_x[idx] = fixed_t(0); grad_mean_y[idx] = fixed_t(0); grad_mean_z[idx] = fixed_t(0);
    grad_log_scale_x[idx] = fixed_t(0); grad_log_scale_y[idx] = fixed_t(0); grad_log_scale_z[idx] = fixed_t(0);
    grad_rot_w[idx] = fixed_t(0); grad_rot_x[idx] = fixed_t(0); grad_rot_y[idx] = fixed_t(0); grad_rot_z[idx] = fixed_t(0);
    grad_opacity[idx] = fixed_t(0);
    grad_color_r[idx] = fixed_t(0); grad_color_g[idx] = fixed_t(0); grad_color_b[idx] = fixed_t(0);
}

#include "primitives/gaussian/sh_layout.slang"
#include "../common/half_pack.slang"
#include "../primitives/gaussian/sh.slang"  // shRestBasis, cameraCenterWorld

// Guards only a literal zero: SH-rest v is ~1e-12 (g ~ 1e-6), so a larger floor would crush the step.
static const float SH_V_FLOOR = 1e-15;

// One splat's SH rest step (#88): the gradient of coefficient k, channel ch is basis(dir)[k] * dc[ch], with
// dc the masked colour gradient / SH_C0 per pixel and dir from the pre-update mean. adamStepRest's and the
// fused step's (#94).
void adamRestSplat(uint idx, RWStructuredBuffer<uint> features_rest, RWStructuredBuffer<uint> adam_rest,
                   float3 mean, float3 cam, float3 dc, uint active_sh_degree, float lr_rest,
                   float bias_correction1, float bias_correction2, uint rest_floats, uint active_rest_floats,
                   uint max_splats, uint step, float sh_decay)
{
    uint rng = adamRoundingSeed(idx, step);
    uint active = min(active_rest_floats, rest_floats);
    uint fu = halfFeatUints(active);     // only the active coeff uints
    uint pbase = idx * halfFeatUints(rest_floats);  // packed features stride

    float basis[SH_REST_COEFFS];
    shRestBasis(normalize(mean - cam), int(active_sh_degree), basis);
    for (uint u = 0u; u < fu; ++u)
    {
        float2 p_pair = unpackHalf2x(features_rest[pbase + u]);
        float p_out[2] = { p_pair.x, p_pair.y };
#if defined(ADAM_MOMENTS_SH8)
        // Coefficients 2u and 2u + 1 share moment word u (#98).
        uint word = adam_rest[u * max_splats + idx];
#endif
        [unroll]
        for (uint lane = 0u; lane < 2u; ++lane)
        {
            uint s = u * 2u + lane;
            if (s >= active) break;
            uint ch = s % 3u;
            float g = basis[s / 3u] * (ch == 0u ? dc.x : (ch == 1u ? dc.y : dc.z));
            if (isnan(g) || isinf(g)) continue;
#if defined(ADAM_MOMENTS_SH8)
            float2 mv = sh8Decode(word >> (16u * lane));
#else
            float2 mv = loadRestMoments(adam_rest, s, idx, max_splats);
#endif
            float m = mv.x;
            float v = mv.y;
            float p = (lane == 0u) ? p_pair.x : p_pair.y;
            p_out[lane] = adam_scalar(p, g, m, v, lr_rest, bias_correction1, bias_correction2);
            if (sh_decay > 0.0)
                p_out[lane] -= lr_rest * sh_decay * shBandRoughness(s) * p;
#if defined(ADAM_MOMENTS_SH8)
            uint shift = 16u * lane;
            word = (word & ~(0xFFFFu << shift)) | (sh8Encode(float2(m, max(v, SH_V_FLOOR)), rng) << shift);
#else
            storeRestMoments(adam_rest, s, idx, max_splats, float2(m, max(v, SH_V_FLOOR)), rng);
#endif
        }
#if defined(ADAM_MOMENTS_SH8)
        adam_rest[u * max_splats + idx] = word;
#endif
        features_rest[pbase + u] = packHalf2x(p_out[0], p_out[1]);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void adamStepRest(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<uint> features_rest,
    RWStructuredBuffer<uint> adam_rest,
    // The rest gradient is basis(dir) * dL/dc (#88): the pre-update mean, this step's camera and the colour
    // gradient shBackward masked. Runs before adamStep, which moves the mean and resets grad_color.
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<CameraData> camera,
    StructuredBuffer<fixed_t> grad_color_r,
    StructuredBuffer<fixed_t> grad_color_g,
    StructuredBuffer<fixed_t> grad_color_b,
    uniform uint active_sh_degree,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<uint> cluster_visible,
    uniform float lr_rest,
    uniform float bias_correction1,
    uniform float bias_correction2,
    uniform float pixels_per_step,
    uniform uint rest_floats,
    uniform uint active_rest_floats,
    uniform uint max_splats,
    uniform uint step,
    // Decoupled decay per step of band 1, times shBandRoughness for the higher bands; 0 turns it off.
    uniform float sh_decay)
{
    uint idx = dtid.x;
    if (idx >= num_gaussians_counter[0]) return;
    if (cluster_visible[idx / CLUSTER_SIZE] == 0u) return;

    float inv_pixels = 1.0 / max(pixels_per_step, 1.0);
    float3 cam = cameraCenterWorld(camera[0].view_matrix);
    float3 dc = float3(fromFixed(grad_color_r[idx]), fromFixed(grad_color_g[idx]),
                       fromFixed(grad_color_b[idx])) * (inv_pixels / SH_C0);
    adamRestSplat(idx, features_rest, adam_rest, gaussians[idx].mean, cam, dc, active_sh_degree, lr_rest,
                  bias_correction1, bias_correction2, rest_floats, active_rest_floats, max_splats, step, sh_decay);
}


