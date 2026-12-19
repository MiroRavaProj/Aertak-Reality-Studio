// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Per-splat peak contribution with a half-life (#68). peak_weight holds the float bits of
// W = w * 2^((t - b) / h): the backward adds a contribution alpha * T at step t as alpha * T * 2^((t - b) / h)
// with a 32-bit atomic max (W >= 0, so uint order is float order), and the true value is W * 2^(-(t - b) / h).
// rescalePeak brings W back to true values and moves the base b to t. last_rendered is the last step the
// backward rendered the splat. Both are carried through splits, compaction and the Morton re-sort.

#include "../common/types.slang"
#include "../common/math.slang"

// The seed value: a splat starts as if it had been dominant at its own opacity, so it must lose that
// before the test removes it. last_rendered starts at the step before, so nothing counts as rendered yet.
[shader("compute")]
[numthreads(256, 1, 1)]
void initPeak(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    RWStructuredBuffer<uint> peak_weight,
    RWStructuredBuffer<uint> last_rendered,
    uniform uint init_peak,
    uniform uint init_rendered,
    uniform uint rendered_step)
{
    uint i = dtid.x;
    if (i >= num_gaussians_counter[0]) return;
    if (init_peak != 0u)
        peak_weight[i] = asuint(sigmoid(gaussians[i].opacity));
    if (init_rendered != 0u)
        last_rendered[i] = rendered_step;
}

// W *= factor: the rebase (factor = 2^(-(t - b) / h)), or an opacity change of the whole model.
[shader("compute")]
[numthreads(256, 1, 1)]
void rescalePeak(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> num_gaussians_counter,
    RWStructuredBuffer<uint> peak_weight,
    uniform float factor)
{
    uint i = dtid.x;
    if (i >= num_gaussians_counter[0]) return;
    peak_weight[i] = asuint(asfloat(peak_weight[i]) * factor);
}

// Before an opacity reset or cap: W follows the opacity it was earned with, p_new / p_old, by the same
// formulas as resetOpacity (mode 1 relative decay, else a downward clamp). Run before the reset itself.
[shader("compute")]
[numthreads(256, 1, 1)]
void scalePeakForOpacity(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    RWStructuredBuffer<uint> peak_weight,
    uniform float reset_value,
    uniform uint mode)
{
    uint i = dtid.x;
    if (i >= num_gaussians_counter[0]) return;
    float p_old = sigmoid(gaussians[i].opacity);
    float p_new;
    if (mode == 1u)
        p_new = clamp(p_old * reset_value, 1e-5, 1.0 - 1e-5);
    else
        p_new = min(p_old, clamp(reset_value, 1e-5, 1.0 - 1e-5));
    float ratio = p_old > 0.0 ? min(p_new / p_old, 1.0) : 1.0;
    peak_weight[i] = asuint(asfloat(peak_weight[i]) * ratio);
}

// Children take their parent's peak and last rendered step: a newborn splat is not judged on a peak it never
// had the chance to earn. Splits and clones keep the parent's opacity, so the peak carries over unscaled.
// The children of parent i are the tail slots pre_count + tail_offsets[i] onwards (_reserve_tail_slots); the
// parent's own slot keeps its values. Runs right after the split, while tail_offsets still holds the scan.
[shader("compute")]
[numthreads(256, 1, 1)]
void inheritPeak(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> tail_offsets,
    StructuredBuffer<uint> pre_count_buf,
    StructuredBuffer<uint> post_count_buf,   // pre_count + all growth, after commitGrowth
    RWStructuredBuffer<uint> peak_weight,
    RWStructuredBuffer<uint> last_rendered,
    uniform uint carry_peak,
    uniform uint carry_rendered,
    uniform uint max_splats)
{
    uint i = dtid.x;
    uint pre_count = min(pre_count_buf[0], max_splats);
    if (i >= pre_count) return;
    uint first = tail_offsets[i];
    uint next = i + 1u < max_splats ? tail_offsets[i + 1u] : post_count_buf[0] - pre_count_buf[0];
    if (next <= first) return;
    uint peak = carry_peak != 0u ? peak_weight[i] : 0u;
    uint last = carry_rendered != 0u ? last_rendered[i] : 0u;
    for (uint slot = pre_count_buf[0] + first; slot < pre_count_buf[0] + next && slot < max_splats; ++slot)
    {
        if (carry_peak != 0u) peak_weight[slot] = peak;
        if (carry_rendered != 0u) last_rendered[slot] = last;
    }
}
