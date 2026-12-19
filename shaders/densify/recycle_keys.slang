// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Dead-splat recycling (#69), the draw's keys; the order of the passes is in recycle_common.slang. The only
// kernel with atomics, kept apart so the others also build for the CPU target the tests use.

#include "../common/types.slang"
#include "../common/math.slang"
#include "focus.slang"
#include "recycle_common.slang"

[shader("compute")]
[numthreads(32, 1, 1)]
void recycleClear(uint3 dtid: SV_DispatchThreadID, RWStructuredBuffer<uint> plan)
{
    if (dtid.x < PLAN_WORDS)
        plan[dtid.x] = 0u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void recycleKeys(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> pre_count_buf,
    StructuredBuffer<uint> action,
    StructuredBuffer<fixed_t> grad_mean_2d_mag_accum,
    StructuredBuffer<uint> visibility_count_accum,
    RWStructuredBuffer<uint> keys,          // the sort's keys_lo
    RWStructuredBuffer<uint> values,        // the sort's values: the splat index
    RWStructuredBuffer<uint> dead_flags,    // the scan's input: 1 for a dead slot
    RWStructuredBuffer<uint> plan,
    uniform float min_opacity,
    uniform uint seed,
    uniform uint step,
    uniform float3 focus_center, uniform float3 focus_half, uniform float2 focus_turn,
    uniform uint max_splats)
{
    uint i = dtid.x;
    if (i >= max_splats) return;
    uint n = pre_count_buf[0];
    if (i >= n)
    {
        dead_flags[i] = 0u;   // the scan runs over max_splats
        return;
    }
    uint a = action[i];
    bool dead = a == ACTION_PRUNE;
    dead_flags[i] = dead ? 1u : 0u;
    uint key = NOT_DRAWN;
    if (!dead)
    {
        uint vis = visibility_count_accum[i];
        Gaussian3D g = gaussians[i];
        if (vis > 0u && sigmoid(g.opacity) >= min_opacity && inFocus(g.mean, focus_center, focus_half, focus_turn))
        {
            float s = fromFixed(grad_mean_2d_mag_accum[i]) / float(vis);
            if (s > 0.0 && !isinf(s) && !isnan(s))
            {
                // A positive float's bits sort as the float does; +inf (a tiny weight) still sorts below NOT_DRAWN.
                key = asuint(-log(recycleUniform(seed, step, i)) / s);
                InterlockedAdd(plan[PLAN_ELIGIBLE], 1u);
                if (a == ACTION_SPLIT || a == ACTION_CLONE)
                    InterlockedAdd(plan[PLAN_OVER], 1u);
            }
        }
    }
    keys[i] = key;
    values[i] = i;
}
