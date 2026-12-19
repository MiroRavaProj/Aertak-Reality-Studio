// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// The dead-splat test of a densify tick (#68). A splat is dead when its peak contribution w (the largest
// alpha * T it reached on any pixel, decayed with a half-life of one epoch) is under min_weight; when no
// view rendered it for stale_steps steps; or when its mean, scale or rotation is not finite.
// The host rebases the stored peaks to true values before the tick, so w is read as it is.

#ifndef DENSIFY_DEAD_SPLAT_SLANG
#define DENSIFY_DEAD_SPLAT_SLANG

#include "../common/types.slang"

// Mirrored by engine.backend.densify.peak.dead_test_off and PeakTracker.tick_test.
struct DeadSplatTest
{
    float min_weight;   // 0 = the peak rule is off
    uint stale_steps;   // 0 = the not-rendered rule is off
    uint step;          // the tick's step, in the unit last_rendered is written in
    uint enabled;       // 0 = no rule runs, nothing is read
};

static const uint DEAD_ALIVE = 0u;
static const uint DEAD_WEIGHT = 1u;
static const uint DEAD_STALE = 2u;
static const uint DEAD_NOT_FINITE = 3u;

bool finite3(float3 v) { return !any(isnan(v)) && !any(isinf(v)); }
bool finite4(float4 v) { return !any(isnan(v)) && !any(isinf(v)); }

// Which rule finds splat i dead, or DEAD_ALIVE. Today's opacity floor is the caller's and comes first.
uint deadSplatRule(Gaussian3D g, uint i, StructuredBuffer<uint> peak_weight,
                   StructuredBuffer<uint> last_rendered, DeadSplatTest test)
{
    if (test.enabled == 0u)
        return DEAD_ALIVE;
    if (!finite3(g.mean) || !finite3(g.log_scale) || !finite4(g.rot_quat))
        return DEAD_NOT_FINITE;
    if (test.min_weight > 0.0 && asfloat(peak_weight[i]) < test.min_weight)
        return DEAD_WEIGHT;
    if (test.stale_steps > 0u)
    {
        uint last = last_rendered[i];
        if (test.step >= last && test.step - last >= test.stale_steps)
            return DEAD_STALE;
    }
    return DEAD_ALIVE;
}

// dead_count holds one counter per rule, [weight, stale, not finite]; read back after the tick.
void countDeadSplat(RWStructuredBuffer<uint> dead_count, uint rule)
{
    if (rule != DEAD_ALIVE)
        InterlockedAdd(dead_count[rule - 1u], 1u);
}

#endif // DENSIFY_DEAD_SPLAT_SLANG
