// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Dead-splat recycling (#69): the dead list, the plan and the split. The order of the passes is in
// recycle_common.slang; the keys are in recycle_keys.slang. No atomics here.

#include "../common/types.slang"
#include "../common/math.slang"
#include "sh_carry.slang"
#include "recycle_common.slang"

// After the exclusive scan of the dead flags: dead_list[r] is the r-th dead slot, in index order.
[shader("compute")]
[numthreads(256, 1, 1)]
void recycleDeadList(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> pre_count_buf,
    StructuredBuffer<uint> action,
    StructuredBuffer<uint> dead_offsets,
    RWStructuredBuffer<uint> dead_list,
    uniform uint max_splats)
{
    uint i = dtid.x;
    if (i >= max_splats || i >= pre_count_buf[0]) return;
    if (action[i] == ACTION_PRUNE)
        dead_list[dead_offsets[i]] = i;
}

// ceil(n * factor / 4096) in 32-bit integers.
uint scaledCeil(uint n, uint factor)
{
    uint one = 1u << FACTOR_BITS;
    return (n >> FACTOR_BITS) * factor + (((n & (one - 1u)) * factor + one - 1u) >> FACTOR_BITS);
}

// Relocations first, then growth, within the churn limit E = ceil(c N) and the capacity. budget 0 splits as
// many splats as are over the gradient threshold, no more: the relocations count first, so the count follows
// the threshold's and the dead pay for the growth; else towards min(capacity, ceil(g N)), within E.
[shader("compute")]
[numthreads(1, 1, 1)]
void recyclePlan(
    StructuredBuffer<uint> pre_count_buf,
    StructuredBuffer<uint> dead_total,
    RWStructuredBuffer<uint> plan,
    RWStructuredBuffer<uint> post_count_buf,
    RWStructuredBuffer<uint> num_gaussians_counter,
    uniform uint churn,
    uniform uint budget,
    uniform uint max_splats)
{
    uint live = pre_count_buf[0];
    uint dead = dead_total[0];
    uint eligible = plan[PLAN_ELIGIBLE];
    uint events = scaledCeil(live, churn);
    uint relocated = min(dead, min(events, eligible));
    if (budget == 0u)
        relocated = min(relocated, plan[PLAN_OVER]);
    uint want;
    if (budget > 0u)
    {
        uint target = min(max_splats, scaledCeil(live, budget));
        want = min(target > live ? target - live : 0u, events - relocated);
    }
    else
        want = plan[PLAN_OVER] - relocated;
    uint room = max_splats > live ? max_splats - live : 0u;
    uint added = min(want, min(room, eligible - relocated));
    plan[PLAN_SOURCES] = relocated + added;
    plan[PLAN_RELOCATED] = relocated;
    plan[PLAN_ADDED] = added;
    plan[PLAN_DEAD] = dead;
    plan[PLAN_EVENTS] = events;
    post_count_buf[0] = live + added;
    num_gaussians_counter[0] = live + added;
}

static const uint MOVE_NONE = 0u;
static const uint MOVE_SPLIT_KEEP = 1u;   // long axis: the source keeps its moments
static const uint MOVE_SPLIT_FRESH = 2u;  // 3DGS: both halves start from zero moments
static const uint MOVE_CLONE = 3u;        // 3DGS, small source: the copy alone is new

// What source `parent` does: the long axis always splits; 3DGS splits a large source and clones a small one.
uint recycleKind(Gaussian3D parent, uint split_rule, float scale_thresh)
{
    if (split_rule == SPLIT_RULE_LONG_AXIS)
        return MOVE_SPLIT_KEEP;
    float3 scale = exp(parent.log_scale);
    return max(scale.x, max(scale.y, scale.z)) > scale_thresh ? MOVE_SPLIT_FRESH : MOVE_CLONE;
}

struct RecycleMove
{
    uint kind;
    uint src;
    uint dest;
    float peak_ratio;   // the halves' opacity over the source's
};

// Source r writes its halves; returns what the SH and tracking carries must do.
RecycleMove recycleMove(uint r, RWStructuredBuffer<Gaussian3D> gaussians, RWStructuredBuffer<AdamState> adam_state,
                        StructuredBuffer<uint> sorted_values, StructuredBuffer<uint> dead_list,
                        RWStructuredBuffer<uint> action, StructuredBuffer<uint> plan,
                        StructuredBuffer<uint> pre_count_buf, uint split_rule, float split_opacity,
                        float scale_thresh, uint max_splats)
{
    RecycleMove move;
    move.kind = MOVE_NONE;
    move.src = 0u;
    move.dest = 0u;
    move.peak_ratio = 1.0;
    if (r >= plan[PLAN_SOURCES]) return move;
    uint relocated = plan[PLAN_RELOCATED];
    move.src = sorted_values[r];
    move.dest = r < relocated ? dead_list[r] : pre_count_buf[0] + (r - relocated);
    if (move.dest >= max_splats || move.src >= max_splats) return move;

    Gaussian3D parent = gaussians[move.src];
    move.kind = recycleKind(parent, split_rule, scale_thresh);
    if (move.kind == MOVE_SPLIT_KEEP)
    {
        move.peak_ratio = split_opacity;
        gaussians[move.src] = _child_for_split_long_axis(parent, split_opacity, 1.0);
        gaussians[move.dest] = _child_for_split_long_axis(parent, split_opacity, -1.0);
    }
    else if (move.kind == MOVE_SPLIT_FRESH)
    {
        gaussians[move.src] = _child_for_split(parent, move.src * 2u);
        gaussians[move.dest] = _child_for_split(parent, move.src * 2u + 1u);
        adam_state[move.src] = _zero_adam();
    }
    else
        gaussians[move.dest] = parent;
    adam_state[move.dest] = _zero_adam();
    // A filled dead slot is live again: the last tick's compaction keeps it.
    if (move.dest < pre_count_buf[0])
        action[move.dest] = ACTION_KEEP;
    return move;
}

// The halves take the source's peak scaled by their opacity ratio, and its last rendered step (#68).
void recycleTracking(RecycleMove move, RWStructuredBuffer<uint> peak_weight, RWStructuredBuffer<uint> last_rendered,
                     uint carry_peak, uint carry_rendered)
{
    if (carry_peak != 0u)
    {
        float peak = asfloat(peak_weight[move.src]) * move.peak_ratio;
        peak_weight[move.src] = asuint(peak);
        peak_weight[move.dest] = asuint(peak);
    }
    if (carry_rendered != 0u)
        last_rendered[move.dest] = last_rendered[move.src];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void recycleSplit(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    StructuredBuffer<uint> sorted_values,
    StructuredBuffer<uint> dead_list,
    RWStructuredBuffer<uint> action,
    StructuredBuffer<uint> plan,
    StructuredBuffer<uint> pre_count_buf,
    RWStructuredBuffer<uint> peak_weight,
    RWStructuredBuffer<uint> last_rendered,
    uniform uint carry_peak,
    uniform uint carry_rendered,
    uniform uint split_rule,
    uniform float split_opacity,
    uniform float scale_thresh,
    uniform uint max_splats)
{
    RecycleMove move = recycleMove(dtid.x, gaussians, adam_state, sorted_values, dead_list, action, plan,
                                   pre_count_buf, split_rule, split_opacity, scale_thresh, max_splats);
    if (move.kind != MOVE_NONE)
        recycleTracking(move, peak_weight, last_rendered, carry_peak, carry_rendered);
}

// recycleSplit plus the SH rest carry; must replace it, not run alongside.
[shader("compute")]
[numthreads(256, 1, 1)]
void recycleSplitSH(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    StructuredBuffer<uint> sorted_values,
    StructuredBuffer<uint> dead_list,
    RWStructuredBuffer<uint> action,
    StructuredBuffer<uint> plan,
    StructuredBuffer<uint> pre_count_buf,
    RWStructuredBuffer<uint> peak_weight,
    RWStructuredBuffer<uint> last_rendered,
    RWStructuredBuffer<uint> features_rest,
    RWStructuredBuffer<uint> adam_rest,
    uniform uint rest_floats,
    uniform uint carry_peak,
    uniform uint carry_rendered,
    uniform uint split_rule,
    uniform float split_opacity,
    uniform float scale_thresh,
    uniform uint max_splats)
{
    RecycleMove move = recycleMove(dtid.x, gaussians, adam_state, sorted_values, dead_list, action, plan,
                                   pre_count_buf, split_rule, split_opacity, scale_thresh, max_splats);
    if (move.kind == MOVE_NONE)
        return;
    shInheritRest(move.dest, move.src, rest_floats, max_splats, features_rest, adam_rest);
    if (move.kind == MOVE_SPLIT_FRESH)
        shZeroRestAdam(move.src, rest_floats, max_splats, adam_rest);
    recycleTracking(move, peak_weight, last_rendered, carry_peak, carry_rendered);
}

// Structure-aware densification (#69): the eta scores stay in their slots on a recycling tick, so a new half
// starts from none, as the compaction of a threshold tick would give it. Runs before recycleSplit, one thread per
// source, while gaussians[src] is still the parent.
[shader("compute")]
[numthreads(256, 1, 1)]
void recycleClearEta(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> sorted_values,
    StructuredBuffer<uint> dead_list,
    StructuredBuffer<uint> plan,
    StructuredBuffer<uint> pre_count_buf,
    RWStructuredBuffer<uint> eta_n_total,
    RWStructuredBuffer<uint> eta_n_high,
    RWStructuredBuffer<uint> eta_n_low,
    RWStructuredBuffer<uint> eta_max_x,
    RWStructuredBuffer<uint> eta_max_y,
    RWStructuredBuffer<uint> eta_max_z,
    uniform uint split_rule,
    uniform float scale_thresh,
    uniform uint max_splats)
{
    uint r = dtid.x;
    if (r >= plan[PLAN_SOURCES]) return;
    uint relocated = plan[PLAN_RELOCATED];
    uint src = sorted_values[r];
    uint dest = r < relocated ? dead_list[r] : pre_count_buf[0] + (r - relocated);
    if (dest >= max_splats || src >= max_splats) return;
    // A split replaces the source too; a clone's source is the same splat and keeps its scores.
    bool both = recycleKind(gaussians[src], split_rule, scale_thresh) != MOVE_CLONE;
    for (uint side = 0u; side < (both ? 2u : 1u); side++)
    {
        uint i = side == 0u ? dest : src;
        eta_n_total[i] = 0u; eta_n_high[i] = 0u; eta_n_low[i] = 0u;
        eta_max_x[i] = 0u; eta_max_y[i] = 0u; eta_max_z[i] = 0u;
    }
}
