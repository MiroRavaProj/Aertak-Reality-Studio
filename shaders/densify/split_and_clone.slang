// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Densify phase B: SPLIT replaces slot i with child-1 and appends child-2 (scale / 1.6, jittered; 3DGS §5.2);
// CLONE appends an exact copy. Children get zeroed Adam state so clone twins don't take identical steps.
// With split_rule 1 (--split-rule long-axis, #69) SPLIT makes the two long-axis halves of split_rule.slang:
// slot i keeps its Adam moments and only the appended half starts from zero.
// The appended slot of parent i is pre_count + the exclusive scan of countSimpleGrowth at i, so the same
// parents always land in the same slots: an atomic counter would hand them out in a different order each run.

#include "../common/types.slang"
#include "../common/math.slang"
#include "sh_carry.slang"
#include "split_rule.slang"

static const uint ACTION_KEEP  = 0;
static const uint ACTION_SPLIT = 1;
static const uint ACTION_CLONE = 2;
static const uint ACTION_PRUNE = 3;

// One appended slot per split or clone parent; the host scans these into tail offsets.
[shader("compute")]
[numthreads(256, 1, 1)]
void countSimpleGrowth(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> action,
    StructuredBuffer<uint> pre_count_buf,
    RWStructuredBuffer<uint> growth,
    uniform uint max_splats)
{
    uint i = dtid.x;
    if (i >= max_splats) return;
    uint a = i < pre_count_buf[0] ? action[i] : ACTION_KEEP;
    growth[i] = (a == ACTION_SPLIT || a == ACTION_CLONE) ? 1u : 0u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void splitAndClone(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    StructuredBuffer<uint> tail_offsets,
    RWStructuredBuffer<uint> action,
    // Pre-dispatch count snapshot (snapshotCount), so bumping the counter can't race the bounds check.
    StructuredBuffer<uint> pre_count_buf,
    uniform uint split_rule,       // SPLIT_RULE_3DGS or SPLIT_RULE_LONG_AXIS
    uniform float split_opacity,   // k of the long-axis halves; unused by the 3DGS rule
    uniform uint max_splats)
{
    uint i = dtid.x;
    uint pre_count = pre_count_buf[0];
    if (i >= pre_count) return;

    uint a = action[i];
    if (a == ACTION_KEEP || a == ACTION_PRUNE) return;

    Gaussian3D parent = gaussians[i];
    AdamState parent_adam = adam_state[i];

    if (a == ACTION_SPLIT && split_rule == SPLIT_RULE_LONG_AXIS)
    {
        uint tail = pre_count + tail_offsets[i];
        if (tail >= max_splats)
        {
            action[i] = ACTION_KEEP;
            return;
        }
        gaussians[tail] = _child_for_split_long_axis(parent, split_opacity, -1.0);
        adam_state[tail] = _zero_adam();
        gaussians[i] = _child_for_split_long_axis(parent, split_opacity, 1.0);
    }
    else if (a == ACTION_SPLIT)
    {
        Gaussian3D c1 = _child_for_split(parent, i * 2u);
        Gaussian3D c2 = _child_for_split(parent, i * 2u + 1u);

        uint tail = pre_count + tail_offsets[i];
        if (tail >= max_splats)
        {
            action[i] = ACTION_KEEP;
            return;
        }
        gaussians[tail] = c2;
        adam_state[tail] = _zero_adam();
        gaussians[i] = c1;
        adam_state[i] = _zero_adam();
    }
    else if (a == ACTION_CLONE)
    {
        Gaussian3D clone = parent;

        uint tail = pre_count + tail_offsets[i];
        if (tail < max_splats)
        {
            gaussians[tail] = clone;
            adam_state[tail] = _zero_adam();
        }
    }
}

// splitAndClone plus the SH rest carry; must replace it, not run alongside (same tail slots).
[shader("compute")]
[numthreads(256, 1, 1)]
void splitAndCloneSH(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    RWStructuredBuffer<AdamState> adam_state,
    StructuredBuffer<uint> tail_offsets,
    RWStructuredBuffer<uint> action,
    StructuredBuffer<uint> pre_count_buf,
    RWStructuredBuffer<uint> features_rest,
    RWStructuredBuffer<uint> adam_rest,
    uniform uint rest_floats,
    uniform uint split_rule,
    uniform float split_opacity,
    uniform uint max_splats)
{
    uint i = dtid.x;
    uint pre_count = pre_count_buf[0];
    if (i >= pre_count) return;

    uint a = action[i];
    if (a == ACTION_KEEP || a == ACTION_PRUNE) return;

    Gaussian3D parent = gaussians[i];

    if (a == ACTION_SPLIT && split_rule == SPLIT_RULE_LONG_AXIS)
    {
        uint tail = pre_count + tail_offsets[i];
        if (tail >= max_splats)
        {
            action[i] = ACTION_KEEP;
            return;
        }
        gaussians[tail] = _child_for_split_long_axis(parent, split_opacity, -1.0);
        adam_state[tail] = _zero_adam();
        shInheritRest(tail, i, rest_floats, max_splats, features_rest, adam_rest);
        // The first half overwrites the parent slot and keeps its moments, SH rest ones too.
        gaussians[i] = _child_for_split_long_axis(parent, split_opacity, 1.0);
    }
    else if (a == ACTION_SPLIT)
    {
        Gaussian3D c1 = _child_for_split(parent, i * 2u);
        Gaussian3D c2 = _child_for_split(parent, i * 2u + 1u);

        uint tail = pre_count + tail_offsets[i];
        if (tail >= max_splats)
        {
            action[i] = ACTION_KEEP;
            return;
        }
        gaussians[tail] = c2;
        adam_state[tail] = _zero_adam();
        shInheritRest(tail, i, rest_floats, max_splats, features_rest, adam_rest);
        // Child-1 overwrites the parent slot: keep its features_rest, fresh Adam.
        gaussians[i] = c1;
        adam_state[i] = _zero_adam();
        shZeroRestAdam(i, rest_floats, max_splats, adam_rest);
    }
    else if (a == ACTION_CLONE)
    {
        Gaussian3D clone = parent;

        uint tail = pre_count + tail_offsets[i];
        if (tail < max_splats)
        {
            gaussians[tail] = clone;
            adam_state[tail] = _zero_adam();
            shInheritRest(tail, i, rest_floats, max_splats, features_rest, adam_rest);
        }
    }
}
