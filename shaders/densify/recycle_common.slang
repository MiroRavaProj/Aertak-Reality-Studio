// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Dead-splat recycling (#69). A tick runs, after decideActionsSimple:
//   recycleClear     the plan's counters to zero (recycle_keys.slang);
//   recycleKeys      per splat: the sort key -log(u) / s of an eligible live splat (s its mean screen
//                    gradient), 0xFFFFFFFF otherwise, and the dead flag (action PRUNE) for the scan;
//   RadixSort        of the keys: the first n sorted splats are a weighted sample without replacement;
//   PrefixScan       of the dead flags, and recycleDeadList: the dead slots in index order (recycle.slang);
//   recyclePlan      one thread: how many relocate and how many grow;
//   recycleSplit     one thread per source r: its second half goes to the r-th dead slot, or to the tail.
// The pairing comes from a scan and a stable sort, never from an atomic append, so the same inputs give the same
// model on every API and every run. The counts use atomic adds, whose totals do not depend on the order.
// Mirrored by engine.backend.densify.recycle.

#ifndef DENSIFY_RECYCLE_COMMON_SLANG
#define DENSIFY_RECYCLE_COMMON_SLANG

#include "split_rule.slang"

static const uint ACTION_KEEP  = 0;
static const uint ACTION_SPLIT = 1;
static const uint ACTION_CLONE = 2;
static const uint ACTION_PRUNE = 3;

// The plan buffer; mirrored by PLAN_* in engine.backend.densify.recycle.
static const uint PLAN_SOURCES = 0u;
static const uint PLAN_RELOCATED = 1u;
static const uint PLAN_ADDED = 2u;
static const uint PLAN_DEAD = 3u;
static const uint PLAN_ELIGIBLE = 4u;
static const uint PLAN_OVER = 5u;
static const uint PLAN_EVENTS = 6u;
static const uint PLAN_WORDS = 8u;

static const uint FACTOR_BITS = 12u;   // factors in units of 1/4096
static const uint NOT_DRAWN = 0xFFFFFFFFu;

// u in (0, 1], a hash of (seed, step, i): no RNG state. Exact in float: 24 bits.
float recycleUniform(uint seed, uint step, uint i)
{
    uint tick = _wang_hash(step ^ _wang_hash(seed + 0x5BD1E995u));
    uint h = _wang_hash(i * 0x9E3779B9u + tick);
    return (float(h >> 8u) + 1.0) * (1.0 / 16777216.0);
}

#endif // DENSIFY_RECYCLE_COMMON_SLANG
