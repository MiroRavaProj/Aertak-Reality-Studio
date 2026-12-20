// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Each splat's tile count at its front-to-back rank, so the exclusive scan yields bin_emit's
// depth-ordered write offsets.

[shader("compute")]
[numthreads(256, 1, 1)]
void gatherTileCountsByDepth(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<uint> depth_sorted_ids,
    StructuredBuffer<uint> depth_count,
    StructuredBuffer<uint> tile_count_per_gaussian,
    RWStructuredBuffer<uint> tile_count_by_depth,
    RWStructuredBuffer<uint> visible_stats,  // [0] splats this view sees, [1] the most any view saw
    uniform uint max_splats)
{
    uint rank = dtid.x;
    if (rank >= max_splats) return;
    // The scan covers max_splats entries, so ranks past the sorted count must read zero.
    uint tiles = (rank < depth_count[0]) ? tile_count_per_gaussian[depth_sorted_ids[rank]] : 0u;
    tile_count_by_depth[rank] = tiles;

    // A splat is visible when it touches a tile. One add per wave; the running totals the adds return
    // end at this view's count, so their maximum is the peak over every view.
    uint seen = WaveActiveCountBits(tiles > 0u);
    if (WaveIsFirstLane() && seen > 0u)
    {
        uint before;
        InterlockedAdd(visible_stats[0], seen, before);
        InterlockedMax(visible_stats[1], before + seen);
    }
}
