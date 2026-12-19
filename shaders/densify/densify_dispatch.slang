// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

[shader("compute")]
[numthreads(1, 1, 1)]
void snapshotCount(
    StructuredBuffer<uint> src,
    RWStructuredBuffer<uint> dst)
{
    dst[0] = src[0];
}

// After the growth scan: total holds the appended slots; it and the counter become pre_count + total.
[shader("compute")]
[numthreads(1, 1, 1)]
void commitGrowth(
    StructuredBuffer<uint> pre_count_buf,
    RWStructuredBuffer<uint> total,
    RWStructuredBuffer<uint> num_gaussians_counter)
{
    uint post_count = pre_count_buf[0] + total[0];
    num_gaussians_counter[0] = post_count;
    total[0] = post_count;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void prepareDensifyArgs(
    StructuredBuffer<uint> count_buf,
    RWStructuredBuffer<uint> dispatch_args,
    uniform uint max_splats)   // defensive cap
{
    uint n = count_buf[0];
    uint groups = (n + 255u) / 256u;
    if (groups == 0u) groups = 1u;
    // Clamp so a corrupted count_buf can never queue an insane number of groups.
    uint max_groups = (max_splats + 255u) / 256u;
    if (max_groups == 0u) max_groups = 1u;
    groups = min(groups, max_groups);
    dispatch_args[0] = groups;
    dispatch_args[1] = 1u;
    dispatch_args[2] = 1u;
}

// One workgroup per selected parent; tile large lists over two dimensions.
[shader("compute")]
[numthreads(1, 1, 1)]
void prepareStructureSplitArgs(
    StructuredBuffer<uint> count_buf,
    RWStructuredBuffer<uint> dispatch_args,
    uniform uint max_splats)
{
    uint groups = max(min(count_buf[0], max_splats), 1u);
    dispatch_args[0] = min(groups, 65535u);
    dispatch_args[1] = (groups + 65534u) / 65535u;
    dispatch_args[2] = 1u;
}
