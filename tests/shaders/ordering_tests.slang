// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Chains of dispatches where each reads what the previous one wrote, for test_dispatch_order.py (#151). Every
// thread reads an element another group wrote, so a dispatch that starts before the previous one's writes are
// visible reads an old value.

// A different element for every thread in every step: n is a power of two and the multiplier odd.
uint other(uint i, uint n, uint step)
{
    return (i * 7919u + step * 104729u) & (n - 1u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void addFrom(uint3 tid: SV_DispatchThreadID, StructuredBuffer<uint> src, RWStructuredBuffer<uint> dst,
             uniform uint n, uniform uint step)
{
    if (tid.x < n)
        dst[tid.x] = src[other(tid.x, n, step)] + step + 1u;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void mulFrom(uint3 tid: SV_DispatchThreadID, StructuredBuffer<uint> src, RWStructuredBuffer<uint> dst,
             uniform uint n, uniform uint step)
{
    if (tid.x < n)
        dst[tid.x] = src[other(tid.x, n, step)] * 3u + step;
}

// In place: each element once per dispatch, by a different group each step.
[shader("compute")]
[numthreads(64, 1, 1)]
void scaleInPlace(uint3 tid: SV_DispatchThreadID, RWStructuredBuffer<uint> data, uniform uint n, uniform uint step)
{
    if (tid.x < n)
    {
        uint j = other(tid.x, n, step);
        data[j] = data[j] * 5u + step;
    }
}

// The next dispatch's group count from what the previous one wrote: 1 + data[0] % 61.
[shader("compute")]
[numthreads(1, 1, 1)]
void writeArgs(uint3 tid: SV_DispatchThreadID, StructuredBuffer<uint> data, RWStructuredBuffer<uint> args)
{
    args[0] = 1u + data[0] % 61u;
    args[1] = 1u;
    args[2] = 1u;
}

// Run indirectly: adds one to the first 64 x groups elements.
[shader("compute")]
[numthreads(64, 1, 1)]
void countGroups(uint3 tid: SV_DispatchThreadID, RWStructuredBuffer<uint> data)
{
    data[tid.x] += 1u;
}
