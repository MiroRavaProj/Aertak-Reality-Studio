// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// One element of a large buffer written, then read back into a small one (test_large_buffers.py).

[shader("compute")]
[numthreads(1, 1, 1)]
void writeAt(uint3 tid: SV_DispatchThreadID, RWStructuredBuffer<uint> big, uniform uint index, uniform uint value)
{
    big[index] = value;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void readAt(uint3 tid: SV_DispatchThreadID, RWStructuredBuffer<uint> big, RWStructuredBuffer<uint> out,
            uniform uint index, uniform uint slot)
{
    out[slot] = big[index];
}
