// Training pictures from the photos (#53), as engine.sfm.undistort does with OpenCV on the CPU:
// `remapCubic` removes the lens at the photo's resolution, `reduceArea` takes the picture to the
// training size. Both add in OpenCV's order and round half to even, so that the pictures are
// OpenCV's but for a level here and there where the GPU rounds a sum differently.
//
// A photo arrives as its bytes, 3 a pixel (BGR) one row after another; a picture leaves as a word
// a pixel (BGRX).

uint byteAt(StructuredBuffer<uint> bytes, uint at) { return (bytes[at >> 2] >> ((at & 3u) * 8u)) & 255u; }

// The pixel at (x, y) of a picture `wide` pixels across, 3 or 4 bytes each.
float3 pixel(StructuredBuffer<uint> picture, uint step, uint wide, uint x, uint y)
{
    uint at = (y * wide + x) * step;
    return float3(float(byteAt(picture, at)), float(byteAt(picture, at + 1u)), float(byteAt(picture, at + 2u)));
}

float roundEven(float v)
{
    float low = floor(v), part = v - low;
    if (part > 0.5 || (part == 0.5 && fmod(low, 2.0) != 0.0)) low += 1.0;
    return low;
}

uint pack(float3 v)
{
    uint3 b = uint3(clamp(float3(roundEven(v.x), roundEven(v.y), roundEven(v.z)), 0.0, 255.0));
    return b.x | (b.y << 8) | (b.z << 16) | 0xFF000000u;
}

// OpenCV's BORDER_REFLECT: fedcba|abcdefgh|hgfedcb.
int reflect(int p, int n)
{
    if (n == 1) return 0;
    for (int k = 0; k < 4 && (p < 0 || p >= n); k++)
        p = p < 0 ? -p - 1 : 2 * n - p - 1;
    return p;
}

// cubic: OpenCV's weights of the 32 steps of a pixel (32 x 4). where: each target pixel's
// whole source pixel, x in the low 16 bits and y in the high, both signed; step: its 32nds of a
// pixel, y * 32 + x (OpenCV's CV_16SC2 and CV_16UC1 maps).
[shader("compute")]
[numthreads(8, 8, 1)]
void remapCubic(uint3 tid: SV_DispatchThreadID, StructuredBuffer<uint> photo, StructuredBuffer<uint> where,
                StructuredBuffer<uint> step, StructuredBuffer<float> cubic, RWStructuredBuffer<uint> target,
                uniform uint2 from, uniform uint2 to)
{
    if (any(tid.xy >= to)) return;
    uint k = tid.y * to.x + tid.x;
    uint w = where[k], s = step[k];
    int x = int(w << 16) >> 16, y = int(w) >> 16;
    uint fx = s & 31u, fy = (s >> 5) & 31u;
    float3 sum = 0.0;
    for (int j = 0; j < 4; j++)
    {
        uint row = uint(reflect(y + j - 1, int(from.y)));
        float3 line = 0.0;
        for (int i = 0; i < 4; i++)
            line = line + cubic[fx * 4u + uint(i)] * pixel(photo, 3u, from.x, uint(reflect(x + i - 1, int(from.x))), row);
        sum = sum + cubic[fy * 4u + uint(j)] * line;
    }
    target[k] = pack(sum);
}

// OpenCV's INTER_AREA: each target column (row) takes `count` source columns (rows) from `first`,
// with the weights from `offset` (x then y, one after the other: to.x + to.y entries).
[shader("compute")]
[numthreads(8, 8, 1)]
void reduceArea(uint3 tid: SV_DispatchThreadID, StructuredBuffer<uint> source, StructuredBuffer<uint3> spans,
                StructuredBuffer<float> weights, RWStructuredBuffer<uint> target, uniform uint2 from,
                uniform uint2 to, uniform uint bytes)
{
    if (any(tid.xy >= to)) return;
    uint3 sx = spans[tid.x], sy = spans[to.x + tid.y];
    float3 sum = 0.0;
    for (uint j = 0; j < sy.y; j++)
    {
        float3 line = 0.0;
        for (uint i = 0; i < sx.y; i++)
            line = line + weights[sx.z + i] * pixel(source, bytes, from.x, sx.x + i, sy.x + j);
        sum = sum + weights[sy.z + j] * line;
    }
    target[tid.y * to.x + tid.x] = pack(sum);
}
