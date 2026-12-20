// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Colour of mesh points from the model's renders (#62): texels of an atlas, or vertices.
//
// Each point (with its face's normal) is projected into the views of a group, in a fixed order. A view counts
// where it sees the point unhidden: the view's rendered depth there within the band of the point's depth. Its
// weight is cos^2 of the angle to the normal over the footprint^2 (frontal and close views win). Each point keeps
// the three heaviest views it met, in its own thread (no atomics); the colour is their weighted mean. Averaging
// every view would blur, and painting from views where the point is hidden would smear the occluder over it.
//
//   bakeClear    the three slots of each point emptied
//   bakeViews    one group of views into the slots
//   bakeResolve  the slots into RGBA8 (alpha 255 where a view saw the point, else 0)

// One view: the rows of world -> view, then (fx, fy, cx, cy) in pixels (as shaders/mesh/tsdf.slang).
struct View
{
    float4 r0;
    float4 r1;
    float4 r2;
    float4 lens;
};

View loadView(StructuredBuffer<float4> views, uint v)
{
    View out;
    out.r0 = views[v * 4u + 0u];
    out.r1 = views[v * 4u + 1u];
    out.r2 = views[v * 4u + 2u];
    out.lens = views[v * 4u + 3u];
    return out;
}

float3 toView(View v, float3 x)
{
    return float3(dot(v.r0.xyz, x) + v.r0.w, dot(v.r1.xyz, x) + v.r1.w, dot(v.r2.xyz, x) + v.r2.w);
}

float3 unpackRgb(uint c)
{
    return float3(float(c & 0xffu), float((c >> 8u) & 0xffu), float((c >> 16u) & 0xffu));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bakeClear(uint3 id: SV_DispatchThreadID, RWStructuredBuffer<float4> slots, uniform uint count)
{
    if (id.x >= count * 3u)
        return;
    slots[id.x] = float4(0.0, 0.0, 0.0, 0.0);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bakeViews(
    uint3 id: SV_DispatchThreadID,
    StructuredBuffer<float4> points,          // xyz
    StructuredBuffer<float4> normals,         // xyz unit; zero: no direction (every side counts alike)
    StructuredBuffer<float4> views,
    StructuredBuffer<uint4> view_size,        // width, height, first pixel, unused
    StructuredBuffer<float> depth,            // view depth per pixel, <= 0 where nothing was drawn
    StructuredBuffer<uint> colour,            // RGBA8 per pixel
    RWStructuredBuffer<float4> slots,         // per point three (rgb, weight), heaviest first
    uniform uint count,
    uniform uint view_count,
    uniform float near,                       // the band: at least this...
    uniform float near_px)                    // ...and at least this many pixels of the view
{
    uint i = id.x;
    if (i >= count)
        return;
    float3 x = points[i].xyz;
    float3 n = normals[i].xyz;
    float4 s0 = slots[i * 3u + 0u];
    float4 s1 = slots[i * 3u + 1u];
    float4 s2 = slots[i * 3u + 2u];
    for (uint v = 0u; v < view_count; ++v)        // a fixed order: the same result on every card
    {
        View view = loadView(views, v);
        float3 q = toView(view, x);
        if (!(q.z > 0.0))
            continue;
        uint4 size = view_size[v];
        float2 pf = q.xy / q.z * view.lens.xy + view.lens.zw;
        if (!(pf.x >= 0.0) || !(pf.y >= 0.0) || pf.x >= float(size.x) || pf.y >= float(size.y))
            continue;
        float foot = q.z / view.lens.x;
        float band = max(near, near_px * foot);
        // The eye in the world: -R^T t.
        float3 t = float3(view.r0.w, view.r1.w, view.r2.w);
        float3 eye = -(float3(view.r0.x, view.r1.x, view.r2.x) * t.x + float3(view.r0.y, view.r1.y, view.r2.y) * t.y
                       + float3(view.r0.z, view.r1.z, view.r2.z) * t.z);
        float3 ray = eye - x;
        float c = dot(n, ray) / max(length(ray), 1e-20);
        if (dot(n, n) == 0.0)
            c = 1.0;
        if (!(c > 0.05))
            continue;                               // seen from behind or edge on
        // Bilinear over the four pixels around, keeping those that see this point (not what is in front).
        float2 p = pf - 0.5;
        int2 p0 = int2(floor(p));
        float2 f = p - float2(p0);
        float3 rgb = float3(0.0, 0.0, 0.0);
        float wsum = 0.0;
        for (uint k = 0u; k < 4u; ++k)
        {
            int2 pk = p0 + int2(int(k & 1u), int(k >> 1u));
            pk = clamp(pk, int2(0, 0), int2(int(size.x) - 1, int(size.y) - 1));
            uint at = size.z + uint(pk.y) * size.x + uint(pk.x);
            float d = depth[at];
            if (!(d > 0.0) || abs(d - q.z) > band)
                continue;
            float wk = ((k & 1u) != 0u ? f.x : 1.0 - f.x) * ((k >> 1u) != 0u ? f.y : 1.0 - f.y) + 1e-6;
            rgb += wk * unpackRgb(colour[at]);
            wsum += wk;
        }
        if (!(wsum > 0.0))
            continue;                               // hidden, or nothing drawn there
        float w = c * c / (foot * foot);
        float4 cand = float4(rgb / wsum, w);
        if (w > s0.w)
        {
            s2 = s1;
            s1 = s0;
            s0 = cand;
        }
        else if (w > s1.w)
        {
            s2 = s1;
            s1 = cand;
        }
        else if (w > s2.w)
            s2 = cand;
    }
    slots[i * 3u + 0u] = s0;
    slots[i * 3u + 1u] = s1;
    slots[i * 3u + 2u] = s2;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bakeResolve(uint3 id: SV_DispatchThreadID, StructuredBuffer<float4> slots, RWStructuredBuffer<uint> rgba,
                 uniform uint count)
{
    uint i = id.x;
    if (i >= count)
        return;
    float4 s0 = slots[i * 3u + 0u];
    float4 s1 = slots[i * 3u + 1u];
    float4 s2 = slots[i * 3u + 2u];
    float w = s0.w + s1.w + s2.w;
    if (!(w > 0.0))
    {
        rgba[i] = 0u;
        return;
    }
    float3 c = (s0.rgb * s0.w + s1.rgb * s1.w + s2.rgb * s2.w) / w;
    uint3 u = uint3(clamp(c + 0.5, 0.0, 255.0));
    rgba[i] = u.x | (u.y << 8u) | (u.z << 16u) | (255u << 24u);
}
