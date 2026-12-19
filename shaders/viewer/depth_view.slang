// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// Studio's depth view (#50): the median depth of each pixel coloured from near to far, on a log scale
// around the orbit centre, and shaded by the slope of the depth so the shape reads. Pixels the model
// hides less than half of stay empty, as the surface model leaves them.

static const float NO_SURFACE_ABOVE = -1.0e38;

float3 turbo(float t)
{
    // Polynomial fit of the Turbo colour map (Mikhailov 2019).
    t = saturate(t);
    float4 kr = float4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    float4 kg = float4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    float4 kb = float4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    float2 kr2 = float2(-152.94239396, 59.28637943);
    float2 kg2 = float2(4.27729857, 2.82956604);
    float2 kb2 = float2(-89.90310912, 27.34824973);
    float4 v4 = float4(1.0, t, t * t, t * t * t);
    float2 v2 = v4.zw * v4.z;
    return saturate(float3(dot(v4, kr) + dot(v2, kr2), dot(v4, kg) + dot(v2, kg2), dot(v4, kb) + dot(v2, kb2)));
}

float medianAt(Texture2D<float2> depth, int2 p, int2 size)
{
    return depth.Load(int3(clamp(p, int2(0, 0), size - 1), 0)).y;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void depthView(
    uint3 dtid: SV_DispatchThreadID,
    Texture2D<float2> depth_image,
    RWTexture2D<float4> view_image,
    uniform uint2 frame_dim,
    uniform float centre_depth,     // the orbit centre's distance: mid-scale
    uniform float focal_px)         // pixels per unit at depth 1, for the slope
{
    int2 p = int2(dtid.xy);
    int2 size = int2(frame_dim);
    if (any(p >= size)) return;
    float d = medianAt(depth_image, p, size);
    if (d <= NO_SURFACE_ABOVE || d <= 0.0)
    {
        view_image[p] = float4(0.0);
        return;
    }
    float t = 0.5 + log2(d / max(centre_depth, 1e-6)) / 6.0;   // 1/8 to 8 times the orbit distance
    float3 c = turbo(t);
    // Slope from the neighbours that have a surface: depth change per unit across the screen.
    float dx = 0.0, dy = 0.0;
    float r = medianAt(depth_image, p + int2(1, 0), size), l = medianAt(depth_image, p - int2(1, 0), size);
    float u = medianAt(depth_image, p - int2(0, 1), size), b = medianAt(depth_image, p + int2(0, 1), size);
    float step = d / max(focal_px, 1e-6);   // the width of a pixel at depth d
    if (r > 0.0 && l > 0.0) dx = (r - l) / (2.0 * step);
    if (u > 0.0 && b > 0.0) dy = (b - u) / (2.0 * step);
    float3 n = normalize(float3(-dx, dy, 1.0));
    float shade = 0.45 + 0.55 * saturate(dot(n, normalize(float3(-0.4, 0.5, 0.75))));
    view_image[p] = float4(c * shade, 1.0);
}
