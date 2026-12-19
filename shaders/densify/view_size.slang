// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// View-relative size limit (#71) on densify ticks: the hard clip of the splats the window saw over the limit,
// and the reset of the per-splat nearest camera distances.

#include "../common/types.slang"
#include "../common/view_size.slang"

// Every slot to "no camera yet": a new densify window, or a fresh buffer.
[shader("compute")]
[numthreads(256, 1, 1)]
void resetViewDistance(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<uint> view_distance,
    uniform uint count)
{
    uint i = dtid.x;
    if (i >= count) return;
    view_distance[i] = VIEW_DISTANCE_UNSEEN;
}

// Hard clip: a splat whose view size from the nearest camera of the window is rho > limit shrinks by
// f = min(rho / limit, max_factor) on every axis, so its shape is kept. It runs before the split decision,
// which then judges the splat (and its children inherit) the new size. rho is taken with the current scales
// and opacity, so the soft hinge's work since the camera saw it is not counted twice.
// raise_opacity != 0: the logit opacity also rises by 3 ln f, but not beyond max(logit, 5), so a shrunk splat
// keeps the opacity a split needs.
[shader("compute")]
[numthreads(256, 1, 1)]
void clipViewSize(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<uint> view_distance_window,
    uniform float limit,
    uniform float max_factor,
    uniform uint raise_opacity,
    uniform uint max_splats)
{
    uint i = dtid.x;
    if (i >= min(num_gaussians_counter[0], max_splats)) return;
    uint bits = view_distance_window[i];
    if (bits == VIEW_DISTANCE_UNSEEN) return;

    Gaussian3D g = gaussians[i];
    float rho = viewSize(g.log_scale, g.opacity, asfloat(bits));
    if (!(rho > limit)) return;
    float shrink = log(min(rho / limit, max_factor));
    g.log_scale -= shrink;
    if (raise_opacity != 0u)
        g.opacity = min(g.opacity + 3.0 * shrink, max(g.opacity, 5.0));
    gaussians[i] = g;
}
