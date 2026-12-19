// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// The scale and elongation regularizers of one splat, in the photo loss's pixel-sum units, for the fused
// step (optimizers/fused_step.slang, #94). The same terms addRegularization adds in fixed point.

#ifndef TRAINER_REGULARIZATION_TERMS_SLANG
#define TRAINER_REGULARIZATION_TERMS_SLANG

// d/d log_scale of w_scale * mean(scale) and of the elongation hinge on the largest over the smallest axis.
float3 regularizationLogScale(float3 log_scale, float inv_n, float w_scale, float w_anisotropy,
                              float log_max_anisotropy)
{
    float3 d = float3(0.0);
    if (w_scale > 0.0)
        d += w_scale * exp(log_scale) * inv_n;
    if (w_anisotropy > 0.0)
    {
        float3 ls = log_scale;
        uint hi = ls.x >= ls.y ? (ls.x >= ls.z ? 0u : 2u) : (ls.y >= ls.z ? 1u : 2u);
        uint lo = ls.x < ls.y ? (ls.x < ls.z ? 0u : 2u) : (ls.y < ls.z ? 1u : 2u);
        if (hi != lo && ls[hi] - ls[lo] > log_max_anisotropy)
        {
            float a = w_anisotropy * inv_n;
            d[hi] += a;
            d[lo] -= a;
        }
    }
    return d;
}

#endif // TRAINER_REGULARIZATION_TERMS_SLANG
