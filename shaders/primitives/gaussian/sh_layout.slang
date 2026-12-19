// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// SH band limits; mirrored by engine.common.sh.

#ifndef TRAINER_SH_LAYOUT
#define TRAINER_SH_LAYOUT

static const int SH_MAX_DEGREE = 3;
static const int SH_REST_COEFFS = 15;  // per channel, excludes the DC term
static const int SH_REST_FLOATS = 45;  // SH_REST_COEFFS * 3

// The rest coefficients are band-ordered, three floats (RGB) per coefficient, so float s belongs to
// coefficient s / 3: 0-2 band 1, 3-7 band 2, 8-14 band 3. The angular roughness of band l is l(l+1);
// relative to band 1 that is 1, 3 and 6. Mirrored by engine.common.sh.sh_band_roughness.
float shBandRoughness(uint s)
{
    uint k = s / 3u;
    return k < 3u ? 1.0 : (k < 8u ? 3.0 : 6.0);
}

#endif // TRAINER_SH_LAYOUT
