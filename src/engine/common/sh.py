# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Spherical-harmonics band math and the fp16 packing of the rest coefficients;
band limits mirror ``shaders/primitives/gaussian/sh_layout.slang``."""

from __future__ import annotations

import numpy as np

SH_MAX_DEGREE = 3


def sh_rest_coeffs(degree: int) -> int:
    """Rest coefficients per channel (excluding the DC term) at ``degree``."""
    if not 0 <= degree <= SH_MAX_DEGREE:
        raise ValueError(f"sh degree {degree} out of range [0, {SH_MAX_DEGREE}]")
    return (degree + 1) * (degree + 1) - 1


SH_REST_COEFFS_MAX = sh_rest_coeffs(SH_MAX_DEGREE)
SH_REST_FLOATS_MAX = SH_REST_COEFFS_MAX * 3


def sh_band_of_rest_float(s: int) -> int:
    """The band (1 to 3) of rest float ``s``: three floats (RGB) per coefficient, band-ordered."""
    k = s // 3
    return 1 if k < 3 else (2 if k < 8 else 3)


def sh_band_roughness(s: int) -> float:
    """Angular roughness l(l+1) of rest float ``s``'s band, relative to band 1 (mirrors shBandRoughness)."""
    band = sh_band_of_rest_float(s)
    return band * (band + 1) / 2.0


# Real SH band constants, as in shaders/primitives/gaussian/sh.slang.
_C1 = 0.4886025119029199
_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658,
       1.445305721320277, -0.5900435899266435)


def sh_rest_basis(dirs: np.ndarray, degree: int) -> np.ndarray:
    """``(N, 15)``: what the colour multiplies each rest coefficient by for unit view directions ``dirs``
    ``(N, 3)``, 0 above ``degree`` (mirrors shRestBasis). The rest gradient is this times dL/dc (#88)."""
    d = np.asarray(dirs, np.float64)
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    out = np.zeros((len(d), SH_REST_COEFFS_MAX))
    if degree >= 1:
        out[:, 0:3] = np.stack([-_C1 * y, _C1 * z, -_C1 * x], 1)
    if degree >= 2:
        xx, yy, zz = x * x, y * y, z * z
        out[:, 3:8] = np.stack([_C2[0] * x * y, _C2[1] * y * z, _C2[2] * (2 * zz - xx - yy),
                                _C2[3] * x * z, _C2[4] * (xx - yy)], 1)
    if degree >= 3:
        out[:, 8:15] = np.stack([_C3[0] * y * (3 * xx - yy), _C3[1] * x * y * z, _C3[2] * y * (4 * zz - xx - yy),
                                 _C3[3] * z * (2 * zz - 3 * xx - 3 * yy), _C3[4] * x * (4 * zz - xx - yy),
                                 _C3[5] * z * (xx - yy), _C3[6] * x * (xx - 3 * yy)], 1)
    return out


def sh_degree_from_rest_floats(rest_floats: int) -> int:
    """Inverse of ``3 * sh_rest_coeffs(degree)``."""
    if rest_floats <= 0:
        return 0
    degree = int(round((rest_floats // 3 + 1) ** 0.5)) - 1
    return max(0, min(degree, SH_MAX_DEGREE))


def sh_feature_uints(rest_floats: int) -> int:
    """uint32 words per splat for fp16-packed rest coefficients (two per word)."""
    return (rest_floats + 1) // 2


def pack_features_rest(features: np.ndarray) -> np.ndarray:
    """``(N, rest_floats)`` float32 -> flat uint32, two fp16 per word (shader readHalfScalar)."""
    features = np.ascontiguousarray(features, dtype=np.float32)
    n, rest_floats = features.shape
    words = sh_feature_uints(rest_floats)
    padded = np.zeros((n, words * 2), np.float32)
    padded[:, :rest_floats] = features
    halves = padded.astype(np.float16).view(np.uint16).reshape(n, words, 2).astype(np.uint32)
    return (halves[..., 0] | (halves[..., 1] << 16)).reshape(-1)


def unpack_features_rest(packed: np.ndarray, n: int, rest_floats: int) -> np.ndarray:
    """Inverse of :func:`pack_features_rest`."""
    # Each word stores the low half first. The last half can be padding.
    words = np.ascontiguousarray(packed, dtype="<u4")
    halves = words.view("<f2").reshape(n, 2 * sh_feature_uints(rest_floats))
    return halves[:, :rest_floats].astype(np.float32)
