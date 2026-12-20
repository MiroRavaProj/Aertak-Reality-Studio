# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""``CameraData`` of ``shaders/common/camera.slang``, packed in one place (#54)."""

from __future__ import annotations

import numpy as np

from engine.data.dataset import Camera

CAMERA_FLOATS = 48                 # view 4x4, proj 4x4, size, lens exponent, lens model, 3 x float4 of lens
CAMERA_BYTES = CAMERA_FLOATS * 4   # 192
LENS_PINHOLE = 0
LENS_OPENCV = 1
LENS_FISHEYE = 2
# Added to a lens kind: its kernels evaluate splats along each pixel's ray (#55 phase 3), from the same
# CameraData (compute.kernels.RAY_LENS_FLAG). A lens takes it once its pixels have rays (ray.slang).
LENS_RAYS = 16
LENS_FISHEYE_RAY = LENS_FISHEYE | LENS_RAYS
# A fisheye whose field of view (2 theta_max) passes this many degrees is drawn with ray-evaluated splats.
RAY_LENS_FOV = 360.0


def lens_kind(camera, ray_fov: float = RAY_LENS_FOV) -> int:
    """Which kernels draw ``camera``: LENS_PINHOLE, LENS_OPENCV, LENS_FISHEYE, or LENS_FISHEYE_RAY for a
    fisheye wider than ``ray_fov`` degrees (``lens & LENS_RAYS`` tells the ray kernels)."""
    lens = getattr(camera, "lens", None)
    if lens is None:
        return LENS_PINHOLE
    if lens.model != "fisheye":
        return LENS_OPENCV
    return LENS_FISHEYE_RAY if 2.0 * np.degrees(lens.theta_max) > ray_fov else LENS_FISHEYE


def pack_camera(camera: Camera, lens_exponent: float = 0.0) -> np.ndarray:
    """The camera as the shaders read it: ``CAMERA_FLOATS`` float32 values (the lens model as uint bits)."""
    data = np.zeros(CAMERA_FLOATS, dtype=np.float32)
    data[0:16] = camera.view_matrix.flatten()
    data[16:32] = camera.proj_matrix.flatten()
    data[32:34] = camera.image_size
    data[34] = lens_exponent
    lens = camera.lens
    if lens is not None and lens.model == "fisheye":
        # k1..k4 in k_radial.xyz and k_rational.x, theta_max in k_radial.w; no natural vignetting (#55).
        data[34] = 0.0
        data[35:36].view(np.uint32)[0] = LENS_FISHEYE
        k1, k2, k3, k4 = lens.k[:4]
        data[36:40] = k1, k2, k3, lens.theta_max
        data[40:44] = k4, 0.0, 0.0, 0.0
    elif lens is not None:
        data[35:36].view(np.uint32)[0] = LENS_OPENCV
        k1, k2, k3, k4, k5, k6 = lens.k
        data[36:40] = k1, k2, k3, lens.r2_max
        data[40:44] = k4, k5, k6, 0.0
        data[44:48] = lens.p[0], lens.p[1], lens.half_extent[0], lens.half_extent[1]
    return data
