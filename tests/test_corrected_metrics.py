# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Held-out scores with each photo's colour taken out (#73), and the numpy port of the per-photo ISP."""

from __future__ import annotations

import numpy as np
import pytest

from engine.common import isp
from engine.common.metrics import colour_corrected, isp_corrected_halves, isp_fit, psnr


def _smooth(height: int = 120, width: int = 160) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width] / width
    return np.stack([0.5 + 0.4 * np.sin(7 * x + 2 * y), 0.5 + 0.4 * np.cos(5 * y - 3 * x),
                     0.5 + 0.4 * np.sin(36 * x * y)], -1).astype(np.float32)


def test_a_photo_that_is_a_quadratic_of_the_render_scores_99() -> None:
    render = _smooth()
    u, v, w = np.moveaxis(render.astype(np.float64), -1, 0)
    photo = np.stack([0.1 + 0.6 * u + 0.2 * v * w, 0.8 * v - 0.1 * u * u + 0.15, 0.3 * w + 0.2 * u + 0.1 * w * w], -1)
    corrected, identity = colour_corrected(render, photo.astype(np.float32))
    assert identity == 0
    assert psnr(corrected, photo) > 60.0
    assert psnr(render, photo) < 25.0


def _mip_nerf_360(img: np.ndarray, ref: np.ndarray, num_iters: int = 5, eps: float = 0.5 / 255) -> np.ndarray:
    """Mip-NeRF 360's ``color_correct`` (Barron et al. 2022), written out from its published definition."""
    im0, ref0 = img.reshape(-1, 3).astype(np.float64), ref.reshape(-1, 3).astype(np.float64)

    def is_unclipped(z):
        return (z >= eps) & (z <= 1 - eps)

    mask0 = is_unclipped(im0)
    im = im0
    for _ in range(num_iters):
        a_mat = np.concatenate([im[:, c:c + 1] * im[:, c:] for c in range(3)] + [im, np.ones_like(im[:, :1])], -1)
        warp = []
        for c in range(3):
            mask = mask0[:, c] & is_unclipped(im[:, c]) & is_unclipped(ref0[:, c])
            warp.append(np.linalg.lstsq(np.where(mask[:, None], a_mat, 0), np.where(mask, ref0[:, c], 0),
                                        rcond=-1)[0])
        im = np.clip(a_mat @ np.stack(warp, -1), 0.0, 1.0)
    return im.reshape(img.shape)


def test_the_colour_fit_is_mip_nerf_360s() -> None:
    """Five rounds, each on the last one's result, half a code value from the ends left out: a cubic tone
    change with blown-out pixels gives what the published definition gives."""
    render = _smooth()
    u, v, w = np.moveaxis(render.astype(np.float64), -1, 0)
    photo = np.stack([1.3 * u ** 3 + 0.1, 0.9 * v - 0.4 * (v - 0.5) ** 3 + 0.08 * u, 0.7 * w + 0.4 * w ** 3], -1)
    photo = np.clip(photo, 0.0, 1.0).astype(np.float32)
    corrected, identity = colour_corrected(render, photo)
    expected = _mip_nerf_360(render, photo)
    assert identity == 0 and (photo == 1.0).any()
    np.testing.assert_allclose(corrected, expected, atol=2e-5)
    once = _mip_nerf_360(render, photo, num_iters=1)
    assert psnr(corrected, photo) > psnr(once, photo) + 0.5           # the rounds matter here


def test_a_constant_offset_is_removed() -> None:
    render = _smooth()
    photo = np.clip(render + 0.1, 0.0, 1.0)
    keep = np.all(render + 0.1 < 1.0 - 1 / 255, axis=-1)
    corrected, _ = colour_corrected(render, photo)
    np.testing.assert_allclose(corrected[keep], photo[keep], atol=1e-5)


def test_clipped_pixels_do_not_bend_the_fit() -> None:
    render = _smooth()
    photo = render * 0.9
    render[:30], photo[:30] = 1.0, np.random.default_rng(3).random((30, 160, 3))  # blown out: no colour left
    corrected, _ = colour_corrected(render, photo)
    np.testing.assert_allclose(corrected[30:], photo[30:], atol=1e-5)


def test_masked_pixels_do_not_take_part() -> None:
    render = _smooth()
    photo = render * 0.8 + 0.05
    mask = np.ones(render.shape[:2], bool)
    mask[:, :40] = False
    photo[:, :40] = 0.3                                                   # sky the model does not draw
    corrected, _ = colour_corrected(render, photo, mask)
    np.testing.assert_allclose(corrected[:, 40:], photo[:, 40:], atol=1e-5)


def test_a_channel_without_enough_live_pixels_keeps_the_raw_render() -> None:
    render = _smooth()
    photo = render.copy()
    photo[..., 2] = 1.0                                                   # all clipped: nothing to fit
    corrected, identity = colour_corrected(render, photo)
    assert identity == 1
    np.testing.assert_array_equal(corrected[..., 2], render[..., 2])


def test_a_flat_render_falls_back_to_identity_not_nan() -> None:
    render = np.full((60, 60, 3), 0.4, np.float32)
    photo = _smooth(60, 60)
    corrected, _ = colour_corrected(render, photo)
    assert np.all(np.isfinite(corrected))


def test_zero_isp_parameters_are_the_identity() -> None:
    rgb = _smooth()
    np.testing.assert_allclose(isp.apply_isp(rgb, np.zeros(isp.PARAMS)), rgb, atol=1e-12)
    np.testing.assert_allclose(isp.chroma_homography(np.zeros(8)), np.eye(3), atol=1e-15)


def test_the_chroma_map_keeps_intensity() -> None:
    rng = np.random.default_rng(5)
    linear = rng.uniform(0.0, 2.0, (1000, 3))
    h = isp.chroma_homography(rng.normal(0.0, 2.0, 8))
    out = isp.apply_chroma(linear, h)
    np.testing.assert_allclose(out.sum(-1), linear.sum(-1), rtol=1e-12)
    assert not np.allclose(out, linear)


def test_the_chroma_map_moves_only_the_light() -> None:
    """A render's negative values pass as they are; where channels of mixed signs sum to about zero, the
    chromaticity would be undefined."""
    linear = np.array([[-0.05, 0.01, -0.02], [0.08, 0.02, -0.1], [-1e-6, -2e-6, 1e-7]])
    h = isp.chroma_homography(isp.latents_for_gains(np.array([0.3, -0.2, 0.4])))
    light = np.maximum(linear, 0.0)
    np.testing.assert_allclose(isp.apply_chroma(linear, h), isp.apply_chroma(light, h) + linear - light,
                               rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(isp.apply_chroma(linear, np.eye(3)), linear, rtol=1e-12, atol=1e-18)
    assert np.all(np.isfinite(isp.apply_chroma(linear, h)))


def test_a_small_channel_beside_large_ones_keeps_its_precision() -> None:
    linear = np.array([[3.0, 2.5, 1e-4]], np.float32)
    out = isp.apply_chroma(linear.astype(np.float64), np.eye(3))
    np.testing.assert_allclose(out, linear, rtol=1e-12)


def test_a_diagonal_white_balance_is_a_chroma_homography() -> None:
    stops = np.array([0.3, -0.2, 0.4])
    linear = np.random.default_rng(6).uniform(0.05, 1.0, (500, 3))
    gained = linear * np.exp2(stops)
    expected = gained * (linear.sum(-1) / gained.sum(-1))[:, None]
    out = isp.apply_chroma(linear, isp.chroma_homography(isp.latents_for_gains(stops)))
    np.testing.assert_allclose(out, expected, atol=1e-12)


@pytest.mark.parametrize("model", [isp.CHROMA_MODEL, isp.WHITE_BALANCE_MODEL])
def test_the_isp_fit_recovers_known_parameters(model) -> None:
    rng = np.random.default_rng(7)
    truth = np.zeros(isp.PARAMS)
    truth[0] = 0.4
    truth[9:] = (0.1, -0.1, 0.05)
    if model == isp.CHROMA_MODEL:
        truth[1:9] = rng.normal(0.0, 1.0, 8)
    else:
        truth[1:3] = (0.15, -0.1)
    render = _smooth(300, 400) * 0.7
    photo = isp.apply_isp(render, truth, model)
    fitted = isp_fit(render, photo, model=model, factor=1, prior=0.0)
    np.testing.assert_allclose(fitted, truth, atol=1e-3)


def test_the_isp_score_is_fitted_on_one_half_and_scored_on_the_other() -> None:
    render = _smooth(200, 300) * 0.7
    truth = np.zeros(isp.PARAMS)
    truth[0], truth[1:9] = -0.3, np.linspace(-1.0, 1.0, 8)
    photo = isp.apply_isp(render, truth).astype(np.float32)
    right, photo_right, params = isp_corrected_halves(render, photo)
    assert right.shape == photo_right.shape == (200, 150, 3)
    assert abs(params[0] - truth[0]) < 0.02
    assert psnr(right, photo_right) > 40.0 > psnr(render[:, 150:], photo_right) + 10.0
