"""Log and HDR video frames to BT.709 (#96): the makers' published values, the tables against the formula, 10 bits
against 8, and the flat-picture hint."""
from __future__ import annotations

import numpy as np
import pytest

from engine.survey import colour

FORMULA_CURVES = [name for name, c in colour.CURVES.items() if not c.look]
LOOK_CURVES = [name for name, c in colour.CURVES.items() if c.look]


def _full_range(code: float) -> float:
    """A 10-bit code value written in video range, as the decoder gives it: 0..1 of full range."""
    return (code - 64.0) / 876.0


def _encode(name: str, light: float) -> float:
    """The decoder's 0..1 value that a neutral ``light`` comes out of, by inverting the curve numerically."""
    v = np.linspace(-0.1, 1.1, 400001)
    curve = colour.CURVES[name]
    # Rising only: below black some curves go flat, and N-Log's two pieces meet 0.09% apart.
    y = np.maximum.accumulate(curve.linear(colour.maker_value(v, curve)))
    return float(np.interp(light, y, v))


def _bgr(rgb: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(rgb[..., ::-1])


def test_choices_in_studio_order():
    assert list(colour.CHOICES)[:9] == ["as-is", "hlg", "pq", "dji-dlog-m", "dji-dlog", "apple-log", "gopro-gplog",
                                        "sony-slog3", "panasonic-vlog"]
    assert colour.CHOICES["as-is"] == "As it is"
    assert colour.CHOICES["dji-dlog-m"] == "DJI D-Log M"
    assert colour.CHOICES["apple-log"] == "Apple Log"
    assert colour.CHOICES["sony-slog3"] == "Sony S-Log3"
    assert set(colour.CHOICES) == {"as-is", *colour.CURVES}


def test_from_label():
    assert colour.from_label(18, 9) == "hlg"
    assert colour.from_label(16, 9) == "pq"
    assert colour.from_label(1, 1) == "as-is"
    assert colour.from_label(None, None) == "as-is"
    assert colour.from_label(14, 9) == "as-is"  # BT.2020 SDR is not HDR.


# The makers' own numbers: maker's value (code / 1023 or signal) -> scene light.
PUBLISHED = [
    # Sony S-Log3 technical summary: 0% at 95, 18% at 420, 90% at 598 of 1023.
    (colour.slog3, 95 / 1023, 0.0, 1e-9),
    (colour.slog3, 420 / 1023, 0.18, 1e-9),
    (colour.slog3, 598 / 1023, 0.90, 0.002),
    # Panasonic V-Log reference manual: 0% at 0.125 (128 of 1023), 18% at 0.423 (433), 90% at 602.
    (colour.vlog, 0.125, 0.0, 1e-9),
    (colour.vlog, 0.423, 0.18, 0.001),
    (colour.vlog, 602 / 1023, 0.90, 0.005),
    # Fujifilm F-Log data sheet: 0% at 95, 18% at 470, 90% at 705.
    (colour.flog, 95 / 1023, 0.0, 0.001),
    (colour.flog, 470 / 1023, 0.18, 0.001),
    (colour.flog, 705 / 1023, 0.90, 0.005),
    # Fujifilm F-Log2 data sheet: 0% at 95, 18% at 400, 90% at 570.
    (colour.flog2, 95 / 1023, 0.0, 0.001),
    (colour.flog2, 400 / 1023, 0.18, 0.001),
    (colour.flog2, 570 / 1023, 0.90, 0.002),
    # DJI's D-Log white paper: black at 0.0929 (95 of 1023), as S-Log3's.
    (colour.dlog, 0.0929, 0.0, 1e-9),
    # Insta360's I-Log white paper: black at 0.09055934.
    (colour.ilog, 0.09055934, 0.0, 1e-9),
    # Canon Log 3 on the video-range signal: black at 7.3059361%; 18% grey at full code 0.343389651726069.
    (colour.canon_log3, 0.073059361, 0.0, 1e-9),
    (colour.canon_log3, (0.343389651726069 * 1023 - 64) / 876, 0.18, 1e-6),
    # Nikon N-Log specification: the cube below 452 of 1023, the exponential from there, 619 at light 1.
    (colour.nlog, 619 / 1023, 1.0, 1e-9),
    (colour.nlog, 0.0075 ** (1 / 3) * 650 / 1023, 0.0, 1e-9),
    # Apple Log profile: 18% grey at 0.4882724, black (light 0) at c R0^2.
    (colour.apple_log, 0.4882724, 0.18, 1e-5),
    (colour.apple_log, 47.28711236 * 0.05641088 ** 2, 0.0, 1e-7),
    # GoPro Labs: log base 400 and 600, 0 at 0 and 1 at clip (GP-Log2 at its +1.8 EV).
    (colour.gplog, 0.0, 0.0, 1e-12),
    (colour.gplog, 1.0, 1.0, 1e-12),
    (colour.gplog2, 1.0, 2.0 ** 1.8, 1e-9),
]


@pytest.mark.parametrize("curve, value, light, tolerance", PUBLISHED)
def test_published_values(curve, value, light, tolerance):
    assert float(curve(np.float64(value))) == pytest.approx(light, abs=tolerance)


def test_curves_are_continuous_at_their_joins():
    for curve, join in [(colour.slog3, 171.2102946929 / 1023), (colour.vlog, 0.181), (colour.flog, 0.100537775223865),
                        (colour.flog2, 0.100686685370811), (colour.dlog, 0.14), (colour.ilog, 0.154402),
                        (colour.nlog, 452 / 1023), (colour.canon_log3, 0.105357102), (colour.canon_log3, 0.04076162)]:
        below, above = curve(np.float64(join - 1e-9)), curve(np.float64(join + 1e-9))
        # Within 0.1%: Nikon's rounded constants leave N-Log 0.09% apart at its join.
        assert abs(float(above - below)) <= 1e-3 * max(abs(float(above)), 0.02), curve.__name__
    pt = 47.28711236 * (0.01 + 0.05641088) ** 2  # Apple Log: the square meets the log at light 0.01.
    assert float(colour.apple_log(np.float64(pt))) == pytest.approx(0.01, abs=1e-6)
    assert float(colour.apple_log(np.float64(pt - 1e-9))) == pytest.approx(0.01, abs=1e-6)


def test_hlg_against_bt2100():
    assert float(colour.hlg_scene(np.float64(0.5))) == pytest.approx(1 / 12, abs=1e-12)
    assert float(colour.hlg_scene(np.float64(1.0))) == pytest.approx(1.0, abs=1e-6)
    assert float(colour.hlg_scene(np.float64(0.0))) == 0.0
    # Reference white (75%) at 1.0; BT.2408's 18% grey card (38%) near 0.18.
    assert float(colour.hlg(np.float64(0.75))) == pytest.approx(1.0, abs=1e-12)
    assert float(colour.hlg(np.float64(0.38))) == pytest.approx(0.18, abs=0.003)


def test_pq_against_bt2100():
    assert float(colour.pq_nits(np.float64(0.0))) == 0.0
    assert float(colour.pq_nits(np.float64(1.0))) == pytest.approx(10000.0, rel=1e-9)
    assert float(colour.pq_nits(np.float64(0.508078))) == pytest.approx(100.0, rel=2e-4)
    assert float(colour.pq_nits(np.float64(0.751827))) == pytest.approx(1000.0, rel=2e-4)
    assert float(colour.pq_nits(np.float64(0.580690))) == pytest.approx(203.0, rel=2e-4)  # BT.2408 diffuse white.
    # Diffuse white at 1.0, BT.2408's grey card (26 cd/m^2) near 0.18.
    assert float(colour.pq(np.float64(0.580690))) == pytest.approx(1.0, abs=2e-4)
    grey = float(np.interp(26.0, colour.pq_nits(np.linspace(0, 1, 200001)), np.linspace(0, 1, 200001)))
    assert float(colour.pq(np.float64(grey))) == pytest.approx(0.18, abs=0.002)


def test_gamut_matrices():
    # ITU-R BT.2087: BT.2020 to BT.709, to 4 decimals.
    bt2087 = np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]])
    assert np.abs(colour.to_709_matrix("bt2020") - bt2087).max() < 1e-4
    assert np.allclose(colour.to_709_matrix("bt709"), np.eye(3))
    for gamut in colour.PRIMARIES:
        assert np.allclose(colour.to_709_matrix(gamut).sum(1), 1.0), gamut  # Same white, D65.


def test_roll_off():
    x = np.linspace(0, 30, 300001)
    for top in (1.0, 3.77, 18.5, 27.2):
        y = colour.roll_off(x, top)
        assert (np.diff(y) >= 0).all()
        assert y.max() == pytest.approx(1.0)
        assert np.array_equal(y[x <= colour.KNEE], x[x <= colour.KNEE])
        if top > 1.0:
            slope = (colour.roll_off(np.float64(colour.KNEE + 1e-7), top) - colour.KNEE) / 1e-7
            assert slope == pytest.approx(1.0, abs=1e-4)
            assert float(colour.roll_off(np.float64(top), top)) == pytest.approx(1.0)


@pytest.mark.parametrize("name", list(colour.CHOICES))
@pytest.mark.parametrize("dtype, top", [(np.uint8, 255), (np.uint16, 1023)])
def test_apply_dtype_and_shape(name, dtype, top):
    frame = np.random.default_rng(0).integers(0, top + 1, (7, 11, 3)).astype(dtype)
    out = colour.Conversion(name).apply(frame)
    assert out.dtype == np.uint8 and out.shape == (7, 11, 3)


def test_apply_refuses_other_frames():
    conversion = colour.Conversion("sony-slog3")
    with pytest.raises(ValueError):
        conversion.apply(np.zeros((4, 4), np.uint8))
    with pytest.raises(ValueError):
        conversion.apply(np.zeros((4, 4, 3), np.float32))
    with pytest.raises(ValueError):
        colour.Conversion("s-log9")


def test_as_is_is_the_identity():
    frame = np.random.default_rng(1).integers(0, 256, (16, 16, 3)).astype(np.uint8)
    conversion = colour.Conversion("as-is")
    assert np.array_equal(conversion.apply(frame), frame)
    ten = np.arange(1024, dtype=np.uint16).reshape(32, 32, 1).repeat(3, 2)
    assert np.array_equal(conversion.apply(ten), np.round(ten * (255 / 1023)).astype(np.uint8))


def _dense_codes(top: int) -> np.ndarray:
    """Every corner and edge region of the cube on a grid, random colours, and the whole grey axis."""
    step = 31 if top == 1023 else 8
    g = np.r_[np.arange(0, top + 1, step), top]
    grid = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    rng = np.random.default_rng(2)
    grey = np.repeat(np.arange(top + 1)[:, None], 3, 1)
    return np.concatenate([grid, rng.integers(0, top + 1, (60000, 3)), grey])


@pytest.mark.parametrize("name", list(colour.CURVES))
@pytest.mark.parametrize("dtype, top", [(np.uint8, 255), (np.uint16, 1023)])
@pytest.mark.parametrize("video_range", [True, False])
def test_tables_match_the_formula(name, dtype, top, video_range):
    codes = _dense_codes(top)
    got = colour.Conversion(name, video_range).apply(_bgr(codes[None].astype(dtype)))[0, :, ::-1].astype(int)
    exact = np.round(colour.to_709(codes / top, name, video_range) * 255).astype(int)
    assert np.abs(got - exact).max() <= 1


@pytest.mark.parametrize("name", list(colour.CURVES))
def test_monotone_per_channel(name):
    conversion = colour.Conversion(name)
    ramp = np.arange(1024)
    grey = conversion.apply(np.repeat(ramp[:, None], 3, 1)[None].astype(np.uint16))[0]
    # A fitted look follows DJI's LUT, and the 2025 one's grey axis falls by 0.18 of a level in the deep shadows
    # (code 46) in the formula itself; rounding can show that as one level. The published curves never fall.
    falls = 1 if colour.CURVES[name].look else 0
    assert np.diff(grey.astype(int), axis=0).min() >= -falls
    assert int(grey[-1].min()) >= 235 and int(grey[0].max()) <= 8
    for channel in range(3):
        for other in (0, 300, 600, 1023):
            rgb = np.full((1024, 3), other)
            rgb[:, channel] = ramp
            out = conversion.apply(_bgr(rgb[None].astype(np.uint16)))[0, :, ::-1]
            assert (np.diff(out[:, channel].astype(int)) >= 0).all(), (channel, other)


@pytest.mark.parametrize("name", FORMULA_CURVES)
def test_grey_card_lands_on_bt709_grey(name):
    """18% grey written by the camera comes out at the BT.709 OETF of 0.18 (104 of 255), neutral."""
    v = _encode(name, colour.GREY)
    frame = np.full((2, 2, 3), round(v * 1023), np.uint16)
    out = colour.Conversion(name).apply(frame)
    assert np.abs(out.astype(int) - 104).max() <= 1


def test_video_range_undoes_the_decoders_stretch():
    # S-Log3's 18% grey is code 420 as written; the decoder stretches video range to full.
    grey = round(_full_range(420) * 1023)
    out = colour.Conversion("sony-slog3").apply(np.full((1, 1, 3), grey, np.uint16))
    assert abs(int(out[0, 0, 0]) - 104) <= 1
    full = colour.Conversion("sony-slog3", video_range=False).apply(np.full((1, 1, 3), 420, np.uint16))
    assert abs(int(full[0, 0, 0]) - 104) <= 1
    # Signals (HLG, PQ, Apple Log, Canon Log 3) are the same either way.
    frame = np.random.default_rng(3).integers(0, 1024, (8, 8, 3)).astype(np.uint16)
    for name in ("hlg", "pq", "apple-log", "canon-clog3"):
        assert np.array_equal(colour.Conversion(name).apply(frame), colour.Conversion(name, False).apply(frame))


@pytest.mark.parametrize("name", LOOK_CURVES)
def test_dlog_m_grey(name):
    """D-Log M follows DJI's rendering: a mid grey comes out mid grey and neutral."""
    v = _encode(name, colour.GREY)
    out = colour.Conversion(name).apply(np.full((1, 1, 3), round(v * 1023), np.uint16)).astype(int)[0, 0]
    assert 70 <= out.min() and out.max() <= 150
    assert out.max() - out.min() <= 6


def test_ten_bits_band_less_than_eight():
    """A dark ramp in S-Log3, from deep shadow to 18% grey: from 10 bits it has more steps and smaller ones than from
    8, and is closer to the formula."""
    light = np.geomspace(0.01, 0.18, 4000)
    v = np.array([_encode("sony-slog3", x) for x in light[::40]])
    v = np.interp(np.arange(4000), np.arange(0, 4000, 40), v)
    ten = np.round(v * 1023).astype(np.uint16)
    eight = np.round(v * 255).astype(np.uint8)
    conversion = colour.Conversion("sony-slog3")
    out10 = conversion.apply(np.repeat(ten[None, :, None], 3, 2))[0, :, 1].astype(int)
    out8 = conversion.apply(np.repeat(eight[None, :, None], 3, 2))[0, :, 1].astype(int)
    exact = colour.to_709(np.repeat(v[:, None], 3, 1), "sony-slog3")[:, 1] * 255
    assert len(np.unique(out10)) > 1.2 * len(np.unique(out8))
    assert np.diff(out10).max() == 1 and np.diff(out8).max() >= 2
    assert np.abs(out10 - exact).max() < np.abs(out8 - exact).max()


def _photo(seed: int) -> np.ndarray:
    """A normal BT.709 picture: smooth shapes from black to white, with texture."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:240, 0:320] / 320.0
    base = 0.5 + 0.5 * np.sin(6 * x + 3 * y + seed) * np.cos(4 * y - 2 * x)
    return np.clip(base + rng.normal(0, 0.03, base.shape), 0, 1)


def test_looks_flat():
    normal = [np.round(_photo(s) * 255).astype(np.uint8) for s in range(3)]
    assert not colour.looks_flat(normal)
    # The same pictures as S-Log3 writes them: BT.709 back to light, into the log curve, video range stretched.
    oetf = np.linspace(0, 1, 4097)
    flat = []
    for picture in normal:
        light = np.interp(picture / 255.0, colour.bt709_oetf(oetf), oetf) * 0.9  # White at 90%.
        code = 420 + 261.5 * np.log10((np.maximum(light, 0.0) + 0.01) / 0.19)
        flat.append(np.round(np.clip(_full_range(code), 0, 1) * 255).astype(np.uint8))
    assert colour.looks_flat(flat)
    assert colour.looks_flat([(f.astype(np.uint16) * 4) for f in flat])  # 10 bits too.
    assert not colour.looks_flat([np.full((8, 8), 128, np.uint8)[:0]])
    assert not colour.looks_flat([np.zeros((8, 8), np.uint8)])


def _hdr_clip(path, grey: int):
    """A second of an even grey of ``grey`` in 10 bits, said to be HLG in BT.2020."""
    av = pytest.importorskip("av")
    from fractions import Fraction
    with av.open(str(path), "w", format="mp4") as box:
        stream = box.add_stream("libx264", rate=Fraction(10))
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p10le"
        stream.options = {"crf": "0"}
        context = stream.codec_context
        context.color_trc, context.color_primaries, context.colorspace = 18, 9, 9
        frame = av.VideoFrame(64, 48, "yuv420p10le")
        for plane, value in zip(frame.planes, (grey, 512, 512)):
            plane.update(np.full(plane.buffer_size // 2, value, "<u2").tobytes())
        for _ in range(10):
            for packet in stream.encode(frame):
                box.mux(packet)
        for packet in stream.encode():
            box.mux(packet)


def test_an_hlg_video_gives_normal_photos_without_being_asked(tmp_path):
    import cv2

    from engine.survey import video
    path = tmp_path / "phone.mp4"
    _hdr_clip(path, 600)
    said, source = video.said_of(path)
    assert said.colour == "hlg" and "HLG, as the file says" in source
    video.extract(path, tmp_path / "out", 2.0)
    video.extract(path, tmp_path / "plain", 2.0, colour="as-is")
    out = cv2.imread(str(sorted((tmp_path / "out").iterdir())[0]))
    plain = cv2.imread(str(sorted((tmp_path / "plain").iterdir())[0]))
    code = (600 - 64) / 876 * 1023  # The grey as the decoder stretches it to full range.
    want = colour.Conversion("hlg").apply(np.full((1, 1, 3), round(code), np.uint16))[0, 0]
    assert np.abs(out[24, 32].astype(int) - want).max() <= 2
    assert abs(int(plain[24, 32, 1]) - round(code / 4)) <= 2 and abs(int(want[1]) - int(plain[24, 32, 1])) > 20
