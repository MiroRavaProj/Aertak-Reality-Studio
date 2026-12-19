"""A video's own GPS track (engine.survey.track): every DJI subtitle dialect, GoPro's GPMF, CAMM, and the checks.

The files are made here, a few cues or payloads each, from the public descriptions of each form."""
from __future__ import annotations

import math
import struct
from pathlib import Path

import pytest

from engine.survey import track
from engine.survey.track import Sample, Track

LAT, LON = 45.123456, 10.654321


def _srt(path: Path, cues: list[str], step: float = 1 / 30, first: int = 1, bom: bool = False) -> Path:
    def clock(t: float) -> str:
        ms = round(t * 1000)
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    text = "".join(f"{k + first}\n{clock(k * step)} --> {clock((k + 1) * step)}\n{cue}\n\n" for k, cue in enumerate(cues))
    path.write_bytes(("\ufeff" if bom else "").encode() + text.encode("utf-8"))
    return path


# The DJI dialects.

def test_mavic3_per_frame(tmp_path):
    cues = [f'<font size="28">FrameCnt: {k + 1}, DiffTime: 33ms\n2023-04-14 10:43:13.567\n[iso: 220] '
            f'[shutter: 1/100.0] [fnum: 2.8] [ev: 0] [color_md : default] [focal_len: 24.00] '
            f'[latitude: {LAT + k * 1e-6:.7f}] [longitude: {LON:.6f}] [rel_alt: 30.100 abs_alt: 150.200] '
            f'[gb_yaw: -12.3 gb_pitch: -45.0 gb_roll: 0.0] </font>' for k in range(30)]
    samples, form = track._srt(_srt(tmp_path / "DJI_0001.SRT", cues, bom=True))
    assert len(samples) == 30
    s = samples[3]
    assert s.time == pytest.approx(0.1)  # Cue 4 is frame 3, at its own start.
    assert s.lat == pytest.approx(LAT + 3e-6) and s.lon == pytest.approx(LON)
    assert (s.rel_alt, s.alt) == (pytest.approx(30.1), pytest.approx(150.2))
    assert (s.iso, s.shutter, s.fnumber, s.focal35) == (220, pytest.approx(0.01), pytest.approx(2.8), 24)
    assert (s.yaw, s.pitch, s.roll) == (-12.3, -45.0, 0.0)
    assert "[latitude] [longitude]" in form and "one a frame" in form and "gimbal angles in 30 cues" in form


def test_mavic2_hundredths_and_misspelt_longitude(tmp_path):
    cues = [f'<font size="36">SrtCnt : {k + 1}, DiffTime : 33ms\n2019-07-01 10:00:00,000,000\n[iso : 100] '
            f'[shutter : 1/80.0] [fnum : 280] [ev : 0] [ct : 5300] [color_md : default] [focal_len : 280] '
            f'[latitude : {LAT + k * 1e-6:.7f}] [longtitude : {LON:.6f}] [altitude: 120.5] </font>' for k in range(5)]
    s = track.read_srt(_srt(tmp_path / "a.srt", cues))[1]
    assert (s.lat, s.lon, s.alt) == (pytest.approx(LAT + 1e-6), pytest.approx(LON), 120.5)
    assert (s.fnumber, s.focal35, s.shutter) == (pytest.approx(2.8), pytest.approx(28.0), pytest.approx(1 / 80))


def test_old_phantom_one_a_second(tmp_path):
    cues = [f"HOME({LON:.4f},{LAT:.4f}) 2017.08.05 14:11:51\nGPS({LON + k * 1e-4:.4f},{LAT:.4f},16) "
            f"BAROMETER:1.9\nISO:100 Shutter:60 EV: Fnum:2.2" for k in range(4)]
    cues.append(f"HOME({LON:.4f},{LAT:.4f})\nGPS({LON:.4f},{LAT:.4f},3) Hb:2.5\nISO:100 Shutter:60 EV: Fnum:2.2")
    samples, form = track._srt(_srt(tmp_path / "a.SRT", cues, step=1.0))
    assert [s.time for s in samples] == [0, 1, 2, 3, 4]
    s = samples[2]
    assert (s.lat, s.lon, s.rel_alt) == (pytest.approx(LAT, abs=1e-4), pytest.approx(LON + 2e-4, abs=1e-4), 1.9)
    assert (s.iso, s.shutter, s.fnumber, s.fix) == (100, pytest.approx(1 / 60), 2.2, True)
    assert samples[4].fix is False and samples[4].rel_alt == 2.5  # Three satellites: no fix.
    assert "GPS(lon, lat, satellites)" in form and "one a frame" not in form


def test_mavic_mini_and_p4rtk(tmp_path):
    cue = (f'<font size="36">FrameCnt : 1, DiffTime : 33ms\n2020-01-01 10:00:00,000,000\nF/2.8, SS 30.15, ISO 260, '
           f'EV -1.7, GPS ({LON:.6f}, {LAT:.6f}, 17), D 221.21m, H 200.70m, H.S 0.00m/s, F.PRY (-3.1°, 2.0°, 120.5°), '
           f'G.PRY (-90.0°, 0.0°, 120.5°)</font>')
    s = track.read_srt(_srt(tmp_path / "a.srt", [cue]))[0]
    assert (s.lat, s.lon, s.rel_alt, s.alt, s.fix) == (pytest.approx(LAT), pytest.approx(LON), 200.7, None, True)
    assert (s.fnumber, s.shutter, s.iso) == (2.8, pytest.approx(1 / 30.15), 260)
    assert (s.pitch, s.roll, s.yaw) == (-90.0, 0.0, 120.5)


def test_matrice_300_latitude_first(tmp_path):
    s, form = track._srt(_srt(tmp_path / "a.srt", [f"GPS({LAT:.6f},{LON:.6f},0.0M) BAROMETER:0.3M"]))
    assert (s[0].lat, s[0].lon, s[0].rel_alt) == (pytest.approx(LAT), pytest.approx(LON), 0.3)
    assert "GPS(lat, lon, ...M)" in form


def test_zero_zero_is_read_raw_and_dropped_by_the_checks(tmp_path):
    cues = ["[latitude: 0.000000] [longitude: 0.000000] [rel_alt: 0 abs_alt: 0]"] + [
        f"[latitude: {LAT + k * 1e-5:.6f}] [longitude: {LON:.6f}]" for k in range(12)]
    samples = track.read_srt(_srt(tmp_path / "a.srt", cues, step=0.5))
    assert (samples[0].lat, samples[0].lon) == (0, 0)
    kept, why = track.checked(samples)
    assert why == "" and len(kept) == 12 and all(s.lat != 0 for s in kept)


def test_radians_firmware(tmp_path):
    cues = [f"[latitude: {math.radians(LAT) + k * 1e-6:.9f}] [longitude: {math.radians(LON):.9f}] [altitude: 50]"
            for k in range(5)]
    samples, form = track._srt(_srt(tmp_path / "a.srt", cues))
    assert samples[0].lat == pytest.approx(LAT, abs=1e-6) and samples[0].lon == pytest.approx(LON, abs=1e-6)
    assert "radians" in form


def test_real_fixes_near_the_equator_are_not_radians(tmp_path):
    cues = [f"[latitude: {0.5 + k * 1e-3:.6f}] [longitude: 0.7]" for k in range(5)]
    assert track.read_srt(_srt(tmp_path / "a.srt", cues))[4].lat == pytest.approx(0.504)


def test_subtitles_only(tmp_path):
    assert track.read_srt(_srt(tmp_path / "a.srt", ["Hello there", "<i>Look: a bird</i>"], step=2.0)) == []
    assert track.read_srt(tmp_path / "missing.srt") == []


def test_srt_beside_any_case(tmp_path):
    (tmp_path / "DJI_0001.MP4").write_bytes(b"")
    (tmp_path / "DJI_0001.srt").write_text("")
    (tmp_path / "clip.mp4").write_bytes(b"")
    (tmp_path / "clip.SRT").write_text("")
    (tmp_path / "other.mp4").write_bytes(b"")
    assert track.srt_beside(tmp_path / "DJI_0001.MP4").name == "DJI_0001.srt"
    assert track.srt_beside(tmp_path / "clip.mp4").name == "clip.SRT"
    assert track.srt_beside(tmp_path / "other.mp4") is None


# The checks.

def _line(n: int, speed: float = 5.0, step: float = 1.0, **kw) -> list[Sample]:
    """``n`` fixes northward at ``speed`` m/s, ``step`` s apart."""
    return [Sample(k * step, LAT + k * step * speed / 111195.0, LON, **kw) for k in range(n)]


def test_a_good_track_is_kept_whole():
    samples = _line(20)
    kept, why = track.checked(samples)
    assert why == "" and kept == samples


def test_jumps_no_fix_and_dop_are_dropped():
    samples = _line(20)
    samples[5] = Sample(5.0, LAT + 0.01, LON)  # A kilometre in a second.
    samples[8].fix = False
    samples[11].dop = 8.0
    samples[12].dop = 4.0
    kept, why = track.checked(samples)
    assert why == "" and [s.time for s in kept] == [k for k in range(20) if k not in (5, 8, 11)]


def test_a_wild_first_fix_does_not_throw_out_the_rest():
    samples = _line(20)
    samples[0] = Sample(0.0, LAT - 0.05, LON)
    kept, why = track.checked(samples)
    assert why == "" and [s.time for s in kept] == list(range(1, 20))


def test_repeats_while_moving_are_dropped():
    samples = _line(20)
    for k in range(6, 11):  # Fix 5 given again for five seconds.
        samples[k] = replace_position(samples[k], samples[5])
    kept, why = track.checked(samples)
    assert why == "" and [s.time for s in kept] == [k for k in range(20) if k not in range(6, 11)]


def test_short_repeats_are_kept():
    samples = _line(40, step=0.1)
    samples[7] = replace_position(samples[7], samples[6])  # A receiver logged faster than it updates.
    kept, why = track.checked(samples)
    assert why == "" and len(kept) == 40


def replace_position(s: Sample, like: Sample) -> Sample:
    return Sample(s.time, like.lat, like.lon)


def test_too_few_fixes():
    kept, why = track.checked(_line(6))
    assert why == "6 good fixes, fewer than 10" and len(kept) == 6


def test_a_hover_is_not_used():
    samples = [Sample(k, LAT + (k % 3) * 3e-6, LON + (k % 2) * 4e-6) for k in range(30)]  # Within a metre.
    assert "within 2 m" in track.checked(samples)[1]
    assert "within 2 m" in track.checked([Sample(k, LAT, LON) for k in range(30)])[1]  # Frozen all along.


# Looking a time up.

def test_at_interpolates_and_stops_at_gaps():
    a = Sample(1.0, 45.0, 10.0, alt=100.0, rel_alt=None, iso=100, yaw=10.0)
    b = Sample(2.0, 45.001, 10.002, alt=110.0, rel_alt=5.0, iso=200, yaw=20.0)
    c = Sample(6.0, 45.002, 10.002, alt=120.0)
    t = Track([c, b, a], "test")
    s = t.at(1.25)
    assert (s.time, s.lat, s.lon, s.alt) == (1.25, pytest.approx(45.00025), pytest.approx(10.0005), 102.5)
    assert (s.iso, s.yaw, s.rel_alt) == (100, 10.0, None)  # From the nearer.
    assert t.at(1.75).iso == 200 and t.at(1.75).rel_alt == 5.0
    assert t.at(0.0).lat == 45.0 and t.at(-0.6) is None
    assert t.at(7.4).lat == 45.002 and t.at(7.6) is None
    assert t.at(3.0) is None  # Four seconds between b and c.
    assert t.at(2.0).lat == 45.001


def test_at_across_the_antimeridian():
    t = Track([Sample(0.0, 0.0, 179.9999), Sample(1.0, 0.0, -179.9999)], "test")
    assert abs(t.at(0.5).lon) == pytest.approx(180.0)


# Data tracks in an MP4, made here box by box.

def _box(kind: bytes, *parts: bytes) -> bytes:
    body = b"".join(parts)
    return struct.pack(">I4s", 8 + len(body), kind) + body


def _mp4(entry: bytes, payloads: list[bytes], per_chunk: int = 1, delta: int = 1000, scale: int = 1000,
         wide: bool = False) -> bytes:
    """An MP4 with one data track whose sample entry is ``entry`` and whose samples are ``payloads``, ``delta`` /
    ``scale`` s each, ``per_chunk`` to a chunk."""
    ftyp = _box(b"ftyp", b"isom", b"\0\0\2\0", b"isommp41")
    chunks = [payloads[i:i + per_chunk] for i in range(0, len(payloads), per_chunk)]

    def moov(offsets: list[int]) -> bytes:
        stsd = _box(b"stsd", b"\0" * 4, struct.pack(">I", 1), _box(entry, b"\0" * 6, struct.pack(">H", 1)))
        stts = _box(b"stts", b"\0" * 4, struct.pack(">III", 1, len(payloads), delta))
        stsc = _box(b"stsc", b"\0" * 4, struct.pack(">I", 1), struct.pack(">III", 1, per_chunk, 1))
        stsz = _box(b"stsz", b"\0" * 4, struct.pack(">II", 0, len(payloads)),
                    struct.pack(f">{len(payloads)}I", *map(len, payloads)))
        co = (_box(b"co64", b"\0" * 4, struct.pack(f">I{len(offsets)}Q", len(offsets), *offsets)) if wide else
              _box(b"stco", b"\0" * 4, struct.pack(f">I{len(offsets)}I", len(offsets), *offsets)))
        mdhd = _box(b"mdhd", b"\0" * 12, struct.pack(">II", scale, delta * len(payloads)), b"\0" * 4)
        hdlr = _box(b"hdlr", b"\0" * 8, b"meta", b"\0" * 12, b"data\0")
        vide = _box(b"trak", _box(b"mdia", _box(b"hdlr", b"\0" * 8, b"vide", b"\0" * 12, b"\0")))  # No tables.
        stbl = _box(b"stbl", stsd, stts, stsc, stsz, co)
        return _box(b"moov", vide, _box(b"trak", _box(b"mdia", mdhd, hdlr, _box(b"minf", stbl))))

    head = len(ftyp) + len(moov([0] * len(chunks))) + 8
    offsets, at = [], head
    for c in chunks:
        offsets.append(at)
        at += sum(map(len, c))
    return ftyp + moov(offsets) + _box(b"mdat", *(p for c in chunks for p in c))


def _klv(key: bytes, letter: bytes, size: int, values: bytes, repeat: int | None = None) -> bytes:
    repeat = len(values) // size if repeat is None else repeat
    return struct.pack(">4scBH", key, letter, size, repeat) + values + b"\0" * (-len(values) % 4)


def _nest(key: bytes, *parts: bytes) -> bytes:
    body = b"".join(parts)
    return struct.pack(">4scBH", key, b"\0", 4, len(body) // 4) + body


def _gps5(second: int, fix: int = 3, precision: int = 150, n: int = 18) -> bytes:
    rows = b"".join(struct.pack(">5i", round((LAT + (second * n + j) * 1e-5) * 1e7), round(LON * 1e7), 123456,
                                5000, 5100) for j in range(n))
    strm = _nest(b"STRM", _klv(b"STMP", b"J", 8, struct.pack(">Q", 10**6 * second)),
                 _klv(b"GPSF", b"L", 4, struct.pack(">I", fix)), _klv(b"GPSP", b"S", 2, struct.pack(">H", precision)),
                 _klv(b"SCAL", b"l", 4, struct.pack(">5i", 10**7, 10**7, 1000, 1000, 100)),
                 _klv(b"ACCL", b"s", 6, struct.pack(">3h", 1, 2, 3)), _klv(b"GPS5", b"l", 20, rows))
    other = _nest(b"STRM", _klv(b"SCAL", b"s", 2, struct.pack(">h", 418)), _klv(b"GYRO", b"s", 6, b"\0" * 12))
    return _nest(b"DEVC", _klv(b"DVID", b"L", 4, struct.pack(">I", 1)), _klv(b"DVNM", b"c", 1, b"HERO7"), other, strm)


def test_gpmf_gps5_spread_over_each_payload(tmp_path):
    video = tmp_path / "GX010001.MP4"
    video.write_bytes(_mp4(b"gpmd", [_gps5(0), _gps5(1, fix=0), _gps5(2, precision=720)]))
    samples, form = track._gpmf(video)
    assert form == "GPS5" and len(samples) == 54
    assert samples[1].time == pytest.approx(1 / 18) and samples[18].time == pytest.approx(1.0)
    assert samples[1].lat == pytest.approx(LAT + 1e-5) and samples[1].lon == pytest.approx(LON)
    assert (samples[0].alt, samples[0].dop, samples[0].fix) == (pytest.approx(123.456), 1.5, True)
    assert not samples[18].fix and samples[40].dop == 7.2
    kept, why = track.checked(samples)
    assert why == "" and len(kept) == 18  # The second payload had no fix, the third a DOP of 7.2.


def test_gpmf_gps9(tmp_path):
    def payload(second: int) -> bytes:
        rows = b"".join(struct.pack(">7i2H", round((LAT + (second * 10 + j) * 1e-5) * 1e7), round(LON * 1e7), 5000,
                                    0, 0, 8000, 1000 * j, 120 + 300 * (j == 4), 3 - 3 * (j == 5)) for j in range(10))
        return _nest(b"DEVC", _nest(b"STRM", _klv(b"TYPE", b"c", 1, b"lllllllSS"),
                                    _klv(b"SCAL", b"l", 4, struct.pack(">9i", 10**7, 10**7, 1000, 1000, 100, 1, 1000,
                                                                      100, 1)),
                                    _klv(b"GPS9", b"?", 32, rows)))
    video = tmp_path / "GX010002.MP4"
    video.write_bytes(_mp4(b"gpmd", [payload(0), payload(1)], per_chunk=2, delta=1001, scale=1000))
    samples, form = track._gpmf(video)
    assert form == "GPS9" and len(samples) == 20
    assert samples[10].time == pytest.approx(1.001) and samples[11].time == pytest.approx(1.1011)
    assert (samples[0].dop, samples[4].dop, samples[5].fix, samples[0].alt) == (1.2, 4.2, False, 5.0)
    assert samples[13].lat == pytest.approx(LAT + 13e-5)


def test_camm_types_5_and_6(tmp_path):
    payloads = []
    for k in range(24):
        if k % 2:  # Gyro readings between the fixes.
            payloads.append(struct.pack("<HH3f", 0, 2, 0.1, 0.2, 0.3))
        elif k < 12:
            payloads.append(struct.pack("<HH3d", 0, 5, LAT + k * 1e-5, LON, 300.0))
        else:
            payloads.append(struct.pack("<HHdi2d7f", 0, 6, 1.7e9, 3 - 3 * (k == 14), LAT + k * 1e-5, LON, 310.0,
                                        9.0 if k == 16 else 2.0, 3.0, 0, 0, 0, 1.0))
    video = tmp_path / "VID_0001.mp4"
    video.write_bytes(_mp4(b"camm", payloads, per_chunk=5, delta=500, wide=True))
    samples, form = track._camm(video)
    assert form == "type 5 and type 6" and len(samples) == 12
    assert [s.time for s in samples[:2]] == [0.0, 1.0] and samples[6].time == 6.0
    assert (samples[1].lat, samples[1].alt, samples[1].dop) == (pytest.approx(LAT + 2e-5), 300.0, None)
    assert (samples[6].alt, samples[6].dop, samples[7].fix, samples[8].dop) == (310.0, 2.0, False, 9.0)
    assert track.read_gpmf(video) == []


def test_read_track_from_the_data_track(tmp_path):
    video = tmp_path / "GX010001.MP4"
    video.write_bytes(_mp4(b"gpmd", [_gps5(k) for k in range(3)]))
    found, why = track.read_track(video)
    assert why == "" and found.source == "the video's GPMF track" and found.form == "GPS5"
    assert found.at(0.5).lat == pytest.approx(LAT + 9e-5)


def test_read_track_from_the_srt_beside(tmp_path):
    video = tmp_path / "DJI_0001.MP4"
    video.write_bytes(b"\0\0\0\x08free" * 8)
    assert track.read_track(video) == (None, "no GPS track")
    cues = [f"[latitude: {LAT + k * 1e-5:.6f}] [longitude: {LON:.6f}] [rel_alt: 10 abs_alt: 90]" for k in range(30)]
    _srt(tmp_path / "DJI_0001.SRT", cues)
    found, why = track.read_track(video)
    assert why == "" and found.source == "DJI_0001.SRT" and len(found.samples) == 30
    _srt(tmp_path / "DJI_0001.SRT", cues[:6])
    assert track.read_track(video) == (None, "DJI_0001.SRT: 6 good fixes, fewer than 10")
    other = _srt(tmp_path / "elsewhere.srt", cues)
    assert track.read_track(video, other)[0].source == "elsewhere.srt"



# The GPS at the end of an .insv file.

_UNIX_1904 = 2082844800  # Seconds from 1904 (mvhd's epoch) to 1970.
_FILMED = 1_700_000_000  # The file's creation time, as seconds since 1970.


def _insv_rows(fixes: list[tuple[float, float, float, bytes]]) -> bytes:
    """53-byte rows (time of day as seconds since 1970, latitude, longitude, A or V); a row of zeros after them."""
    rows = b"".join(track.INSV_FIX.pack(int(t), round(t % 1 * 1000), flag, abs(lat), b"S" if lat < 0 else b"N",
                                        abs(lon), b"W" if lon < 0 else b"E", 5.0, 90.0, 100.0 + k)
                    for k, (t, lat, lon, flag) in enumerate(fixes))
    return rows + b"\0" * track.INSV_FIX.size


def _insv(path: Path, gps: bytes, table: bool) -> Path:
    """A file with a movie header and, at its end, the parts an Insta360 camera writes there: as a table of parts
    (an Antigravity A1) or as a chain, each part followed by its kind and length (older cameras)."""
    from engine.survey import insta360
    mvhd = _box(b"mvhd", b"\0" * 4, struct.pack(">IIII", _FILMED + _UNIX_1904, 0, 1000, 60000), b"\0" * 80)
    movie = _box(b"ftyp", b"isom", b"\0\0\2\0", b"isom") + _box(b"moov", mvhd) + _box(b"mdat", b"\0" * 64)
    about = b"\x12\x0bInsta360 A1"
    if table:
        parts = about + gps
        last = (struct.pack("<BBII", 1, 0, len(about), 0) + struct.pack("<BBII", 7, 0, len(gps), len(about))
                + struct.pack("<BBII", 0, 0, 0, 0))
        body, kind = parts + last, 0
    else:
        last = about
        body, kind = gps + struct.pack("<BBI", 0, 7, len(gps)) + about, 1
    path.write_bytes(movie + body + struct.pack("<BBI32xI4x", 0, kind, len(last), len(body) + 78) + insta360._MAGIC)
    return path


@pytest.mark.parametrize("table", [True, False])
def test_read_track_from_the_end_of_an_insv(tmp_path, table):
    fixes = [(_FILMED + 0.7 + k, -(LAT + k * 1e-4), -LON, b"A") for k in range(12)]
    video = _insv(tmp_path / "VID_A1_1.insv", _insv_rows(fixes), table)
    found, why = track.read_track(video)
    assert why == "" and found.source == "the .insv's own GPS"
    assert [s.time for s in found.samples] == pytest.approx([0.7 + k for k in range(12)])
    assert found.samples[3].lat == pytest.approx(-(LAT + 3e-4)) and found.samples[3].lon == pytest.approx(-LON)
    assert found.samples[3].alt == pytest.approx(103.0)


def test_insv_fixes_without_a_fix_are_dropped(tmp_path):
    fixes = [(_FILMED + k, LAT + k * 1e-4, LON, b"V" if k in (4, 5) else b"A") for k in range(14)]
    video = _insv(tmp_path / "VID_A1_1.insv", _insv_rows(fixes), True)
    assert [s.fix for s in track.read_insv(video)] == [k not in (4, 5) for k in range(14)]
    found, _ = track.read_track(video)
    assert len(found.samples) == 12


def test_an_insv_whose_gps_part_is_empty_has_no_track(tmp_path):
    video = _insv(tmp_path / "VID_A1_1.insv", b"\0" * 53 * 46, True)  # As an A1 writes it without a fix.
    assert track.read_insv(video) == []
    assert track.read_track(video) == (None, "no GPS track")
    assert track.read_track(_insv(tmp_path / "VID_X3_00_1.insv", b"", False)) == (None, "no GPS track")


def test_apart_is_a_straight_line_with_heights_and_nothing_off_the_track():
    t = Track(_line(20, speed=10.0, alt=100.0), "test")
    assert t.apart(2.0, 5.0) == pytest.approx(30.0, rel=1e-3)
    climbing = Track([Sample(s.time, s.lat, s.lon, alt=100.0 + 4.0 * s.time) for s in _line(20, speed=3.0)], "test")
    assert climbing.apart(0.0, 1.0) == pytest.approx(5.0, rel=1e-3)
    assert t.apart(2.0, 40.0) == 0.0  # Beyond the last fix.
