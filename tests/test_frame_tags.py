# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Photos taken from a video say what is known of them: the tags written read back through the same code
that reads a camera's photos, and what a video file says of itself."""
from __future__ import annotations

import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from engine.sfm.correspondences import FULL_FRAME_DIAGONAL, camera_prior
from engine.survey import video360
from engine.survey.frame_tags import Container, Tags, container, segments, tagged
from engine.survey.photos import read_photo

ANDROID = Path(r"D:\Datasets\Videos\video_20261217_163018.mp4")
DRONE = Path(r"D:\Datasets\Videos\DJI_0349.MP4")


def jpeg(width: int = 640, height: int = 360) -> bytes:
    picture = np.random.default_rng(0).integers(0, 256, (height, width, 3), np.uint8)
    return cv2.imencode(".jpg", picture)[1].tobytes()


def write(path: Path, tags: Tags, width: int = 640, height: int = 360) -> Path:
    path.write_bytes(tagged(jpeg(width, height), tags))
    return path


def test_every_tag_reads_back(tmp_path):
    when = datetime(2026, 12, 17, 16, 30, 18, 250000, tzinfo=timezone(timedelta(hours=1)))
    tags = Tags(make="DJI", model="FC3170", when=when, f35=24, focal=4.5, lat=45.123456789, lon=10.987654321,
                alt=123.456, dop=0.8, rel_alt=48.7, yaw=-12.5, pitch=-90.0, roll=0.25, shutter=1 / 640,
                fnumber=2.8, iso=100)
    first = write(tmp_path / "a.jpg", tags)
    later = write(tmp_path / "b.jpg", Tags(when=when + timedelta(milliseconds=40)))
    photo = read_photo(first, tmp_path, need_gps=False)
    assert photo.lat == pytest.approx(45.123456789, abs=1.4e-8)  # A ten-thousandth of a second of arc, halved.
    assert photo.lon == pytest.approx(10.987654321, abs=1.4e-8)  # A ten-thousandth of a second of arc, halved.
    assert photo.alt == pytest.approx(123.456, abs=1e-3)
    assert (photo.rel_alt, photo.yaw, photo.pitch, photo.roll) == (48.7, -12.5, -90.0, 0.25)
    assert photo.camera == ".|DJI FC3170|4.5|640x360"
    assert photo.order < read_photo(later, tmp_path, need_gps=False).order
    assert photo.order - read_photo(later, tmp_path, need_gps=False).order == pytest.approx(-0.04)
    params, prior = camera_prior(first, 640, 360)
    assert prior and params[0] == pytest.approx(24 * np.hypot(640, 360) / FULL_FRAME_DIAGONAL)
    with Image.open(first) as im:
        exif = im.getexif()
        shot, gps = exif.get_ifd(0x8769), exif.get_ifd(0x8825)
    assert exif[274] == 1 and exif[271] == "DJI" and exif[272] == "FC3170"
    assert (shot[36867], shot[37521], shot[36881]) == ("2026:12:17 16:30:18", "250", "+01:00")
    assert float(shot[33434]) == pytest.approx(1 / 640) and float(shot[33437]) == 2.8 and shot[34855] == 100
    assert shot[41989] == 24 and float(shot[37386]) == 4.5 and float(gps[11]) == pytest.approx(0.8)


def test_south_west_and_below_the_sea(tmp_path):
    photo = read_photo(write(tmp_path / "a.jpg", Tags(lat=-33.8568, lon=-151.2153, alt=-12.5)), tmp_path)
    assert (photo.lat, photo.lon, photo.alt) == (pytest.approx(-33.8568), pytest.approx(-151.2153), -12.5)


def test_a_time_without_an_offset_is_written_without_one(tmp_path):
    with Image.open(write(tmp_path / "a.jpg", Tags(when=datetime(2021, 5, 10, 12, 12, 34)))) as im:
        shot = im.getexif().get_ifd(0x8769)
    assert shot[36867] == "2021:05:10 12:12:34" and shot[37521] == "000" and 36881 not in shot


def test_nothing_known_is_only_upright(tmp_path):
    assert b"http://ns.adobe.com/xap/1.0/" not in segments(Tags())
    path = write(tmp_path / "a.jpg", Tags())
    with Image.open(path) as im:
        exif = im.getexif()
        assert dict(exif) == {274: 1} and not exif.get_ifd(0x8769) and not exif.get_ifd(0x8825)
    photo = read_photo(path, tmp_path, need_gps=False)
    assert not photo.located and photo.camera == ".||0.0|640x360" and photo.rel_alt is None
    assert not camera_prior(path, 640, 360)[1]
    assert read_photo(path, tmp_path) is None  # No GPS.


def test_after_the_jfif_header():
    plain = jpeg()
    assert plain[2:4] == b"\xff\xe0"
    data = tagged(plain, Tags(model="x"))
    at = 4 + struct.unpack(">H", plain[4:6])[0]
    assert data[:at] == plain[:at] and data[at:at + 2] == b"\xff\xe1" and data.endswith(plain[at:])
    with pytest.raises(ValueError):
        tagged(b"\x89PNG", Tags())


def test_a_panorama_says_so(tmp_path):
    whole = write(tmp_path / "a.jpg", Tags(panorama=(768, 384)), 768, 384)
    assert read_photo(whole, tmp_path, need_gps=False).panorama
    marked = tmp_path / "b.jpg"
    marked.write_bytes(video360.marked(jpeg(768, 384), 768, 384))
    photo = read_photo(marked, tmp_path, need_gps=False)
    assert photo.panorama and not photo.partial


def box(kind: bytes, *content: bytes) -> bytes:
    body = b"".join(content)
    return struct.pack(">I", len(body) + 8) + kind + body


def text(kind: bytes, value: str) -> bytes:
    data = value.encode()
    return box(kind, struct.pack(">HH", len(data), 0x55C4), data)


def item(kind: bytes, value: str) -> bytes:
    return box(kind, box(b"data", b"\0\0\0\x01\0\0\0\0", value.encode()))


def mvhd(seconds: int, scale: int = 1000, length: int = 5000) -> bytes:
    return box(b"mvhd", b"\0\0\0\0", struct.pack(">IIII", seconds, seconds, scale, length), bytes(80))


def video_track(colour: bytes) -> bytes:
    entry = box(b"hvc1", bytes(78), box(b"hvcC", bytes(23)), colour)
    stsd = box(b"stsd", b"\0\0\0\0\0\0\0\x01", entry)
    return box(b"trak", box(b"mdia", box(b"minf", box(b"stbl", stsd))))


def mp4(path: Path, *moov: bytes) -> Path:
    path.write_bytes(box(b"ftyp", b"isom\0\0\0\0isom") + box(b"mdat", bytes(64)) + box(b"moov", *moov))
    return path


def test_what_a_file_says_of_itself(tmp_path):
    seconds = (datetime(2026, 12, 17, 15, 30, 50, tzinfo=timezone.utc) - datetime(1904, 1, 1, tzinfo=timezone.utc))
    colour = box(b"colr", b"nclx", struct.pack(">HHH", 9, 16, 9), b"\x80")
    path = mp4(tmp_path / "a.mp4", mvhd(int(seconds.total_seconds())), video_track(colour),
               box(b"udta", text(b"\xa9mak", "GoodCam"), text(b"\xa9mod", "Model 7")))
    said = container(path)
    assert (said.make, said.model) == ("GoodCam", "Model 7")
    assert said.created == datetime(2026, 12, 17, 15, 30, 50, tzinfo=timezone.utc) and said.duration == 5.0
    assert (said.primaries, said.transfer, said.matrix, said.full_range) == (9, 16, 9, True)
    tags = said.tags(1.2346)
    assert (tags.make, tags.model) == ("GoodCam", "Model 7")
    assert tags.when == datetime(2026, 12, 17, 15, 30, 51, 235000, tzinfo=timezone.utc)


def test_quicktime_keys_and_their_date(tmp_path):
    keys = [b"com.apple.quicktime.make", b"com.apple.quicktime.model", b"com.apple.quicktime.creationdate"]
    meta = box(b"meta", box(b"hdlr", bytes(8), b"mdta", bytes(12)),  # QuickTime's meta: no version and flags.
               box(b"keys", b"\0\0\0\0", struct.pack(">I", len(keys)), *(box(b"mdta", k) for k in keys)),
               box(b"ilst", item(struct.pack(">I", 1), "Apple"), item(struct.pack(">I", 2), "iPhone 15 Pro"),
                   item(struct.pack(">I", 3), "2026-12-17T16:30:18+0100")))
    colour = box(b"colr", b"nclx", struct.pack(">HHH", 1, 1, 1), b"\0")
    said = container(mp4(tmp_path / "a.mov", mvhd(3_900_000_000), meta, video_track(colour)))
    assert (said.make, said.model) == ("Apple", "iPhone 15 Pro")
    assert said.created == datetime(2026, 12, 17, 16, 30, 18, tzinfo=timezone(timedelta(hours=1)))
    assert (said.primaries, said.transfer, said.matrix, said.full_range) == (1, 1, 1, False)


def test_itunes_items_in_udta(tmp_path):
    meta = box(b"meta", b"\0\0\0\0", box(b"hdlr", bytes(8), b"mdir", bytes(12)),  # ISO's meta: version and flags.
               box(b"ilst", item(b"\xa9mak", "Maker"), item(b"\xa9mod", "Cam"), item(b"\xa9day", "2025-06-01 10:00:00"),
                   item(b"\xa9too", "Lavf")))
    said = container(mp4(tmp_path / "a.mp4", mvhd(0), box(b"udta", meta)))
    assert (said.make, said.model, said.created) == ("Maker", "Cam", datetime(2025, 6, 1, 10))
    assert said.tags(0.5).when == datetime(2025, 6, 1, 10, 0, 0, 500000)  # Naive: no offset is written.


def test_a_file_that_says_nothing(tmp_path):
    assert container(mp4(tmp_path / "a.mp4", mvhd(0))) == Container(duration=5.0)
    (tmp_path / "b.mp4").write_bytes(b"not a video at all")
    assert container(tmp_path / "b.mp4") == Container()
    assert container(tmp_path / "missing.mp4") == Container()
    assert Container().tags(3.0) == Tags()


@pytest.mark.skipif(not ANDROID.is_file(), reason="the Android test video is not on this computer")
def test_an_android_phone_video():
    said = container(ANDROID)
    assert said.model == "vivo X200 Pro mini" and said.make == ""
    assert said.created == datetime(2026, 12, 17, 15, 30, 50, tzinfo=timezone.utc)
    assert said.duration == pytest.approx(31.6154)
    assert (said.primaries, said.transfer, said.matrix, said.full_range) == (1, 1, 1, False)


@pytest.mark.skipif(not DRONE.is_file(), reason="the DJI test video is not on this computer")
def test_a_drone_video():
    said = container(DRONE)
    assert (said.make, said.model) == ("", "")  # Written again by FFmpeg: it says no camera.
    assert said.created == datetime(2021, 5, 10, 12, 12, 34, tzinfo=timezone.utc)
    assert said.duration == pytest.approx(75.509)
