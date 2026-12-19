# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""What a photo taken from a video says of itself: EXIF and XMP, as a camera writes them for a photo.

:class:`Tags` holds what is known of one frame; a tag is written only when its field is set, so nothing is
invented. :func:`tagged` puts the segments into a JPEG, after its JFIF header. :func:`container` reads once per
video what the file says of itself: camera, time and colour, from its MP4 or MOV boxes."""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from typing import Iterator

from engine.survey.video360 import _PICTURES

_EPOCH = datetime(1904, 1, 1, tzinfo=timezone.utc)  # Of mvhd's times.
_EARLIEST = datetime(1971, 1, 1, tzinfo=timezone.utc)  # A creation time before this is a clock never set.
_MOOV_MOST = 256 << 20  # Bytes of a moov box read; a larger one is not looked at.
_UUID_MOST = 1 << 16
_DEEPEST = 16
_OPEN = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"udta", b"ilst"}  # Boxes made of boxes.
_TEXT = {b"\xa9mak": "make", b"\xa9mod": "model", b"\xa9day": "day"}
_KEYS = {"com.apple.quicktime.make": "make", "com.apple.quicktime.model": "model",
         "com.apple.quicktime.creationdate": "date"}
_TAKEN_MODEL = re.compile(rb'"com\.android\.camera\.takenmodel"\s*:\s*"([^"]{1,80})"')


@dataclass
class Tags:
    """What one photo says; every field is optional, and a tag is written only when its field is set. ``when``
    with an offset (aware) also writes OffsetTimeOriginal; without one it is written as it is."""
    make: str = ""
    model: str = ""
    when: datetime | None = None
    f35: float | None = None  # Focal length in 35 mm film (41989).
    focal: float | None = None  # Focal length in mm (37386).
    lat: float | None = None
    lon: float | None = None
    alt: float | None = None
    dop: float | None = None
    rel_alt: float | None = None  # Height above take-off, gimbal angles: DJI's XMP.
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    shutter: float | None = None  # Seconds.
    fnumber: float | None = None
    iso: float | None = None
    panorama: tuple[int, int] | None = None  # A whole 360° panorama of so many pixels (GPano).


def _rational(value: float, most: int):
    """An EXIF rational as Pillow writes it."""
    from PIL.TiffImagePlugin import IFDRational
    f = Fraction(value).limit_denominator(most)
    return IFDRational(f.numerator, f.denominator)


def _dms(degrees: float) -> tuple:
    """Degrees as EXIF's degrees, minutes and seconds (to a ten-thousandth of a second, about 3 mm)."""
    tenths = round(abs(degrees) * 36000000)
    minutes, seconds = divmod(tenths, 600000)
    return _rational(minutes // 60, 1), _rational(minutes % 60, 1), _rational(seconds / 10000, 10000)


def _number(value: float) -> str:
    """A number as XMP's attributes hold it: plain decimals, a sign always."""
    return f"{value:+.6f}".rstrip("0").rstrip(".")


def _exif(tags: Tags) -> bytes:
    from PIL import Image
    exif = Image.Exif()
    exif[274] = 1  # The pixels are upright already.
    if tags.make:
        exif[271] = tags.make
    if tags.model:
        exif[272] = tags.model
    shot = {}
    if tags.when is not None:
        shot[36867] = tags.when.strftime("%Y:%m:%d %H:%M:%S")
        shot[37521] = f"{tags.when.microsecond // 1000:03d}"
        if tags.when.utcoffset() is not None:
            zone = tags.when.strftime("%z")
            shot[36881] = f"{zone[:3]}:{zone[3:5]}"
    if tags.shutter:
        shot[33434] = _rational(tags.shutter, 1000000)
    if tags.fnumber:
        shot[33437] = _rational(tags.fnumber, 100)
    if tags.iso:
        shot[34855] = int(round(tags.iso))
    if tags.focal:
        shot[37386] = _rational(tags.focal, 1000)
    if tags.f35:
        shot[41989] = int(round(tags.f35))
    if shot:
        exif.get_ifd(0x8769).update(shot)
    if tags.lat is not None and tags.lon is not None:
        gps = exif.get_ifd(0x8825)
        gps[0] = b"\x02\x03\x00\x00"
        gps[1], gps[2] = ("N" if tags.lat >= 0 else "S"), _dms(tags.lat)
        gps[3], gps[4] = ("E" if tags.lon >= 0 else "W"), _dms(tags.lon)
        if tags.alt is not None:
            gps[5], gps[6] = (b"\x01" if tags.alt < 0 else b"\x00"), _rational(abs(tags.alt), 1000)
        if tags.dop is not None:
            gps[11] = _rational(tags.dop, 1000)
    data = exif.tobytes()  # Starts with "Exif\0\0".
    return b"\xff\xe1" + struct.pack(">H", len(data) + 2) + data


def _xmp(tags: Tags) -> bytes:
    """The XMP segment of DJI's gimbal and height, and GPano; b"" when there is nothing to say."""
    names, said = [], ""
    dji = {"RelativeAltitude": tags.rel_alt, "GimbalYawDegree": tags.yaw, "GimbalPitchDegree": tags.pitch,
           "GimbalRollDegree": tags.roll}
    if any(v is not None for v in dji.values()):
        names.append(' xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/"')
        said += "".join(f' drone-dji:{k}="{_number(v)}"' for k, v in dji.items() if v is not None)
    if tags.panorama is not None:
        width, height = tags.panorama
        names.append(' xmlns:GPano="http://ns.google.com/photos/1.0/panorama/"')
        said += ' GPano:ProjectionType="equirectangular"' + "".join(f' GPano:{name}="{value}"' for name, value in (
            ("FullPanoWidthPixels", width), ("FullPanoHeightPixels", height), ("CroppedAreaImageWidthPixels", width),
            ("CroppedAreaImageHeightPixels", height), ("CroppedAreaLeftPixels", 0), ("CroppedAreaTopPixels", 0)))
    if not said:
        return b""
    xmp = ('http://ns.adobe.com/xap/1.0/\0<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf='
           f'"http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about=""{"".join(names)}'
           f'{said}/></rdf:RDF></x:xmpmeta>').encode()
    return b"\xff\xe1" + struct.pack(">H", len(xmp) + 2) + xmp


def segments(tags: Tags) -> bytes:
    """The APP1 segments of ``tags``: EXIF (Orientation 1 always), then XMP when there is any."""
    return _exif(tags) + _xmp(tags)


def tagged(jpeg: bytes, tags: Tags) -> bytes:
    """The JPEG with the segments of ``tags``, after the start of the picture and its JFIF header (which has to
    be first)."""
    if jpeg[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    at = 2
    if jpeg[2:4] == b"\xff\xe0":
        at = 4 + struct.unpack(">H", jpeg[4:6])[0]
    return jpeg[:at] + segments(tags) + jpeg[at:]


@dataclass
class Container:
    """What a video file says of itself. ``created``: when it was filmed, from the file's own clock: mvhd's
    time is in UTC; a text date keeps its offset, and one without an offset stays naive. ``duration``: mvhd's,
    in seconds. ``primaries``, ``transfer``, ``matrix``, ``full_range``: the colour of the first video
    sample entry (its ``colr`` box)."""
    make: str = ""
    model: str = ""
    created: datetime | None = None
    duration: float | None = None
    primaries: int | None = None
    transfer: int | None = None
    matrix: int | None = None
    full_range: bool | None = None

    def tags(self, at: float) -> Tags:
        """The tags of the frame ``at`` seconds into the video: its camera, and its time to the millisecond."""
        when = self.created + timedelta(milliseconds=round(at * 1000)) if self.created is not None else None
        return Tags(make=self.make, model=self.model, when=when)


def _walk(data: bytes, start: int, end: int, path: tuple = (), deep: int = 0) -> Iterator[tuple[tuple, int, int]]:
    """(the kinds from moov down to the box, where its content starts, its end) of the boxes in ``data``, also
    from inside those that hold boxes."""
    while start + 8 <= end:
        size, kind = struct.unpack_from(">I4s", data, start)
        inside = start + 8
        if size == 1 and start + 16 <= end:
            size, inside = struct.unpack_from(">Q", data, start + 8)[0], start + 16
        stop = start + size if size else end
        if stop < inside or stop > end:
            return
        here = path + (kind,)
        yield here, inside, stop
        skip = None
        if kind in _OPEN or (path and path[-1] == b"ilst"):  # An item of ilst holds its data boxes.
            skip = 0
        elif kind == b"meta":  # ISO's has a version and flags, QuickTime's does not.
            skip = 4 if data[inside:inside + 4] == b"\0\0\0\0" else 0
        elif kind == b"stsd":
            skip = 8
        elif kind in _PICTURES and path and path[-1] == b"stsd":
            skip = 78
        if skip is not None and deep < _DEEPEST:
            yield from _walk(data, inside + skip, stop, here, deep + 1)
        start = stop


def _text(data: bytes) -> str:
    return data.split(b"\0")[0].decode("utf-8", "replace").strip()


def _date(text: str) -> datetime | None:
    """A date as a file writes it: ISO 8601, with or without an offset; None for anything else."""
    text = text.strip().replace("Z", "+00:00")
    if len(text) < 16:  # A year alone, or a day without its time, is no moment.
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _read_moov(data: bytes) -> Container:
    found: dict[str, str] = {}
    keys: list[str] = []
    out = Container()
    entry = None
    for path, inside, stop in _walk(data, 0, len(data)):
        kind, body = path[-1], data[inside:stop]
        if path == (b"moov", b"mvhd") and len(body) >= 20:
            if body[0] == 1 and len(body) >= 32:
                created, scale, length = struct.unpack_from(">QII", body, 4)[0], *struct.unpack_from(">IQ", body, 20)
            else:
                created, _, scale, length = struct.unpack_from(">IIII", body, 4)
            if created and _EPOCH + timedelta(seconds=created) >= _EARLIEST:
                out.created = _EPOCH + timedelta(seconds=created)
            if scale:
                out.duration = length / scale
        elif path[:2] == (b"moov", b"udta") and len(path) == 3 and kind in _TEXT and len(body) > 4:
            size = struct.unpack_from(">H", body)[0]  # QuickTime's text: its length, its language, the text.
            found.setdefault(_TEXT[kind], _text(body[4:4 + size] if 0 < size <= len(body) - 4 else body[4:]))
        elif kind == b"keys" and path[-2:-1] == (b"meta",) and len(body) >= 8:
            at, count = 8, struct.unpack_from(">I", body, 4)[0]
            for _ in range(count):
                if at + 8 > len(body):
                    break
                size = struct.unpack_from(">I", body, at)[0]
                if size < 8:
                    break
                keys.append(body[at + 8:at + size].decode("utf-8", "replace"))
                at += size
        elif kind == b"data" and len(path) >= 3 and path[-3] == b"ilst" and len(body) > 8:
            item = path[-2]
            if body[:4] != b"\0\0\0\x01":  # Not UTF-8 text.
                continue
            value = _text(body[8:])
            if item in _TEXT:
                found.setdefault(_TEXT[item], value)
            else:
                index = struct.unpack(">I", item)[0]
                if 1 <= index <= len(keys) and keys[index - 1] in _KEYS:
                    found.setdefault(_KEYS[keys[index - 1]], value)
        elif kind in _PICTURES and path[-2:-1] == (b"stsd",) and entry is None:
            entry = (inside + 78, stop)
    if entry is not None:
        for path, inside, stop in _walk(data, *entry):
            body = data[inside:stop]
            if len(path) == 1 and path[0] == b"colr" and body[:4] in (b"nclx", b"nclc") and len(body) >= 10:
                out.primaries, out.transfer, out.matrix = struct.unpack_from(">HHH", body, 4)
                if body[:4] == b"nclx" and len(body) >= 11:
                    out.full_range = bool(body[10] & 0x80)
                break
    out.make, out.model = found.get("make", ""), found.get("model", "")
    for key in ("date", "day"):  # The camera's own date, with its offset, is better than mvhd's.
        when = _date(found.get(key, ""))
        if when is not None:
            out.created = when
            break
    return out


def container(path: Path) -> Container:
    """What the video at ``path`` says of itself; an empty Container when it says nothing or cannot be read."""
    out, extra = Container(), b""
    try:
        with Path(path).open("rb") as file:
            file.seek(0, 2)
            end, start = file.tell(), 0
            while start + 8 <= end:
                file.seek(start)
                head = file.read(16)
                if len(head) < 8:
                    break
                size, kind = struct.unpack(">I4s", head[:8])
                inside = start + 8
                if size == 1 and len(head) == 16:
                    size, inside = struct.unpack(">Q", head[8:])[0], start + 16
                stop = start + size if size else end
                if stop < inside or stop > end:
                    break
                if kind in (b"moov", b"uuid") and stop - start <= (_MOOV_MOST if kind == b"moov" else _UUID_MOST):
                    file.seek(start)
                    data = file.read(stop - start)
                    if kind == b"moov":
                        out = _read_moov(data)
                    else:
                        extra += data
                start = stop
    except (OSError, struct.error):
        return Container()
    if not out.model and (m := _TAKEN_MODEL.search(extra)):  # Some Android phones say it there, and only there.
        out.model = m[1].decode("utf-8", "replace").strip()
    return out
