"""A video's own GPS track: where the camera was at each moment of the video.

Three places hold one. A DJI drone writes a subtitle file beside the video (``DJI_0001.SRT``), whose text changed
with almost every body: each cue is read as a list of ``key: value``, ``key value``, ``key(a, b, c)`` and
``F/value`` items, and every quantity is looked up by all the names it has been given (:func:`read_srt`). A GoPro
writes a ``gpmd`` data track (GPMF: ``GPS5`` or ``GPS9``, :func:`read_gpmf`), and Insta360 cameras, some dashcams
and Street View apps a ``camm`` one (types 5 and 6, :func:`read_camm`). Insta360 and Antigravity ``.insv`` files keep
theirs at the end of the file, after the video (:func:`read_insv`): its fixes carry the time of day only, which the
file's creation time (whole seconds, UTC) puts on the video's clock.

Times are seconds on the video's own clock, its first frame at 0. Every track is checked the same way
(:func:`checked`): fixes without a fix, imprecise, at ``0, 0``, repeated by a receiver that lost the signal or
jumping faster than anything a person or a consumer drone carries are dropped, and a track with too few fixes
left, or one that never leaves a spot of 2 m, is not used. Without a usable track the frames carry no GPS and the
model is made in its own units, as for any video."""
from __future__ import annotations

import bisect
import math
import re
import struct
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator

import numpy as np

MAX_DOP = 5.0  # A dilution of precision above this is not a fix to place a model with.
MAX_SPEED = 50.0  # m/s between neighbouring fixes: more than a person or a consumer drone moves.
HOLD = 2.0  # s: the same answer repeated longer than this is a receiver that lost the signal.
FEWEST = 10  # Good fixes a track needs.
STILL = 2.0  # m: a track that never leaves a spot this wide is a hover or a tripod.
REACH = 1.5  # s: how far before the first fix and after the last :meth:`Track.at` still answers.
GAP = 3.0  # s: between fixes further apart than this :meth:`Track.at` does not guess.
_EARTH = 6371008.8  # Mean radius, metres.
_BIGGEST = 64 << 20  # Bytes of one MP4 table or chunk read at most.


@dataclass
class Sample:
    """One fix, at ``time`` seconds on the video's own clock (its first frame at 0)."""
    time: float
    lat: float
    lon: float
    alt: float | None = None  # Above sea level.
    rel_alt: float | None = None  # Above take-off.
    dop: float | None = None
    yaw: float | None = None  # The gimbal's, in degrees, as the source states them.
    pitch: float | None = None
    roll: float | None = None
    iso: float | None = None
    shutter: float | None = None  # Seconds.
    fnumber: float | None = None
    focal35: float | None = None  # 35 mm equivalent, mm.
    fix: bool = True  # False where the source says it had none.


@dataclass
class Track:
    """The checked fixes of a video and where they came from (``source``, in words for the log; ``form``, which
    dialect)."""
    samples: list[Sample]
    source: str
    form: str = ""

    def __post_init__(self) -> None:
        self.samples = sorted(self.samples, key=lambda s: s.time)
        self._times = [s.time for s in self.samples]

    def at(self, t: float) -> Sample | None:
        """Where the camera was at ``t``: latitude, longitude and heights interpolated between the fixes either
        side, the rest from the nearer. None more than ``REACH`` outside the track or between fixes further than
        ``GAP`` apart."""
        times = self._times
        if not times or t < times[0] - REACH or t > times[-1] + REACH:
            return None
        i = bisect.bisect_right(times, t)
        if i == 0:
            return replace(self.samples[0], time=t)
        if i == len(times) or times[i - 1] == t:
            return replace(self.samples[i - 1], time=t)
        a, b = self.samples[i - 1], self.samples[i]
        span = b.time - a.time
        if span > GAP:
            return None
        w = (t - a.time) / span if span > 0 else 0.0
        near = a if w <= 0.5 else b
        east = b.lon - a.lon
        east -= 360.0 if east > 180 else -360.0 if east < -180 else 0.0
        lon = a.lon + w * east
        lon += -360.0 if lon > 180 else 360.0 if lon < -180 else 0.0
        return replace(near, time=t, lat=a.lat + w * (b.lat - a.lat), lon=lon, alt=_mix(a.alt, b.alt, w, near.alt),
                       rel_alt=_mix(a.rel_alt, b.rel_alt, w, near.rel_alt))

    def apart(self, a: float, b: float) -> float:
        """Metres in a straight line from where the camera was at ``a`` seconds to where it was at ``b``, heights
        counted where both have one; 0 where the track does not say. Not along the path: a receiver's jitter
        while standing still does not add up."""
        p, q = self.at(a), self.at(b)
        if p is None or q is None:
            return 0.0
        up = next((y - x for x, y in ((p.rel_alt, q.rel_alt), (p.alt, q.alt)) if x is not None and y is not None), 0.0)
        return math.hypot(_metres(p, q), up)


def _mix(a: float | None, b: float | None, w: float, near: float | None) -> float | None:
    return a + w * (b - a) if a is not None and b is not None else near


# Where a GPS track is found.

def srt_beside(video: Path) -> Path | None:
    """The DJI subtitle file with the video's name beside it (``DJI_0001.SRT`` for ``DJI_0001.MP4``), any case of
    either suffix."""
    video = Path(video)
    try:
        for path in sorted(video.parent.iterdir()):
            if path.stem == video.stem and path.suffix.lower() == ".srt" and path.is_file():
                return path
    except OSError:
        return None
    return None


def read_track(video: Path, srt: Path | None = None) -> tuple[Track | None, str]:
    """The video's checked GPS track, from its own GPMF or CAMM data track, else from ``srt`` or the ``.SRT``
    beside it; (None, why) when there is none to use."""
    video = Path(video)
    why = ""
    sources = [("the video's GPMF track", lambda: _gpmf(video)), ("the video's CAMM track", lambda: _camm(video))]
    if video.suffix.lower() == ".insv":
        sources.append(("the .insv's own GPS", lambda: _insv(video)))
    if (srt := Path(srt) if srt else srt_beside(video)) is not None:
        sources.append((srt.name, lambda: _srt(srt)))
    for source, read in sources:
        raw, form = read()
        if not raw:
            continue
        kept, reason = checked(raw)
        if not reason:
            dropped = f"; {len(raw) - len(kept)} of {len(raw)} fixes dropped" if len(kept) < len(raw) else ""
            return Track(kept, source, form + dropped), ""
        why = why or f"{source}: {reason}"
    return None, why or "no GPS track"


# The checks.

def checked(samples: list[Sample]) -> tuple[list[Sample], str]:
    """The fixes of a track that can be used, and why the track is not to be used at all ("" when it is)."""
    fixes = [s for s in sorted(samples, key=lambda s: s.time)
             if s.fix and (s.dop is None or s.dop <= MAX_DOP) and math.isfinite(s.lat) and math.isfinite(s.lon)
             and abs(s.lat) <= 90 and abs(s.lon) <= 180 and (s.lat, s.lon) != (0.0, 0.0)]
    if _width(fixes) > STILL:
        fixes = _unrepeated(fixes)
    fixes = _unjumped(fixes)
    if len(fixes) < FEWEST:
        return fixes, f"{len(fixes)} good fixes, fewer than {FEWEST}"
    if _width(fixes) <= STILL:
        return fixes, f"all {len(fixes)} good fixes within {STILL:g} m of each other (a hover or a tripod)"
    return fixes, ""


def _unrepeated(fixes: list[Sample]) -> list[Sample]:
    """The first of each run of unchanged positions, where the run lasts longer than ``HOLD``."""
    out: list[Sample] = []
    i = 0
    while i < len(fixes):
        j = i
        while j + 1 < len(fixes) and (fixes[j + 1].lat, fixes[j + 1].lon) == (fixes[i].lat, fixes[i].lon):
            j += 1
        out.extend(fixes[i:j + 1] if fixes[j].time - fixes[i].time <= HOLD else fixes[i:i + 1])
        i = j + 1
    return out


def _unjumped(fixes: list[Sample]) -> list[Sample]:
    """The fixes left after dropping those reached faster than ``MAX_SPEED``. The speed is taken from where the last
    position was first given, as a receiver logged faster than it updates repeats each fix. Starting from one of
    the first few fixes, whichever keeps most, so that a wild first fix does not throw out the rest."""
    best: list[Sample] = []
    for first in range(min(5, len(fixes))):
        kept, seen = [fixes[first]], fixes[first].time
        for s in fixes[first + 1:]:
            last = kept[-1]
            if (s.lat, s.lon) != (last.lat, last.lon):
                if _metres(last, s) > MAX_SPEED * (s.time - seen):
                    continue
                seen = s.time
            kept.append(s)
        if len(kept) > len(best):
            best = kept
        if len(best) >= len(fixes) - first - 1:
            break
    return best


def _metres(a: Sample, b: Sample) -> float:
    p, q = math.radians(a.lat), math.radians(b.lat)
    h = math.sin((q - p) / 2) ** 2 + math.cos(p) * math.cos(q) * math.sin(math.radians(b.lon - a.lon) / 2) ** 2
    return 2 * _EARTH * math.asin(min(1.0, math.sqrt(h)))


def _width(fixes: list[Sample]) -> float:
    """How far apart the two furthest fixes are, in metres (to half a percent: the widest of 32 directions)."""
    if len(fixes) < 2:
        return 0.0
    lat = np.radians([s.lat for s in fixes])
    lon = np.radians([s.lon for s in fixes])
    east = np.angle(np.exp(1j * (lon - lon[0]))) * math.cos(float(lat.mean())) * _EARTH
    north = (lat - lat[0]) * _EARTH
    turn = np.linspace(0.0, math.pi, 32, endpoint=False)
    along = np.outer(east, np.cos(turn)) + np.outer(north, np.sin(turn))
    return float((along.max(axis=0) - along.min(axis=0)).max())


# DJI subtitles.

_RANGE = re.compile(r"(\d+):(\d+):(\d+)(?:[,.](\d+))?\s*-->\s*\d+:\d+:\d+")
_TAG = re.compile(r"<[^>]*>")
_STOP = r"[^\s,;\[\]<]"
_ITEM = re.compile(rf"(?<![A-Za-z0-9_./])(?P<key>[A-Za-z][A-Za-z0-9_.]*)(?:[ \t]*\((?P<args>[^)]*)\)"
                   rf"|[ \t]*:[ \t]*(?:(?![A-Za-z]{_STOP}*:)(?P<value>{_STOP}*))?"
                   rf"|/(?P<slash>{_STOP}*)|[ \t]+(?P<number>[-+\d]{_STOP}*|n/a))?")
_NUMBER = re.compile(r"\s*[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def read_srt(path: Path) -> list[Sample]:
    """The fixes in a DJI ``.SRT``, as written (not checked); none for a file of subtitles only."""
    return _srt(Path(path))[0]


def _srt(path: Path) -> tuple[list[Sample], str]:
    try:
        text = path.read_bytes().decode("utf-8", "replace")
    except OSError:
        return [], ""
    cues: list[tuple[float, str]] = []
    start, lines = None, []
    for line in text.splitlines():
        line = line.lstrip("\ufeff").strip()
        if not line:
            continue
        if line[0].isdigit() and (m := _RANGE.match(line)):
            if start is not None:
                cues.append((start, " ".join(lines)))
            start, lines = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + float(f"0.{m[4] or 0}"), []
        elif start is not None and not line.isdigit():  # Not the next cue's number.
            lines.append(line)
    if start is not None:
        cues.append((start, " ".join(lines)))
    out: list[Sample] = []
    bracketed, kinds, gimbal = [], set(), 0
    for start, cue in cues:
        found = _cue(start, _items(cue))
        if found is not None:
            sample, kind = found
            out.append(sample)
            bracketed.append(kind == "[latitude] [longitude]")
            kinds.add(kind)
            gimbal += sample.yaw is not None or sample.pitch is not None
    if not out:
        return [], ""
    notes = [" or ".join(sorted(kinds))]
    if len(cues) > 1:
        step = (cues[-1][0] - cues[0][0]) / (len(cues) - 1)
        notes.append(f"{len(cues)} cues {step * 1e3:.1f} ms apart" + (", one a frame" if 0 < step < 0.25 else ""))
    if all(bracketed) and _in_radians(out):
        for s in out:
            s.lat, s.lon = math.degrees(s.lat), math.degrees(s.lon)
        notes.append("latitude and longitude were in radians, converted")
    if gimbal:
        notes.append(f"gimbal angles in {gimbal} cues")
    return out, "; ".join(notes)


def _items(cue: str) -> dict[str, tuple[str, list[str]]]:
    """The items of one cue by their lower-case key, the first of each: its value and, for ``key(a, b)``, its
    arguments."""
    out: dict[str, tuple[str, list[str]]] = {}
    for m in _ITEM.finditer(_TAG.sub(" ", cue)):
        key = m["key"].rstrip(".").lower()
        if m["args"] is not None:
            args = [a.strip() for a in m["args"].split(",")]
            out.setdefault(key, (args[0], args))
        elif m["slash"] is not None:
            if key == "f":  # "F/2.8"
                out.setdefault(key, (m["slash"], []))
        elif m["value"] is not None or m["number"] is not None or ":" in m.group(0):
            out.setdefault(key, (m["value"] or m["number"] or "", []))
    return out


def _cue(time: float, items: dict[str, tuple[str, list[str]]]) -> tuple[Sample, str] | None:
    """The fix in one cue and the form it was written in, whichever DJI body wrote it; None without one."""
    def number(*keys: str) -> float | None:
        return next((v for k in keys if k in items and (v := _number(items[k][0])) is not None), None)

    fix, alt = True, None
    lat, lon = number("latitude"), number("longitude", "longtitude")
    if lat is not None and lon is not None:
        kind = "[latitude] [longitude]"
    elif "gps" in items and len(args := items["gps"][1]) >= 2:
        a, b = _number(args[0]), _number(args[1])
        third = args[2] if len(args) > 2 else ""
        if a is None or b is None:
            return None
        if third.endswith("M"):  # A Matrice 300: latitude first, then "0.0M".
            lat, lon, kind = a, b, "GPS(lat, lon, ...M)"
        else:  # Every other GPS(...): longitude first, then satellites or "12.3m".
            lon, lat, kind = a, b, "GPS(lon, lat, satellites)"
            if third.endswith("m"):
                alt = _number(third)
            elif (seen := _number(third)) is not None:
                fix = seen >= 4
        if abs(lat) > 90 >= abs(lon):
            lat, lon = lon, lat
    else:
        return None
    if not (abs(lat) <= 90 and abs(lon) <= 180):
        return None
    sample = Sample(time, lat, lon, fix=fix)
    sample.alt = next((v for v in (number("abs_alt"), number("altitude")) if v is not None), alt)
    sample.rel_alt = number("rel_alt", "barometer", "hb", "h")
    sample.iso = number("iso")
    if (shutter := next((items[k][0] for k in ("shutter", "ss", "tv") if k in items), None)) is not None:
        # "1/100.0" is a fraction of a second; a bare "Shutter:60" or "SS 30.15" its denominator.
        v = _fraction(shutter)
        if v and "/" not in shutter:
            v = 1 / v if v >= 1 else None
        sample.shutter = v if v and v > 0 else None
    hundredths = False
    if (f := next((items[k][0] for k in ("fnum", "f", "ir") if k in items), None)) is not None:
        v = _number(f.lstrip("Ff"))
        hundredths = bool(v and v > 50)  # "fnum: 280" is f/2.8 on 2018 to 2022 bodies.
        sample.fnumber = (v / 100 if hundredths else v) if v and v > 0 else None
    if (v := number("focal_len")) is not None and v > 0:
        sample.focal35 = v / 10 if hundredths else v  # The same bodies give "focal_len: 280" for 28 mm.
    sample.yaw, sample.pitch, sample.roll = number("gb_yaw"), number("gb_pitch"), number("gb_roll")
    if sample.yaw is None and "g.pry" in items and len(pry := items["g.pry"][1]) >= 3:
        sample.pitch, sample.roll, sample.yaw = (_number(v) for v in pry[:3])
    return sample, kind


def _number(text: str | None) -> float | None:
    """The leading number: "200.70m", "0.3M", "2.88m/s"."""
    m = _NUMBER.match(text or "")
    v = float(m[0]) if m else None
    return v if v is not None and math.isfinite(v) else None


def _fraction(text: str) -> float | None:
    """"1/3" or "-1/3"; anything else as a number."""
    if "/" not in text:
        return _number(text)
    a, b = (_number(t) for t in text.split("/", 1))
    return a / b if a is not None and b else None


def _in_radians(samples: list[Sample]) -> bool:
    """One Mavic Air 2 firmware wrote radians under the degree keys: every fix within ±π/2 and ±π, and all within
    0.001 of each other (in degrees, a patch of open sea off West Africa)."""
    real = [s for s in samples if (s.lat, s.lon) != (0.0, 0.0)]
    if not real:
        return False
    lats, lons = [s.lat for s in real], [s.lon for s in real]
    return (max(map(abs, lats)) <= math.pi / 2 and max(map(abs, lons)) <= math.pi
            and max(lats) - min(lats) <= 0.001 and max(lons) - min(lons) <= 0.001)


# Data tracks in the video.

def _payloads(video: Path, entries: tuple[bytes, ...]) -> Iterator[tuple[float, float, bytes]]:
    """(time, duration, bytes) of each sample of the video's first data track whose sample entry (or handler) is
    one of ``entries``, read through its sample tables."""
    from engine.survey.video360 import boxes
    try:
        with Path(video).open("rb") as file:
            size = file.seek(0, 2)
            tracks, track = [], None
            for kind, start, inside, stop in boxes(file, 0, size):
                if kind == b"trak":
                    track = {b"end": stop}
                    tracks.append(track)
                elif track is None or start >= track[b"end"]:
                    track = None
                elif kind == b"stsd":
                    track[b"first"] = inside + 8
                elif start == track.get(b"first"):
                    track.setdefault(b"entry", kind)
                elif kind in (b"hdlr", b"mdhd", b"stts", b"stsc", b"stsz", b"stco", b"co64") and kind not in track \
                        and stop - inside <= _BIGGEST:
                    file.seek(inside)
                    track[kind] = file.read(stop - inside)
            for track in tracks:
                handler = track.get(b"hdlr", b"")[8:12]
                if track.get(b"entry") in entries or handler in entries:
                    yield from _samples(file, track)
                    return
    except (OSError, struct.error, ValueError, IndexError):
        return


def _samples(file, track: dict) -> Iterator[tuple[float, float, bytes]]:
    mdhd = track.get(b"mdhd", b"")
    if len(mdhd) < 20:
        return
    scale = struct.unpack(">I", mdhd[20:24] if mdhd[0] == 1 else mdhd[12:16])[0] or 1
    stsz = track.get(b"stsz", b"")
    same, count = struct.unpack(">II", stsz[4:12])
    sizes = [same] * count if same else list(struct.unpack(f">{count}I", stsz[12:12 + 4 * count]))
    if b"stco" in track:
        n = struct.unpack(">I", track[b"stco"][4:8])[0]
        chunks = struct.unpack(f">{n}I", track[b"stco"][8:8 + 4 * n])
    else:
        n = struct.unpack(">I", track[b"co64"][4:8])[0]
        chunks = struct.unpack(f">{n}Q", track[b"co64"][8:8 + 8 * n])
    stsc = track.get(b"stsc", b"\0" * 8)
    n = struct.unpack(">I", stsc[4:8])[0]
    runs = [struct.unpack(">II", stsc[8 + 12 * i:16 + 12 * i]) for i in range(n)] or [(1, 1)]
    stts = track.get(b"stts", b"\0" * 8)
    n = struct.unpack(">I", stts[4:8])[0]
    times, durations, clock = [], [], 0
    for i in range(n):
        repeat, delta = struct.unpack(">II", stts[8 + 8 * i:16 + 8 * i])
        repeat = min(repeat, len(sizes) - len(times))
        times.extend((clock + delta * j) / scale for j in range(repeat))
        durations.extend([delta / scale] * repeat)
        clock += delta * repeat
    k, run = 0, 0
    for c, offset in enumerate(chunks):
        while run + 1 < len(runs) and runs[run + 1][0] <= c + 1:
            run += 1
        take = sizes[k:k + runs[run][1]]
        if not take or k >= len(times):
            return
        if sum(take) <= _BIGGEST:
            file.seek(offset)
            data, at = file.read(sum(take)), 0
            for n in take:
                if k < len(times):
                    yield times[k], durations[k], data[at:at + n]
                at, k = at + n, k + 1
        else:
            k += len(take)


# GoPro's GPMF.

_GPMF_TYPES = {"b": "b", "B": "B", "s": "h", "S": "H", "l": "i", "L": "I", "f": "f", "d": "d", "j": "q", "J": "Q"}


def read_gpmf(video: Path) -> list[Sample]:
    """The fixes in a GoPro's ``gpmd`` track (``GPS9``, else ``GPS5`` with its ``GPSF`` fix and ``GPSP`` precision), as
    written (not checked). The fixes of one payload are spread evenly over its time."""
    return _gpmf(Path(video))[0]


def _gpmf(video: Path) -> tuple[list[Sample], str]:
    found: dict[str, list[Sample]] = {"GPS9": [], "GPS5": []}
    for time, duration, data in _payloads(video, (b"gpmd",)):
        streams: list[dict] = []
        _klv_walk(data, 0, len(data), streams, None)
        for s in streams:
            rows = _rows(s)
            for j, row in enumerate(rows):
                t = time + duration * j / len(rows)
                if s["key"] == "GPS9" and len(row) >= 9:
                    found["GPS9"].append(Sample(t, row[0], row[1], alt=row[2], dop=row[7], fix=row[8] >= 2))
                elif s["key"] == "GPS5" and len(row) >= 5:
                    dop = s["GPSP"] / 100 if "GPSP" in s else None
                    found["GPS5"].append(Sample(t, row[0], row[1], alt=row[2], dop=dop, fix=s.get("GPSF", 3) >= 2))
    for key, samples in found.items():
        if samples:
            return samples, key
    return [], ""


def _klv_walk(data: bytes, start: int, end: int, streams: list[dict], stream: dict | None, deep: int = 0) -> None:
    """The ``STRM`` of a GPMF payload that hold GPS, with what is needed to read them."""
    while start + 8 <= end:
        key, kind, size, repeat = struct.unpack(">4scBH", data[start:start + 8])
        inside, length = start + 8, size * repeat
        if inside + length > end:
            return
        name = key.decode("latin-1")
        if kind == b"\0":
            if deep < 8:
                if name == "STRM":
                    found: dict = {}
                    _klv_walk(data, inside, inside + length, streams, found, deep + 1)
                    if "key" in found:
                        streams.append(found)
                else:
                    _klv_walk(data, inside, inside + length, streams, stream, deep + 1)
        elif stream is not None:
            value = data[inside:inside + length]
            letter = kind.decode("latin-1")
            if name == "SCAL" and letter in _GPMF_TYPES:
                stream["SCAL"] = [v[0] for v in struct.iter_unpack(">" + _GPMF_TYPES[letter], value)]
            elif name == "TYPE" and letter == "c":
                stream["TYPE"] = value.rstrip(b"\0").decode("latin-1")
            elif name in ("GPSF", "GPSP") and letter in _GPMF_TYPES and length:
                stream[name] = struct.unpack_from(">" + _GPMF_TYPES[letter], value)[0]
            elif name in ("GPS5", "GPS9"):
                stream.update(key=name, letter=letter, size=size, data=value)
        start = inside + (length + 3) // 4 * 4


def _rows(stream: dict) -> list[list[float]]:
    """A stream's GPS readings, each divided by its ``SCAL``."""
    layout = stream.get("TYPE", "") if stream["letter"] == "?" else stream["letter"]
    if not layout or any(c not in _GPMF_TYPES for c in layout):
        return []
    form = ">" + "".join(_GPMF_TYPES[c] for c in layout)
    if stream["letter"] != "?":
        width = struct.calcsize(form)
        if not width or stream["size"] % width:
            return []
        form = ">" + _GPMF_TYPES[layout] * (stream["size"] // width)
    if struct.calcsize(form) != stream["size"]:
        return []
    scal = stream.get("SCAL") or [1]
    rows = []
    for row in struct.iter_unpack(form, stream["data"]):
        div = scal if len(scal) == len(row) else [scal[0]] * len(row)
        rows.append([v / d if d else float(v) for v, d in zip(row, div)])
    return rows


# Google's camera motion metadata.

def read_camm(video: Path) -> list[Sample]:
    """The fixes in a ``camm`` track (types 5 and 6), as written (not checked). Type 6's horizontal accuracy, in
    metres, is kept as its ``dop``."""
    return _camm(Path(video))[0]


def _camm(video: Path) -> tuple[list[Sample], str]:
    out, kinds = [], set()
    for time, _, data in _payloads(video, (b"camm",)):
        if len(data) < 4:
            continue
        kind = struct.unpack_from("<H", data, 2)[0]
        if kind == 5 and len(data) >= 28:
            lat, lon, alt = struct.unpack_from("<3d", data, 4)
            out.append(Sample(time, lat, lon, alt=alt))
        elif kind == 6 and len(data) >= 60:
            _, fix, lat, lon, alt, accuracy = struct.unpack_from("<di2d2f", data, 4)
            out.append(Sample(time, lat, lon, alt=alt, dop=accuracy, fix=fix >= 2))
        else:
            continue
        kinds.add(f"type {kind}")
    return out, " and ".join(sorted(kinds))


INSV_FIX = struct.Struct("<QHcdcdcddd")  # Seconds, milliseconds, A or V, latitude, N or S, longitude, E or W,
# speed, course, altitude.


def read_insv(video: Path) -> list[Sample]:
    """The fixes at the end of an ``.insv`` file, as written (not checked), on the video's clock."""
    return _insv(Path(video))[0]


def _insv(video: Path) -> tuple[list[Sample], str]:
    from engine.survey.frame_tags import container
    from engine.survey.insta360 import record
    try:
        data = record(video, 7)
    except (OSError, struct.error):
        return [], ""
    fixes = []
    for k in range(len(data) // INSV_FIX.size):
        seconds, ms, flag, lat, ns, lon, ew, _, _, alt = INSV_FIX.unpack_from(data, k * INSV_FIX.size)
        if seconds and flag in b"AV":  # Unused rows are zeros.
            lat, lon = abs(lat) * (-1 if ns == b"S" else 1), abs(lon) * (-1 if ew == b"W" else 1)
            fixes.append((seconds + ms / 1000, lat, lon, alt, flag == b"A"))
    if not fixes:
        return [], ""
    created = container(video).created
    if created is None or created.tzinfo is None:
        return [], ""
    start = created.timestamp()
    return [Sample(t - start, lat, lon, alt=alt, fix=fix) for t, lat, lon, alt, fix in fixes], "Insta360 trailer"
