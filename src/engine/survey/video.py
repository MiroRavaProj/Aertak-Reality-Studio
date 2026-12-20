"""Photos from a video: the sharpest frame of every short stretch of it.

How long a stretch is follows the camera (``AUTO``): someone walking through a room turns so fast that two
photos a second no longer overlap enough to be aligned, while for a drone more would only cost time. So
``MOST`` photos a second are taken first, and of those the sharpest each time the picture has moved on by
``SHIFT``, at least ``LEAST`` a second. A rate given by the user is kept to evenly.

Run as ``python -m engine.survey.video VIDEO FOLDER RATE``: its own process, and in it one process per
part of the video, as decoding is what takes the time. While the sharpness changes (a video from the
hand) every frame is looked at; while it does not (a steady drone) most are passed over, as every look at
a 4K frame costs as much as decoding it. Frames are judged on the brightness the decoder gives, and a frame
larger than 1080p is decoded by the graphics card when it is asked for (:mod:`engine.survey.frames`).

Each part decides which photos to keep while it reads (:class:`engine.survey.choice.Walk`) and writes only
those: it holds the frames of one window, not a file for every candidate. It starts reading a little before
its part, to fall into step with the part before; the whole video's choice is then made again from what the
parts measured, and the few photos a part could not know are put right, so the parts make the same photos as
one pass would. The stretches are measured on the video's own clock.

Photos may be left out for blur (:mod:`engine.survey.blur`) and as repeats of the last one where the camera
stands still (:func:`engine.survey.choice.frame_hash`); both are off unless asked for.

Only a part of the video may be used, from ``start`` to ``end`` seconds; and instead of a rate the photos may be one
every ``every`` frames, the sharpest of each run of that many, which with 1 is every frame.

A 360° video (:mod:`engine.survey.video360`, and :mod:`engine.survey.insta360` for a camera's own files) gives
panoramas, and other rules hold: one sees all around, so turning asks for no more photos, and standing still for hardly
any. Of at most ``MOST_360`` a second the sharpest is taken each time the camera has travelled far enough that the
things around it moved by ``SHIFT_360``.

The photos are called ``frame_<n>.jpg``, not ``<clip>_frame_<n>.jpg``: those the alignment thins out
(``video_stride``), and these are chosen already. Each carries what is known of it (:mod:`engine.survey.frame_tags`):
the camera and the time the file states, and its place on the video's own GPS track (:mod:`engine.survey.track`), a
DJI drone's ``.SRT`` beside it, a GoPro's GPMF or a CAMM track, when there is a track that can be trusted. Without one
the photos have no GPS, and the model no scale or place."""
from __future__ import annotations

import dataclasses
import math
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from engine.processes import kill_tree
from engine.survey import frame_tags, gopro360, insta360, video360
from engine.survey.choice import Candidate, Flat, Seen, Walk, frame_hash

VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mts", ".m2ts", ".3gp", ".wmv", insta360.SUFFIX,
                  ".lrv", ".360", ".osv")
EXPORT_FIRST = {  # Only taken to say what to do instead.
    ".lrv": "is only the small preview of a recording: add the recording itself",
    ".osv": "is a DJI camera's own 360° file, which Aertak cannot read: export it as a 360° video (twice as wide as "
            "high) with DJI Studio, and add that"}
AUTO = 0.0  # The rate that follows the camera.
SPACINGS = ("slide", "view")  # Following the camera: how far the picture slid, or what each photo adds.
LEAST, MOST = 1.5, 8.0  # Photos per second it stays between; a steady video gives about 2.
SHIFT = 0.1  # Of the picture's longest side, from one photo to the next. At 0.15 a walk through a room came apart.
SHIFT_VIEW = 0.2  # Spaced by what each photo adds: the part of the view that is new, and twice the depth seen.
LEAST_360, MOST_360 = 0.25, 4.0
SHIFT_360 = math.radians(4.0)  # What the things around move by, from one panorama to the next.
SMALL_PX = 320  # The size the movement is measured at.
GRID = 24  # Points a side tracked for what the next photo adds: spread over the picture, not on its corners.
MIN_RATE, MAX_RATE = 0.1, 30.0
LOOK_PX = 1600  # Sharpness is judged at the size the model trains on.
JPEG_QUALITY = 95
BYTES_PER_PIXEL = 0.6  # Of such a JPEG, on the safe side.
PROCESS_BYTES_PER_PIXEL = 150  # Of a frame, for each process: about 1.2 GB at 4K.
STEADY, LOOKS, SKIP = 0.02, 3, 3  # So many looks in a row within this part of each other: pass over so many frames.
MOST_WORKERS = 8
HARDWARE_PIXELS = 1920 * 1088  # Larger frames go to the graphics card when it is asked for: smaller ones are as fast without.
HARDWARE_WORKERS = 4  # Its decoder is one engine: more processes only wait for it (4K HEVC on an RTX 4090).
HOLD = 8  # Frames a part holds before it lets go of those that cannot be chosen.
LENS_LOOKS = 32  # Frames, spread over the video, that say what its lens alone leaves on an edge.
MAX_BLUR, MAX_REPEAT = 100.0, 32  # The most the rules accept: pixels of blur, bits of 64.
STUDIO_BLUR, STUDIO_REPEAT = 8.0, 6  # What Studio's boxes ask for; the command line and the API ask for none.
BOUND = 4.0  # With a number of photos asked for, the longest gap is so many times the even one.
PLAN_STEPS = 40  # Of the bisection that finds the spacing that gives so many photos.
JUMP = 4.0  # Seconds: writing chosen photos, the reader jumps ahead rather than reads on when the next is further.
METRES = 20.0  # With a GPS track, the widest gap between photos: high up at speed the picture hardly moves (#125).


@dataclass(frozen=True)
class Video:
    seconds: float  # 0 when the file does not say.
    fps: float
    width: int
    height: int
    panorama: bool = False  # Its photos are 360° panoramas of this size.

    @property
    def most(self) -> float:
        return MOST_360 if self.panorama else MOST

    def photos(self, rate: float) -> int:
        """About how many photos it gives at so many per second."""
        return max(1, math.ceil(self.seconds * rate - 1e-6))

    def length(self, start: float = 0.0, end: float = 0.0) -> float:
        """Seconds from ``start`` to ``end`` (0: the end of the video)."""
        end = min(end, self.seconds) if end and self.seconds else end or self.seconds
        return max(0.0, end - start)

    def stretches(self, rate: float, start: float = 0.0, end: float = 0.0) -> tuple[int, int]:
        """The first stretch of ``1 / rate`` seconds from ``start`` on, and the one after the last before ``end``."""
        first = int(start * rate + 1e-6)
        return first, max(first + 1, math.ceil((start + self.length(start, end)) * rate - 1e-6))

    def taken(self, every: int, start: float = 0.0, end: float = 0.0) -> int:
        """How many photos from ``start`` to ``end``, one every ``every`` frames."""
        first, last = self.stretches(self.fps / every, start, end)
        return last - first


def check_rate(rate: float, every: int = 0, start: float = 0.0, end: float = 0.0, blur: float = 0.0,
               repeat: int = 0, photos: int = 0) -> None:
    if rate != AUTO and not MIN_RATE <= rate <= MAX_RATE:
        raise ValueError(f"photos per second of video: from {MIN_RATE:g} to {MAX_RATE:g}, or 0 to follow the camera")
    if every < 0:
        raise ValueError("one photo every so many frames of video: 1 for all, or 0 to not")
    if start < 0 or end < 0 or (end and end <= start):
        raise ValueError("the part of the video: its end must come after its start (0: the end of the video)")
    if not 0 <= blur <= MAX_BLUR:
        raise ValueError(f"pixels of blur a photo from a video may have: from 0 (any) to {MAX_BLUR:g}")
    if not 0 <= repeat <= MAX_REPEAT:
        raise ValueError(f"bits a photo from a video must differ by from the one before: from 0 (off) to {MAX_REPEAT}")
    if photos < 0 or (photos and (rate != AUTO or every)):
        raise ValueError("about so many photos of video: only following the camera, not with a rate or every so many "
                         "frames")


def check_colour(colour: str) -> None:
    from engine.survey.colour import CHOICES
    if colour and colour not in CHOICES:
        raise ValueError(f"the colour of a video: one of {', '.join(CHOICES)}, or none for what the file says")


def is_video(path: Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_SUFFIXES and Path(path).is_file()


def recordings(paths: list[Path]) -> list[Path]:
    """The files without those that hold the second lens of a 360° recording whose first is there."""
    return list(dict.fromkeys(insta360.main_file(p) for p in paths))


def list_videos(root: Path) -> list[Path]:
    """Every video below ``root``, or ``root`` itself."""
    root = Path(root)
    if is_video(root):
        return recordings([root])
    out = []
    for folder, folders, names in os.walk(root):
        folders[:] = [f for f in folders if f != "_survey"]
        out += [Path(folder, n) for n in names if Path(n).suffix.lower() in VIDEO_SUFFIXES
                and not n.startswith("._") and Path(n).suffix.lower() != ".lrv" and not insta360.is_preview(n)]
    return recordings(sorted(out))


def _open(path: Path, threads: int = 0):
    import cv2
    if Path(path).suffix.lower() == insta360.SUFFIX:
        return insta360.Two(path, threads)
    return cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, threads] if threads else [])


def probe(path: Path) -> Video:
    """ValueError when it is not a video that can be read."""
    import cv2
    path = Path(path)
    if advice := EXPORT_FIRST.get(".lrv" if insta360.is_preview(path) else path.suffix.lower()):
        raise ValueError(f"{path.name} {advice}")
    if path.suffix.lower() == gopro360.SUFFIX:
        return _gopro(path)[0]
    video = _open(path)
    try:
        if not video.isOpened() or not video.grab():
            raise ValueError(f"{path.name} cannot be read as a video")
        fps, frames = video.get(cv2.CAP_PROP_FPS), video.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = fps if math.isfinite(fps) and 0 < fps <= 1000 else 30.0
        wide, high = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if isinstance(video, insta360.Two):
            insta360.check(path)
            panorama = True
        else:
            panorama = video360.is_360(path, video, wide, high, frames)
        return Video(max(0.0, frames / fps) if math.isfinite(frames) else 0.0, fps, wide, high, panorama)
    finally:
        video.release()


def _gopro(path: Path) -> tuple[Video, object]:
    """A GoPro's own 360° file, its faces checked: the video, and what makes its panoramas."""
    gopro360.check(path)
    reader = gopro360.Frames(path, 1, False)
    try:
        stream = reader.streams[0]
        fps = float(stream.average_rate or stream.guessed_rate or 30)
        whole = gopro360.Pictures(gopro360.layout(*reader.size))
        return Video(reader.length(), fps, whole.width, whole.width // 2, True), whole
    finally:
        reader.close()


def _look(grey):
    """A grey frame at the size it is judged at."""
    import cv2
    scale = LOOK_PX / max(grey.shape)
    if scale < 1.0:
        grey = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return grey


def sharpness(grey) -> float:
    """How much fine detail a picture shows; only to compare pictures of the same thing."""
    return _detail(_look(grey))


def _detail(grey) -> float:
    """The variance of the Laplacian of a grey picture as it is."""
    import cv2
    _, spread = cv2.meanStdDev(cv2.Laplacian(grey, cv2.CV_16S))  # Of 8 bits it fits in 16, and is summed in 64.
    return float(spread[0, 0]) ** 2


def _frames(path: Path, start: float, threads: int):
    """The open video and the time of each frame from ``start`` on, with OpenCV; the caller retrieves what it
    wants. The photos are read with :func:`engine.survey.frames.open_frames`."""
    from engine.survey.frames import Captured
    reader = Captured(path, threads)
    try:
        for frame in reader.read(start):
            yield reader.video, frame.time
    finally:
        reader.close()


def _small(picture):
    """The small grey copy of a frame, in colour or grey, that the movement is measured on."""
    import cv2
    scale = SMALL_PX / max(picture.shape[:2])
    shrunk = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return shrunk if shrunk.ndim == 2 else cv2.cvtColor(shrunk, cv2.COLOR_BGR2GRAY)


@dataclass(frozen=True)
class Rules:
    """How a video's candidates become photos. ``auto``: following the camera, else each is one; ``blur``: pixels of
    blur a photo may have (0: any), against ``lens``; ``repeat``: bits a photo must differ by from the last (0: off)."""

    auto: bool = True
    blur: float = 0.0
    lens: float = math.nan
    repeat: int = 0
    shift: float = SHIFT
    rate: float = LEAST
    view: bool = False  # Space a flat video's photos by what each adds (:class:`engine.survey.choice.Seen`).
    metres: float = 0.0  # Following the camera along a GPS track: a photo at least every so many metres (0: off).

    @property
    def stateless(self) -> bool:
        """Whether each candidate is decided on its own: then parts need no run-up."""
        return not self.auto and not self.blur and not self.repeat


@dataclass
class _Job:
    path: str
    folder: str
    rate: float  # Stretches per second, or ``fps / every``.
    fps: float
    first: int  # The stretches this part writes the photos of: from ``first``,
    last: int | None  # up to ``last`` (None: to the end),
    lead: int  # after reading so many before ``first`` to fall into step.
    threads: int
    whole: object  # What makes panoramas of a 360° video's frames, or None.
    every: int
    rules: Rules
    hardware: bool = True
    progress: str = ""  # A file with a counter for each part,
    slot: int = 0  # and this part's.
    measure: bool = False  # Measure each candidate's edge width, even with no blur limit.
    write: bool = True  # Write the photos chosen; else only measure the candidates, for a plan.
    only: tuple = ()  # Write the sharpest frame of each of these stretches, and nothing else (:func:`_chosen`).
    said: object = None  # What the photos carry (:class:`Said`).


def _write(job: _Job, folder: Path, c: Candidate, sampling: int) -> str:
    import cv2
    said = job.said or Said()
    picture = said.picture(c.frame)
    photo = getattr(job.whole, "written", job.whole.photo)(picture) if job.whole else picture
    panorama = job.whole and not isinstance(job.whole, insta360.Lenses)  # A rig frame is no panorama yet.
    how = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    if sampling != cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420:
        how += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, sampling]
    done, data = cv2.imencode(".jpg", photo, how)
    if not done:
        raise OSError("a frame could not be saved")
    data = data.tobytes()
    data = frame_tags.tagged(data, said.tags(c.time, (photo.shape[1], photo.shape[0]) if panorama else None))
    target = folder / _name(c.time, job.fps)
    part = target.with_suffix(".part")
    part.write_bytes(data)
    part.replace(target)
    return target.name


@dataclass
class Said:
    """What the photos of a video carry: what the file says of itself (:class:`engine.survey.frame_tags.Container`)
    and its GPS track (:class:`engine.survey.track.Track`), each None when there is none; and the colour curve they
    are turned to BT.709 from (:mod:`engine.survey.colour`), ``video_range`` when the file does not say it is full."""

    container: object = None
    track: object = None
    colour: str = "as-is"
    video_range: bool = True
    _conversion: object = dataclasses.field(default=None, repr=False)

    def picture(self, frame):
        """The colour of a frame to write: as it is, or turned to BT.709, from 10 bits where the video has them. The
        sharpness, blur, repeats and movement are judged before, on the brightness as it is: a curve that only rises
        does not change which frame is sharper or which two look alike."""
        if self.colour == "as-is":
            return frame.colour()
        if self._conversion is None:
            from engine.survey.colour import Conversion
            self._conversion = Conversion(self.colour, self.video_range)
        return self._conversion.apply(frame.deep())

    def tags(self, at: float, panorama: tuple[int, int] | None = None):
        """The tags of the photo ``at`` seconds into the video. A gimbal's angles and a focal length are not written:
        no source of them has been checked on a real video yet (#95). Without a height above the sea, the height above
        the take-off stands in for it."""
        tags = self.container.tags(at) if self.container else frame_tags.Tags()
        tags.panorama = panorama
        fix = self.track.at(at) if self.track else None
        if fix is not None:
            tags.lat, tags.lon, tags.dop, tags.rel_alt = fix.lat, fix.lon, fix.dop, fix.rel_alt
            tags.alt = fix.alt if fix.alt is not None else fix.rel_alt
            tags.iso, tags.shutter, tags.fnumber = fix.iso, fix.shutter, fix.fnumber
        return tags


def said_of(path: Path, colour: str = "") -> tuple[Said, str]:
    """What the photos of the video at ``path`` carry, and where their GPS comes from, or why they have none.
    ``colour``: the video's curve, or "" for what the file says (HLG and PQ are said; log curves seldom are)."""
    from engine.survey import colour as curves
    from engine.survey.track import read_track
    found, why = read_track(path)
    source = (f"GPS from {found.source}" + (f" ({found.form})" if found.form else "")) if found else f"no GPS: {why}"
    box = frame_tags.container(path)
    chosen = colour or curves.from_label(box.transfer, box.primaries)
    if chosen != "as-is":
        source += f"; colour from {curves.CHOICES[chosen]}" + ("" if colour else ", as the file says")
    return Said(box, found, chosen, not box.full_range), source


def _name(time: float, fps: float) -> str:
    return f"frame_{round(time * fps):06d}.jpg"


def _part(job: _Job) -> dict:
    """Read from the ``lead`` stretches before ``first`` up to ``last``, keep the sharpest frame of each, choose as
    :class:`engine.survey.choice.Walk` does and write the photos chosen from ``first`` on. Returns what the whole
    video's choice needs of each candidate from ``first`` on: time, sharpness, edge width, hash and movement."""
    import cv2

    from engine.survey.blur import edge_width
    from engine.survey.frames import open_frames
    cv2.setNumThreads(max(1, job.threads))  # Shrinking a 4K frame to judge it takes longest; the decoder waits anyway.
    rules, folder, whole = job.rules, Path(job.folder), job.whole
    flat = whole is None
    moves = (Seen() if rules.view else Flat()) if flat else video360.Travel()
    walks = _Walks(rules, moves.far, max(1, job.lead - 1), job.said.track if job.said else None)
    begin = max(0, job.first - job.lead)
    own: list[tuple] = []  # (stretch, time, score, width, hash, move or turn, small copy)
    written: list[str] = []
    lost: list[int] = []  # Chosen photos of this part whose frame was let go: the whole video's choice writes them.
    measure = job.measure or rules.blur > 0
    counter = open(job.progress, "r+b") if job.progress else None

    def told(done: int) -> None:
        if counter:
            counter.seek(4 * job.slot)
            counter.write(done.to_bytes(4, "little"))
            counter.flush()

    began = time.perf_counter()
    reader = open_frames(Path(job.path), job.threads, job.hardware)
    now, best, held, when, look, done = begin, -1.0, None, 0.0, None, 0
    before, same, skip = 0.0, 1, 0

    def decided(photos: list[Candidate]) -> None:
        for c in photos:
            if c.stretch >= job.first and job.write and _name(c.time, job.fps) not in written:
                if c.frame is not None:
                    written.append(_write(job, folder, c, reader.sampling))
                else:
                    lost.append(c.stretch)
        waiting = walks.waiting()
        for k in holding[:]:
            if k not in waiting:
                walks.all[k].frame = None
                holding.remove(k)
        if len(holding) > HOLD and len(walks.walks) == 1:
            _let_go(walks.walks[0][1], walks.walks[0][0], holding)

    holding: list[int] = []

    def candidate() -> None:
        nonlocal done
        if held is None:
            return
        grey = held.luma()
        small = _small(grey) if flat else (video360.small(grey) if isinstance(whole, video360.Panoramas)
                                            else video360.small(whole.photo(held.colour())))
        width = edge_width(look) if measure else math.nan
        c = Candidate(now, when, best, width, frame_hash(small if flat else video360.horizon(small)),
                      held if job.write else None)
        if flat:
            far = step if rules.view else moved
            moves.add(far(walk_small[-1], small) if walk_small else (None, math.inf) if rules.view else math.inf)
            walk_small[:] = [small]
            went = (moves.steps if rules.view else moves.moves)[-1]
        else:
            moves.add(small, time=when)
            went = moves.turns[-1]
        if now >= job.first:
            own.append((now, when, best, width, c.hash, went, None if flat else small))
            done += 1
            told(done)
        holding.append(len(walks.all))
        decided(walks.feed(c))

    walk_small: list = []
    try:
        start = max(0.0, begin / job.rate - (0.5 / job.fps if job.every else 0.0))
        for frame in reader.read(start):
            at = frame.time
            stretch = round(at * job.fps) // job.every if job.every else int(at * job.rate + 1e-6)
            if stretch < begin:
                continue
            if job.last is not None and stretch >= job.last:
                break
            if stretch != now:
                candidate()
                now, best, held, look = stretch, -1.0, None, None
                before, same, skip = 0.0, 1, 0
            if skip:
                skip -= 1
                continue
            try:
                grey = frame.luma()
            except OSError:
                continue
            seen = whole.look(grey) if whole else _look(grey)
            score = _detail(seen)
            same = same + 1 if abs(score - before) < STEADY * before else 1
            if same >= LOOKS:
                skip = SKIP
            before = score
            if score > best:
                best, held, when, look = score, frame.kept(), at, seen
        candidate()
        held = None
        decided(walks.finish())
    finally:
        reader.close()
        if counter:
            counter.close()
    return {"own": own, "written": written, "lost": lost, "decoder": reader.decoder,
            "known": {} if flat else moves.known, "took": (began, time.perf_counter())}


class _Walks:
    """The walk of a part, followed from each of the first ``starts`` candidates of its run-up: the whole video's walk
    kept one of them, as no window is longer. Each keeps its photos, until they fall into step and only one is left;
    the whole video's choice then removes the few it does not keep (:func:`_whole_video`)."""

    def __init__(self, rules: Rules, far: Callable[[int, int], float], starts: int, track=None) -> None:
        from engine.survey.blur import BlurRule
        self.rules, self.starts = rules, starts
        self.far = flown(far, lambda k: self.all[k].time, track, rules)
        self.blur = BlurRule(rules.blur, rules.lens)
        self.all: list[Candidate] = []
        self.walks: list[tuple[int, Walk]] = []  # (the first candidate it was fed, the walk)

    def feed(self, c: Candidate) -> list[Candidate]:
        self.all.append(c)
        if len(self.all) <= self.starts:
            begin = len(self.all) - 1
            self.walks.append((begin, Walk(self.rules.auto, lambda a, b, at=begin: self.far(a + at, b + at),
                                           self.rules.shift, self.rules.rate, self.blur, self.rules.repeat)))
        photos = [x for _, walk in self.walks for x, photo in walk.feed(c) if photo]
        self._fall_in()
        return photos

    def finish(self) -> list[Candidate]:
        return [c for _, walk in self.walks for c, photo in walk.finish() if photo]

    def waiting(self) -> set[int]:
        return {at + k for at, walk in self.walks for k in walk.waiting}

    def _fall_in(self) -> None:
        """Walks that are where another is go on as one."""
        seen, left = set(), []
        for at, walk in self.walks:
            where = (None if walk.here is None else at + walk.here, None if walk.seen is None else at + walk.seen,
                     walk.run, tuple(at + k for k in walk.waiting))
            if where not in seen:
                seen.add(where)
                left.append((at, walk))
        self.walks = left


def flown(far: Callable[[int, int], float], time: Callable[[int], float], track, rules: Rules):
    """``far``, or how far the camera went along its GPS ``track`` in parts of ``rules.metres``, whichever is
    further: following the camera, the gaps between photos are capped in metres, as a photo survey is planned."""
    if not rules.metres or track is None:
        return far
    return lambda a, b: max(far(a, b), rules.shift * track.apart(time(a), time(b)) / rules.metres)


def _let_go(walk: Walk, at: int, holding: list[int]) -> None:
    """Let go of the frames that cannot be chosen: those with a sharper one after them in the window that is no
    more blurred and no more a repeat. Standing still, the window grows long. ``at``: the walk's first candidate.
    After one left out for blur, the first sharp one is held too: it is the one kept."""
    flags = {k: (walk.all[k - at].blurred, walk.is_repeat(k - at)) for k in holding}
    first = next((k for k in holding if not any(flags[k])), None) if walk.run else None
    for k in holding[:-1]:
        if k != first and any(j > k and walk.all[j - at].score > walk.all[k - at].score and flags[j][0] <= flags[k][0]
               and flags[j][1] <= flags[k][1] for j in holding):
            walk.all[k - at].frame = None
            holding.remove(k)


def _chosen(job: _Job) -> list[str]:
    """Write the sharpest frame of each of the stretches ``job.only``, jumping ahead where they are far apart."""
    import cv2

    from engine.survey.frames import open_frames
    cv2.setNumThreads(max(1, job.threads))
    folder, written = Path(job.folder), []
    reader = open_frames(Path(job.path), job.threads, job.hardware)
    frames, pending, at = None, None, -math.inf
    try:
        for stretch in sorted(job.only):
            if frames is None or stretch / job.rate - at > JUMP:
                frames, pending = iter(reader.read(stretch / job.rate)), None
            best, held, when = -1.0, None, 0.0
            while (frame := pending or next(frames, None)) is not None:
                pending, at = None, frame.time
                now = int(at * job.rate + 1e-6)
                if now > stretch:
                    pending = frame
                    break
                if now < stretch:
                    continue
                try:
                    grey = frame.luma()
                except OSError:
                    continue
                score = _detail(job.whole.look(grey) if job.whole else _look(grey))
                if score > best:
                    best, held, when = score, frame.kept(), at
            if held is not None:
                written.append(_write(job, folder, Candidate(stretch, when, best, frame=held), reader.sampling))
    finally:
        reader.close()
    return written


@dataclass
class Measured:
    """What the first pass of a plan found in a video: each candidate's (stretch, time, sharpness, edge width, hash,
    movement into it), the rules it is walked by, and its length in seconds."""

    rows: list
    rules: Rules
    seconds: float

    def __post_init__(self) -> None:
        self.far = (Seen if self.rules.view else Flat)([r[5] for r in self.rows]).far

    def __getstate__(self) -> dict:
        return {"rows": self.rows, "rules": self.rules, "seconds": self.seconds}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.__post_init__()

    def walked(self, shift: float, rate: float) -> list[int]:
        """The stretches the walk keeps with this spacing and this least rate."""
        from engine.survey.blur import BlurRule
        walk = Walk(True, self.far, shift, rate, BlurRule(self.rules.blur, self.rules.lens), self.rules.repeat)
        kept = []
        for stretch, at, score, width, hashed, _ in self.rows:
            kept += [c.stretch for c, photo in walk.feed(Candidate(stretch, at, score, width, hashed)) if photo]
        return kept + [c.stretch for c, photo in walk.finish() if photo]


def plan(measured: list[Measured], wanted: int) -> list[list[int]]:
    """The stretches to keep of each video so that all together give at most ``wanted`` photos, spaced alike: the
    spacing is found by bisection, not as the whole movement divided by ``wanted``, as a burst of movement spends
    several spacings at once and gives one photo for them. The longest gap is ``BOUND`` times the even one. Videos share
    a plan only when their movements mean the same: ordinary videos with ordinary ones."""
    seconds = sum(m.seconds for m in measured)
    rate = min(MOST, max(MIN_RATE, wanted / max(seconds, 1e-6) / BOUND))

    def walk(shift: float) -> list[list[int]]:
        return [m.walked(shift, rate) for m in measured]

    lo, hi = 1e-3, 1e3
    best = walk(lo)
    if sum(map(len, best)) <= wanted:
        return best
    best = walk(hi)  # The fewest there can be: the time rule's.
    if sum(map(len, best)) > wanted:
        return best
    for _ in range(PLAN_STEPS):
        mid = math.sqrt(lo * hi)
        got = walk(mid)
        if sum(map(len, got)) > wanted:
            lo = mid
        else:
            hi, best = mid, got
    return best


def _workers(video: Video) -> int:
    """Processes to read it with. More do not help: 4K frames then wait for the memory. Together they may take a
    quarter of the computer's memory."""
    from engine.backend.memory.budget import host_memory_bytes
    pixels = max(1, video.width * video.height)
    most = MOST_WORKERS if pixels <= 4096 * 2304 else MOST_WORKERS // 2
    room = (host_memory_bytes() or 8 * 2**30) // 4 // (pixels * PROCESS_BYTES_PER_PIXEL)
    return max(1, min(most, (os.cpu_count() or 4) // 2, room))


def moved(before, after) -> float:
    """How far the picture moved between two small copies, as a part of its longest side; infinite when
    they show too little in common to tell."""
    import cv2
    import numpy as np
    points = cv2.goodFeaturesToTrack(before, 200, 0.01, 8)
    if points is None or len(points) < 12:
        return math.inf
    there, found, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, winSize=(21, 21), maxLevel=4)
    back, again, _ = cv2.calcOpticalFlowPyrLK(after, before, there, None, winSize=(21, 21), maxLevel=4)
    good = (found.ravel() == 1) & (again.ravel() == 1) & (np.linalg.norm(back - points, axis=-1).ravel() < 1.0)
    if good.sum() < 12:
        return math.inf
    return float(np.median(np.linalg.norm(there - points, axis=-1).ravel()[good])) / max(before.shape)


def step(before, after) -> tuple:
    """The affine (2 × 3, of the unit square) that carries the small copy ``before`` into ``after``, fitted to a grid of
    tracked points by RANSAC, and what it leaves unexplained (the parallax): the 75th percentile of the points' distance
    from where it puts them, as a part of the diagonal. A turn leaves almost nothing, walking past near things a lot.
    (None, inf) when they show too little in common to tell."""
    import cv2
    import numpy as np
    high, wide = before.shape
    ys, xs = np.mgrid[0.05:0.95:GRID * 1j, 0.05:0.95:GRID * 1j]
    points = np.float32(np.stack([xs.ravel() * wide, ys.ravel() * high], 1)).reshape(-1, 1, 2)
    there, found, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, winSize=(21, 21), maxLevel=4)
    back, again, _ = cv2.calcOpticalFlowPyrLK(after, before, there, None, winSize=(21, 21), maxLevel=4)
    good = (found.ravel() == 1) & (again.ravel() == 1) & (np.linalg.norm(back - points, axis=-1).ravel() < 1.0)
    if good.sum() < 16:
        return None, math.inf
    diag = math.hypot(wide, high)
    a, b = points[good].reshape(-1, 2), there[good].reshape(-1, 2)
    # Refined on all that agree with it (Levenberg-Marquardt, OpenCV's own last step).
    affine, _ = cv2.estimateAffine2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=0.004 * diag + 0.5)
    if affine is None:
        return None, math.inf
    left = np.minimum(np.linalg.norm(a @ affine[:, :2].T + affine[:, 2] - b, axis=1), 0.35 * diag)
    unit = np.diag([1 / wide, 1 / high]) @ affine @ np.diag([wide, high, 1.0])
    return unit, float(np.percentile(left, 75)) / diag


def choose(times: list[float], scores: list[float], moves: list[float] | Callable[[int, int], float], shift: float = SHIFT,
           rate: float = LEAST) -> list[int]:
    """Which photos to keep: from each kept one the sharpest of the later half of those still within
    ``shift`` and ``1 / rate`` seconds of it, or the next one when none is. ``moves[k]``: from k to k+1; or
    ``moves(a, b)``: from a to b. :class:`engine.survey.choice.Walk` over the whole list."""
    far = moves if callable(moves) else Flat([math.inf, *moves]).far
    walk = Walk(True, far, shift, rate)
    kept = []
    for k, (at, score) in enumerate(zip(times, scores)):
        kept += [c.stretch for c, _ in walk.feed(Candidate(k, at, score))]
    return kept + [c.stretch for c, _ in walk.finish()]


def hardware_decoder(path: Path) -> str:
    """The graphics card's decoder that reads this video, or "" when none does."""
    from engine.survey.frames import Frames, devices
    if Path(path).suffix.lower() == insta360.SUFFIX or not devices():
        return ""
    try:
        reader = Frames(path, 1, True)
    except Exception:
        return ""
    reader.close()
    return reader.decoder


def _lens(path: Path, times: list[float], whole, hardware: bool) -> list[float]:
    """The edge widths of the frames nearest to these times, for what the video's lens alone leaves."""
    import cv2

    from engine.survey.blur import edge_width
    from engine.survey.frames import open_frames
    cv2.setNumThreads(1)
    reader, out = open_frames(path, 1, hardware), []
    try:
        for at in times:
            frame = reader.near(at)
            if frame is not None:
                grey = frame.luma()
                out.append(edge_width(whole.look(grey) if whole else _look(grey)))
    finally:
        reader.close()
    return out


def _insv(path: Path, lenses: bool):
    """What makes the photos of a camera's two-lens recording: rig frames when asked for and its lenses can be drawn
    as they are (:func:`engine.survey.insta360.natively`), else panoramas."""
    rig = insta360.fit(path)
    if lenses and not insta360.natively(rig):
        print(f"video: {path.name}: its lenses are calibrated in a way training cannot draw yet: panoramas instead "
              "of each lens's picture", flush=True)
    return insta360.Lenses(rig) if lenses and insta360.natively(rig) else insta360.Pictures(rig)


def extract(path: Path, folder: Path, rate: float = AUTO, every: int = 0, start: float = 0.0,
            end: float = 0.0, blur: float = 0.0, repeat: int = 0, progress: Path | None = None, view: bool = False,
            photos: int = 0, measured: Path | None = None, chosen: list[int] | None = None, colour: str = "",
            lenses: bool = False) -> int:
    """Write the photos of the video at ``path`` from ``start`` to ``end`` seconds (0: its end) into ``folder``;
    returns how many. ``blur``: leave out photos blurred by more than so many pixels (0: none); ``repeat``: leave out
    photos that differ from the last one kept by fewer than so many bits of 64 (0: none). ``progress``: a file to count
    the stretches read in, 4 bytes for each part. ``view``: space them by what each adds (:class:`Seen`), not by how
    far the picture slid.

    Following the camera in an ordinary video, ``photos`` asks for about so many: the candidates are measured first,
    the spacing that gives them is found (:func:`plan`), then only those are read again and written. With several
    videos sharing one number, ``measured`` names a file to keep the measures in (:class:`Measured`), and nothing is
    written; and ``chosen`` the stretches to write, from the plan of them all. ``colour``: the video's colour curve,
    to turn into BT.709 (:data:`engine.survey.colour.CHOICES`); "" for what the file says. ``lenses``: a camera's
    two-lens recording (``.insv``) gives rig frames, the two lens pictures as recorded with the rig beside them
    (:data:`engine.survey.insta360.RIG_FILE`), which training takes lens by lens (#56); else panoramas."""
    from engine.survey.blur import lens_width
    started = time.perf_counter()
    path, folder = Path(path), Path(folder)
    video, auto = probe(path), rate == AUTO and not every
    rate = video.fps / every if every else rate or video.most
    whole = (None if not video.panorama else _insv(path, lenses)
             if path.suffix.lower() == insta360.SUFFIX else _gopro(path)[1]
             if path.suffix.lower() == gopro360.SUFFIX else video360.Panoramas())
    folder.mkdir(parents=True, exist_ok=True)
    if isinstance(whole, insta360.Lenses):
        insta360.save_rig(whole.rig, folder)
    first, last = video.stretches(rate, start, end)
    count = last - first
    hardware = video.width * video.height > HARDWARE_PIXELS and bool(hardware_decoder(path))
    workers = min(_workers(video), HARDWARE_WORKERS if hardware else MOST_WORKERS,
                  max(1, int(video.length(start, end) // 4)))
    threads = max(1, (os.cpu_count() or 4) // workers) if workers > 1 else 0
    rules = (Rules(auto, blur, math.nan, repeat, SHIFT_360, LEAST_360) if whole
             else Rules(auto, blur, math.nan, repeat))
    if view and not whole:
        rules = dataclasses.replace(rules, shift=SHIFT_VIEW, view=True)
    tags, source = said_of(path, colour)
    planned = auto and not whole and bool(photos or measured or chosen is not None)
    if auto and tags.track and not planned:  # A number of photos asked for decides their spacing alone.
        rules = dataclasses.replace(rules, metres=METRES)
    # Started afresh, as on Windows: a forked worker would inherit the decoders' threads and locks of this process.
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) if workers > 1 else None
    run = pool.map if pool else map
    try:
        if chosen is not None:
            return _write_chosen(path, folder, video, rate, chosen, run, workers, threads, hardware, started, tags,
                                 source)
        if blur > 0:
            ends = video.length(start, end) + start
            times = [start + (ends - start) * (k + 0.5) / LENS_LOOKS for k in range(LENS_LOOKS)]
            widths = [w for part in run(_lens, *zip(*[(path, times[k::workers], whole, hardware)
                                                      for k in range(workers)])) for w in part]
            rules = dataclasses.replace(rules, lens=lens_width(widths))
        lead = 0 if rules.stateless else math.ceil(rate / rules.rate) + 2 if auto else 3
        cuts = [first + count * k // workers for k in range(workers)] + [last if end else None]
        jobs = [_Job(str(path), str(folder), rate, video.fps, a, b, lead if k else 0, min(threads, 16), whole, every,
                     rules, hardware, str(progress or ""), k, bool(os.environ.get("AERTAK_VIDEO_MEASURE")), not planned,
                     said=tags)
                for k, (a, b) in enumerate(zip(cuts, cuts[1:]))]
        before = time.perf_counter()
        parts = list(run(_part, jobs))
        read = time.perf_counter()
        if planned:
            found = Measured([c[:6] for p in parts for c in p["own"]], rules, video.length(start, end))
            if measured:
                import pickle
                # Plain data: run as a program, these classes are those of __main__.
                Path(measured).write_bytes(pickle.dumps((found.rows, vars(found.rules), found.seconds)))
                return 0
            return _write_chosen(path, folder, video, rate, plan([found], photos)[0], run, workers, threads, hardware,
                                 started, tags, source, len(found.rows))
    finally:
        if pool:
            pool.shutdown()
    kept, fixed = _whole_video(path, folder, video, rules, whole, parts, jobs[0])
    if os.environ.get("AERTAK_VIDEO_MEASURE"):
        print("phases: start %.2f, parts %.2f (each %s), whole %.2f" % (
            before - started, read - before, " ".join(f"{p['took'][0] - before:.1f}-{p['took'][1] - before:.1f}"
                                                      for p in parts), time.perf_counter() - read), flush=True)
    decoder = next((p["decoder"] for p in parts if p["decoder"]), "") or "the processor"
    candidates = sum(len(p["own"]) for p in parts)
    said = (f"{path.name}: {len(kept)} photos of {candidates} candidates in {time.perf_counter() - started:.1f} s, "
            f"decoded by {decoder}")
    if blur > 0:
        said += f"; left out for blur {kept.left_blurred} (lens {rules.lens:.2f} px, limit {blur:g} px)"
    if repeat and auto:
        said += (f"; the picture changed too little for a photo for {kept.still:.1f} s, at most {kept.stillest:.1f} s "
                 "at a time")
    elif repeat:
        said += f"; left out as repeats {kept.left_repeated}"
    if rules.metres:
        said += f"; a photo at least every {rules.metres:g} m along the GPS track"
    if fixed:
        said += f"; parts that did not fall into step: {fixed[0]} photos written again, {fixed[1]} removed"
    print(f"video: {said}; {source}", flush=True)
    if os.environ.get("AERTAK_VIDEO_MEASURE"):
        _dump(folder, video, rules, parts)
    return len(kept)


def _write_chosen(path: Path, folder: Path, video: Video, rate: float, chosen: list[int], run, workers: int,
                  threads: int, hardware: bool, started: float, tags: Said, source: str, candidates: int = 0) -> int:
    """Write the stretches of a plan, each part of them in a process of its own."""
    chosen = sorted(set(chosen))
    cuts = [len(chosen) * k // workers for k in range(workers + 1)]
    jobs = [_Job(str(path), str(folder), rate, video.fps, 0, None, 0, min(threads, 16), None, 0, Rules(False),
                 hardware, only=tuple(chosen[a:b]), said=tags) for a, b in zip(cuts, cuts[1:]) if b > a]
    written = sum(len(w) for w in run(_chosen, jobs))
    said = f"{path.name}: {written} photos as planned"
    if candidates:
        said += f", of {candidates} candidates"
    print(f"video: {said} in {time.perf_counter() - started:.1f} s; {source}", flush=True)
    return written


class _Kept(list):
    left_blurred = left_repeated = 0
    still = stillest = 0.0


def _whole_video(path: Path, folder: Path, video: Video, rules: Rules, whole, parts: list[dict], job: _Job):
    """The photos the whole video's choice keeps, as one pass would make them: what a part wrote that this does not
    keep is removed, what it did not write is written. Returns them and (written again, removed)."""
    import dataclasses

    from engine.survey.blur import BlurRule
    own = [c for p in parts for c in p["own"]]
    if whole is None:
        moves = (Seen if rules.view else Flat)([c[5] for c in own])
    else:
        moves = video360.Travel()
        for c in own:
            moves.add(c[6], c[5], c[1])
        for p in parts:
            moves.known.update(p["known"])
    far = flown(moves.far, lambda k: own[k][1], job.said.track if job.said else None, rules)
    walk = Walk(rules.auto, far, rules.shift, rules.rate, BlurRule(rules.blur, rules.lens), rules.repeat)
    kept = _Kept()
    for stretch, at, score, width, hashed, _, _ in own:
        kept += [c for c, photo in walk.feed(Candidate(stretch, at, score, width, hashed)) if photo]
    kept += [c for c, photo in walk.finish() if photo]
    kept.left_blurred, kept.left_repeated = walk.left_blurred, walk.left_repeated
    kept.still, kept.stillest = walk.still, walk.stillest
    want = {_name(c.time, job.fps): c.stretch for c in kept}
    written = {n for p in parts for n in p["written"]}
    extra, missing = written - set(want), sorted(want[n] for n in set(want) - written)
    for name in extra:
        (folder / name).unlink()
    for stretch in missing:  # The sharpest frame of that stretch, read again.
        again = dataclasses.replace(job, first=stretch, last=stretch + 1, lead=0, rules=Rules(False), progress="",
                                    measure=False)
        _part(again)
    return kept, ((len(missing), len(extra)) if extra or missing else None)


def _dump(folder: Path, video: Video, rules: Rules, parts: list[dict]) -> None:
    """Every candidate, for tuning the rules: beside the photos, in ``candidates.json``."""
    import json
    rows = [{"stretch": c[0], "time": c[1], "score": c[2], "width": c[3], "hash": c[4],
             "move": c[5] if isinstance(c[5], float) else None,
             "step": [c[5][0].ravel().tolist(), c[5][1]] if isinstance(c[5], tuple) and c[5][0] is not None else None}
            for p in parts for c in p["own"]]
    (folder.parent / f"{folder.name}.candidates.json").write_text(json.dumps(
        {"video": vars(video), "lens": rules.lens, "candidates": rows}))


def extract_apart(path: Path, folder: Path, rate: float = AUTO,
                  progress: Callable[[int, int], None] | None = None, every: int = 0, start: float = 0.0,
                  end: float = 0.0, blur: float = 0.0, repeat: int = 0, view: bool = False, photos: int = 0,
                  measure: bool = False, chosen: list[int] | None = None, colour: str = "",
                  lenses: bool = False) -> int | Measured:
    """:func:`extract` in a process of its own. ``folder`` must be new or empty: it is removed when this fails. With
    ``measure``, returns the video's :class:`Measured` for a plan of several videos, and writes nothing; ``chosen``:
    the stretches that plan keeps of it."""
    path, folder = Path(path), Path(folder)
    check_rate(rate, every, start, end, blur, repeat, photos)
    check_colour(colour)
    video = probe(path)
    first, last = video.stretches(video.fps / every if every else rate or video.most, start, end)
    total = last - first
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError(f"{folder} is not empty")
    log, counter, plans = folder / "log.part", folder / "progress.part", folder / "plan.part"
    try:
        need = total * video.width * video.height * BYTES_PER_PIXEL
        if need > shutil.disk_usage(folder).free * 0.95:
            raise ValueError(f"not enough space on {folder.drive or folder}: {need / 1e9:.1f} GB needed")
        counter.write_bytes(bytes(4 * MOST_WORKERS))
        if chosen is not None:
            plans.write_text(" ".join(map(str, chosen)))
        with log.open("wb") as out:
            run = subprocess.Popen([sys.executable, "-m", "engine.survey.video", str(path), str(folder), str(rate),
                                    str(every), str(start), str(end), str(blur), str(repeat), str(counter),
                                    "view" if view else "", str(photos),
                                    "measure" if measure else "chosen" if chosen is not None else "", str(plans),
                                    colour, "lenses" if lenses else ""],
                                   stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                while run.poll() is None:
                    if progress:
                        progress(min(total, _read(counter)), total)
                    time.sleep(0.2)
            finally:
                kill_tree(run)
                run.wait()
        said = log.read_text(encoding="utf-8", errors="replace").strip()
        if run.returncode:
            why = said.splitlines()[-1] if said else "reading it failed"
            raise ValueError(why if why.startswith(path.name) else f"{path.name}: {why[-300:]}")
        for line in said.splitlines():
            if line.startswith("video: "):
                print(line, flush=True)
        if measure:
            import pickle
            rows, rules, seconds = pickle.loads(plans.read_bytes())
            found = Measured(rows, Rules(**rules), seconds)
            for name in (log, counter, plans):
                name.unlink()
            return found
        plans.unlink(missing_ok=True)
        count = _count(folder)
        if not count:
            raise ValueError(f"no pictures in {path.name}")
        log.unlink()
        counter.unlink()
        return count
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def _read(counter: Path) -> int:
    """The stretches read in, by all parts."""
    try:
        data = counter.read_bytes()
    except OSError:
        return 0
    return sum(int.from_bytes(data[k:k + 4], "little") for k in range(0, len(data) - 3, 4))


def _count(folder: Path) -> int:
    return sum(name.endswith(".jpg") for name in os.listdir(folder))


def main() -> None:
    sys.stderr.reconfigure(encoding="utf-8")  # As the log is read, whatever the computer's language.
    try:
        more = sys.argv[7:] + [""] * 9  # Blur, repeats and the progress counter, after 0.5.2; then the spacing,
        mode, plans = more[5], Path(more[6]) if more[6] else None  # the photos asked for and a plan's file.
        extract(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]),
                float(sys.argv[6]), float(more[0] or 0.0), int(more[1] or 0), Path(more[2]) if more[2] else None,
                more[3] == "view", int(more[4] or 0), plans if mode == "measure" else None,
                [int(k) for k in plans.read_text().split()] if mode == "chosen" and plans else None, more[7],
                more[8] == "lenses")
    except ValueError as error:
        sys.exit(str(error))  # Written to be read, without where in the program it was.


if __name__ == "__main__":
    main()
