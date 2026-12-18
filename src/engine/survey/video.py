"""Photos from a video: the sharpest frame of every short stretch of it.

How long a stretch is follows the camera (``AUTO``): someone walking through a room turns so fast that two
photos a second no longer overlap enough to be aligned, while for a drone more would only cost time. So
``MOST`` photos a second are taken first, and of those the sharpest each time the picture has moved on by
``SHIFT``, at least ``LEAST`` a second. A rate given by the user is kept to evenly.

Run as ``python -m engine.survey.video VIDEO FOLDER RATE``: its own process, and in it one process per
part of the video, as decoding is what takes the time. While the sharpness changes (a video from the
hand) every frame is looked at; while it does not (a steady drone) most are passed over, as every look at
a 4K frame costs as much as decoding it. The stretches are measured on the video's own clock, so the parts
make the same photos as one pass would.

Only a part of the video may be used, from ``start`` to ``end`` seconds; and instead of a rate the photos may be one
every ``every`` frames, the sharpest of each run of that many, which with 1 is every frame.

A 360° video (:mod:`engine.survey.video360`, and :mod:`engine.survey.insta360` for a camera's own files) gives
panoramas, and other rules hold: one sees all around, so turning asks for no more photos, and standing still for hardly
any. Of at most ``MOST_360`` a second the sharpest is taken each time the camera has travelled far enough that the
things around it moved by ``SHIFT_360``.

The photos are called ``frame_<n>.jpg``, not ``<clip>_frame_<n>.jpg``: those the alignment thins out
(``video_stride``), and these are chosen already. A video's GPS track is not read."""
from __future__ import annotations

import math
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
from engine.survey import insta360, video360

VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mts", ".m2ts", ".3gp", ".wmv", insta360.SUFFIX,
                  ".lrv", ".360", ".osv")
EXPORT_FIRST = {  # Only taken to say what to do instead.
    ".lrv": "is only the small preview of a recording: add the recording itself",
    ".360": "is a GoPro's own 360° file, which Aertak cannot read: export it as a 360° video (twice as wide as high) "
            "with GoPro Player, and add that",
    ".osv": "is a DJI camera's own 360° file, which Aertak cannot read: export it as a 360° video (twice as wide as "
            "high) with DJI Studio, and add that"}
AUTO = 0.0  # The rate that follows the camera.
LEAST, MOST = 1.5, 8.0  # Photos per second it stays between; a steady video gives about 2.
SHIFT = 0.1  # Of the picture's longest side, from one photo to the next. At 0.15 a walk through a room came apart.
LEAST_360, MOST_360 = 0.25, 4.0
SHIFT_360 = math.radians(4.0)  # What the things around move by, from one panorama to the next.
SMALL_PX = 320  # The size the movement is measured at.
MIN_RATE, MAX_RATE = 0.1, 30.0
LOOK_PX = 1600  # Sharpness is judged at the size the model trains on.
JPEG_QUALITY = 95
BYTES_PER_PIXEL = 0.6  # Of such a JPEG, on the safe side.
PROCESS_BYTES_PER_PIXEL = 150  # Of a frame, for each process: about 1.2 GB at 4K.
STEADY, LOOKS, SKIP = 0.02, 3, 3  # So many looks in a row within this part of each other: pass over so many frames.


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

    def taken(self, every: int = 0, start: float = 0.0, end: float = 0.0) -> tuple[int, int]:
        """About the fewest and the most photos from ``start`` to ``end``: one every ``every`` frames (1: all), or
        following the camera (0)."""
        if every:
            first, last = self.stretches(self.fps / every, start, end)
            return last - first, last - first
        seconds = self.length(start, end)
        least = LEAST_360 if self.panorama else LEAST
        return max(1, math.ceil(seconds * least - 1e-6)), max(1, math.ceil(seconds * self.most - 1e-6))


def check_rate(rate: float, every: int = 0, start: float = 0.0, end: float = 0.0) -> None:
    if rate != AUTO and not MIN_RATE <= rate <= MAX_RATE:
        raise ValueError(f"photos per second of video: from {MIN_RATE:g} to {MAX_RATE:g}, or 0 to follow the camera")
    if every < 0 or every != int(every):
        raise ValueError("one photo every so many frames of video: a whole number, 1 for all, or 0 to not")
    if start < 0 or end < 0 or (end and end <= start):
        raise ValueError("the part of the video: its end must come after its start (0: the end of the video)")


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


def sharpness(grey) -> float:
    """How much fine detail a picture shows; only to compare pictures of the same thing."""
    import cv2
    scale = LOOK_PX / max(grey.shape)
    if scale < 1.0:
        grey = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(grey, cv2.CV_32F).var())


def _frames(path: Path, start: float, threads: int):
    """The open video and the time of each frame from ``start`` on; the caller retrieves what it wants."""
    import cv2
    video = _open(path, threads)
    try:
        if start > 0:
            video.set(cv2.CAP_PROP_POS_MSEC, max(0.0, start * 1000 - 1000))
        found = video.grab()
        if start > 0 and (not found or video.get(cv2.CAP_PROP_POS_MSEC) / 1000 > start):
            video.release()  # It cannot jump there: read up to it.
            video = _open(path, threads)
            found = video.grab()
        while found:
            at = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if at >= start:
                yield video, at
            found = video.grab()
    finally:
        video.release()


def _small(picture):
    import cv2
    scale = SMALL_PX / max(picture.shape[:2])
    return cv2.cvtColor(cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)


def _part(job: tuple) -> list[tuple]:
    """Save the sharpest frame of each stretch from ``first`` up to ``last`` (None: to the end); the file,
    time, sharpness and a small copy of each. ``whole``: what makes panoramas of the frames of a 360° video.
    ``every``: a stretch is so many frames, else ``1 / rate`` seconds."""
    import cv2
    path, folder, rate, fps, first, last, threads, whole, every = job
    cv2.setNumThreads(1)
    now, best, picture, when, saved = first, -1.0, None, 0.0, []
    before, same, skip = 0.0, 1, 0

    def save() -> None:
        if picture is None:
            return
        photo = whole.photo(picture) if whole else picture
        done, data = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not done:
            raise OSError("a frame could not be saved")
        data = data.tobytes()
        if whole:
            data = video360.marked(data, photo.shape[1], photo.shape[0])
        target = Path(folder) / f"frame_{round(when * fps):06d}.jpg"
        part = target.with_suffix(".part")
        part.write_bytes(data)
        part.replace(target)
        saved.append((target.name, when, best, video360.small(photo) if whole else _small(photo)))

    for video, at in _frames(Path(path), max(0.0, first / rate - (0.5 / fps if every else 0.0)), threads):
        stretch = round(at * fps) // every if every else int(at * rate + 1e-6)
        if stretch < first:
            continue
        if last is not None and stretch >= last:
            break
        if stretch != now:
            save()
            now, best, picture = stretch, -1.0, None
            before, same, skip = 0.0, 1, 0
        if skip:
            skip -= 1
            continue
        found, seen = video.retrieve()
        if not found:
            continue
        score = (float(cv2.Laplacian(whole.look(seen), cv2.CV_32F).var()) if whole
                 else sharpness(cv2.cvtColor(seen, cv2.COLOR_BGR2GRAY)))
        same = same + 1 if abs(score - before) < STEADY * before else 1
        if same >= LOOKS:
            skip = SKIP
        before = score
        if score > best:
            best, picture, when = score, seen, at
    save()
    return saved


def _workers(video: Video) -> int:
    """Processes to read it with. More do not help: 4K frames then wait for the memory. Together they may take a
    quarter of the computer's memory."""
    from engine.backend.memory.budget import host_memory_bytes
    pixels = max(1, video.width * video.height)
    most = 8 if pixels <= 4096 * 2304 else 4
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


def choose(times: list[float], scores: list[float], moves: list[float] | Callable[[int, int], float], shift: float = SHIFT,
           rate: float = LEAST) -> list[int]:
    """Which photos to keep: from each kept one the sharpest of the later half of those still within
    ``shift`` and ``1 / rate`` seconds of it, or the next one when none is. ``moves[k]``: from k to k+1; or
    ``moves(a, b)``: from a to b."""
    far_from = moves if callable(moves) else lambda a, b: sum(moves[a:b])
    kept, last = [0], len(times) - 1
    while kept[-1] < last:
        here, near = kept[-1], []
        for k in range(here + 1, last + 1):
            part = max(far_from(here, k) / shift, (times[k] - times[here]) * rate)
            if part > 1.0 + 1e-6:
                break
            near.append((k, part))
        far = [k for k, part in near if part >= 0.5 * near[-1][1]]
        kept.append(max(far, key=lambda k: scores[k]) if far else here + 1)
    return kept


def extract(path: Path, folder: Path, rate: float = AUTO, every: int = 0, start: float = 0.0,
            end: float = 0.0) -> int:
    """Write the photos of the video at ``path`` from ``start`` to ``end`` seconds (0: its end) into ``folder``;
    returns how many."""
    video, auto = probe(path), rate == AUTO and not every
    rate = video.fps / every if every else rate or video.most
    whole = (None if not video.panorama else insta360.Pictures(insta360.fit(path))
             if path.suffix.lower() == insta360.SUFFIX else video360.Panoramas())
    folder.mkdir(parents=True, exist_ok=True)
    first, last = video.stretches(rate, start, end)
    count = last - first
    workers = min(_workers(video), max(1, int(video.length(start, end) // 4)))
    threads = max(1, (os.cpu_count() or 4) // workers) if workers > 1 else 0
    cuts = [first + count * k // workers for k in range(workers)] + [last if end else None]
    jobs = [(str(path), str(folder), rate, video.fps, a, b, min(threads, 16), whole, every)
            for a, b in zip(cuts, cuts[1:])]
    if workers == 1:
        photos = _part(jobs[0])
    else:
        with ProcessPoolExecutor(workers) as pool:
            photos = [photo for part in pool.map(_part, jobs) for photo in part]
    if not auto or not photos:
        return len(photos)
    files, times, scores, small = zip(*photos)
    if whole:
        chosen = choose(times, scores, video360.follow(small), SHIFT_360, LEAST_360)
    else:
        chosen = choose(times, scores, [moved(a, b) for a, b in zip(small, small[1:])])
    kept = {files[k] for k in chosen}
    for name in set(files) - kept:
        (folder / name).unlink()
    return len(kept)


def extract_apart(path: Path, folder: Path, rate: float = AUTO,
                  progress: Callable[[int, int], None] | None = None, every: int = 0, start: float = 0.0,
                  end: float = 0.0) -> int:
    """:func:`extract` in a process of its own. ``folder`` must be new or empty: it is removed when this fails."""
    path, folder = Path(path), Path(folder)
    check_rate(rate, every, start, end)
    video = probe(path)
    first, last = video.stretches(video.fps / every if every else rate or video.most, start, end)
    total = last - first
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError(f"{folder} is not empty")
    log = folder / "log.part"
    try:
        need = total * video.width * video.height * BYTES_PER_PIXEL
        if need > shutil.disk_usage(folder).free * 0.95:
            raise ValueError(f"not enough space on {folder.drive or folder}: {need / 1e9:.1f} GB needed")
        with log.open("wb") as out:
            run = subprocess.Popen([sys.executable, "-m", "engine.survey.video", str(path), str(folder), str(rate),
                                    str(every), str(start), str(end)],
                                   stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                while run.poll() is None:
                    if progress:
                        progress(min(total, _count(folder)), total)
                    time.sleep(0.2)
            finally:
                kill_tree(run)
                run.wait()
        if run.returncode:
            said = log.read_text(encoding="utf-8", errors="replace").strip()
            why = said.splitlines()[-1] if said else "reading it failed"
            raise ValueError(why if why.startswith(path.name) else f"{path.name}: {why[-300:]}")
        count = _count(folder)
        if not count:
            raise ValueError(f"no pictures in {path.name}")
        log.unlink()
        return count
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def _count(folder: Path) -> int:
    return sum(name.endswith(".jpg") for name in os.listdir(folder))


def main() -> None:
    sys.stderr.reconfigure(encoding="utf-8")  # As the log is read, whatever the computer's language.
    try:
        extract(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), *(int(a) for a in sys.argv[4:5]),
                *(float(a) for a in sys.argv[5:7]))
    except ValueError as error:
        sys.exit(str(error))  # Written to be read, without where in the program it was.


if __name__ == "__main__":
    main()
