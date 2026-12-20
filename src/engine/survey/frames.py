"""A video's frames, read for choosing photos: the brightness of every frame, its colour only when asked for.

The decoder gives YUV, and its Y plane is the grey picture that sharpness, edge width and the movement are judged on.
So :class:`Frames` (PyAV) hands that plane over as it is, and turns a frame into colour only for a photo that is
written: for a 4K frame that conversion costs about as much as decoding it. The processor decodes, unless
``AERTAK_VIDEO_HARDWARE=1`` asks for the graphics card's video decoder (NVDEC, AMD's and Intel's, through Direct3D 11,
VAAPI or VideoToolbox): a separate engine from the one the viewer and the training use, reached through FFmpeg's own
device, so nothing goes through ``GpuRuntime``'s queue. Its pictures are exact on an idle card; while other work keeps
the card busy, an RTX 4090 gave frames whose lower part was wrong, and the frames after them too. A decoder that refuses
the stream falls back to the processor.

A file PyAV cannot open, and a camera's two-lens recording (:class:`engine.survey.insta360.Two`), are read with OpenCV
as before (:class:`Captured`): there the colour comes first and the grey is made from it.

Both give the frames upright (a phone's portrait video is stored on its side) and their times on the video's own
clock, counted from its first frame, as OpenCV does: the photos' names come from them."""
from __future__ import annotations

import itertools
import os
import sys
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

# The graphics card's decoders, in the order they are asked; the first one the computer has is used.
# Direct3D 11 first on Windows: as fast as CUDA on an RTX 4090 for 4K HEVC, at half its memory (about 290 MB a process).
HARDWARE = {"win32": ("d3d11va", "cuda"), "linux": ("cuda", "vaapi"), "darwin": ("videotoolbox",)}
_EIGHT_BITS = {"yuv420p", "yuvj420p", "yuv422p", "yuvj422p", "yuv444p", "yuvj444p", "nv12", "nv21", "gray", "yuv411p",
               "yuv440p", "yuvj440p", "yuv410p"}
_PLANAR = {"nv12": "yuv420p", "p010le": "yuv420p10le", "p016le": "yuv420p16le"}  # What graphics cards decode to.
_HALF_HIGH = ("yuv420", "yuvj420", "yuv411", "yuv410", "nv12", "nv21", "p010", "p016")  # Colour at half height.
_FULL = ("yuv444", "yuvj444", "gbr", "rgb", "bgr", "nv24", "nv42")  # Colour for every pixel.
UNSAID, BT709 = 2, 1  # Colour matrices (ISO/IEC 23091-2): a video that does not say, and HD's.
HD_LINES = 720  # From so many lines a video that does not say its colour matrix has HD's, not FFmpeg's default BT.601.


class Frame:
    """One decoded frame: ``time`` in seconds, its grey picture and its colour (BGR), each made once when asked."""

    time: float

    def luma(self) -> np.ndarray:
        raise NotImplementedError

    def colour(self) -> np.ndarray:
        raise NotImplementedError

    def kept(self) -> Frame:
        """This frame, still there after the next is read."""
        return self

    def deep(self) -> np.ndarray:
        """Its colour as finely as the video has it: BGR of 8 bits, or of 10 (0 to 1023, in 16) from a deeper one."""
        return self.colour()


class _Decoded(Frame):
    def __init__(self, frame, time: float, turns: int) -> None:
        self.frame, self.time, self.turns = frame, time, turns
        self._luma = None

    def luma(self) -> np.ndarray:
        if self._luma is None:
            f = self.frame
            if f.format.name in _EIGHT_BITS:
                plane = f.planes[0]
                y = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)[:f.height, :f.width]
            else:  # 10 or 12 bits: FFmpeg makes it 8.
                y = f.to_ndarray(format="gray")
            self._luma = np.ascontiguousarray(np.rot90(y, self.turns)) if self.turns else y
        return self._luma

    def colour(self) -> np.ndarray:
        return self._colour("bgr24")

    def deep(self) -> np.ndarray:
        name = _PLANAR.get(self.frame.format.name, self.frame.format.name)
        if name in _EIGHT_BITS:
            return self.colour()
        return self._colour("bgr48le") >> 6  # 16 bits, of which the video holds the upper 10.

    def _colour(self, kind: str) -> np.ndarray:
        frame = self.frame
        if frame.format.name in _PLANAR:  # As a software decoder gives it: then the colour is the same to the bit.
            frame = frame.reformat(format=_PLANAR[frame.format.name])
        if frame.colorspace == UNSAID and min(frame.width, frame.height) >= HD_LINES:
            picture = frame.reformat(format=kind, src_colorspace=BT709).to_ndarray()
        else:
            picture = frame.to_ndarray(format=kind)  # As the video says: BT.709, BT.2020, or BT.601.
        return np.ascontiguousarray(np.rot90(picture, self.turns)) if self.turns else picture


class _Retrieved(Frame):
    def __init__(self, video, time: float) -> None:
        self.video, self.time, self._colour = video, time, None

    def colour(self) -> np.ndarray:
        if self._colour is None:
            found, picture = self.video.retrieve()
            if not found:
                raise OSError("a frame could not be read")
            self._colour = picture
        return self._colour

    def luma(self) -> np.ndarray:
        return cv2.cvtColor(self.colour(), cv2.COLOR_BGR2GRAY)

    def kept(self) -> Frame:
        self.colour()
        self.video = None
        return self


class Frames:
    """The frames of a video from ``start`` seconds on, with PyAV. ``hardware``: try the graphics card's decoder."""

    def __init__(self, path: Path, threads: int = 0, hardware: bool = True) -> None:
        import av
        self.path, self.threads = Path(path), threads
        self.decoder = ""  # The graphics card's decoder used, or "" for the processor.
        self.box = None
        for device in (devices() if hardware else ()) + ("",):
            try:
                self._open(device)
                return
            except (av.FFmpegError, OSError, ValueError):
                self.close()
                if not device:
                    raise

    def _open(self, device: str) -> None:
        import av
        from av.codec.hwaccel import HWAccel
        how = {"hwaccel": HWAccel(device_type=device, allow_software_fallback=True)} if device else {}
        self.box = av.open(str(self.path), **how)
        self.stream = self.box.streams.video[0]
        if not device:
            self.stream.thread_type, self.stream.thread_count = "AUTO", self.threads
        self.base = self.stream.time_base
        self.zero = self.stream.start_time or 0
        first = next(self.box.decode(self.stream))  # A decoder that refuses the stream says so here,
        if device and not self.stream.codec_context.is_hwaccel:
            raise ValueError(f"{device} does not decode {self.path.name}")  # or by giving it to the processor.
        self.decoder = device
        self.turns = round(first.rotation / 90) % 4 if first.rotation else 0
        self.sampling = _sampling(first.format.name)
        self._rewind()

    def _rewind(self) -> None:
        self.box.seek(self.zero, stream=self.stream)

    def _time(self, frame) -> float | None:
        at = frame.pts if frame.pts is not None else frame.best_effort_timestamp
        return None if at is None else float((at - self.zero) * self.base)

    def read(self, start: float = 0.0) -> Iterator[Frame]:
        if start > 0:
            self.box.seek(self.zero + int(max(0.0, start - 1.0) / self.base), stream=self.stream)
        frames = self.box.decode(self.stream)
        if start > 0:
            first = next((f for f in frames if self._time(f) is not None), None)
            if first is None or self._time(first) > start:
                self._rewind()  # It cannot jump there: read up to it.
                frames = self.box.decode(self.stream)
            else:
                frames = itertools.chain([first], frames)
        for frame in frames:
            at = self._time(frame)
            if at is not None and at >= start:
                yield _Decoded(frame, at, self.turns)

    def near(self, at: float) -> Frame | None:
        """The key frame at or before ``at`` seconds: one frame decoded, not all those up to it."""
        self.box.seek(self.zero + int(max(0.0, at) / self.base), stream=self.stream)
        for frame in self.box.decode(self.stream):
            if self._time(frame) is not None:
                return _Decoded(frame, self._time(frame), self.turns)
        return None

    def close(self) -> None:
        if self.box is not None:
            self.box.close()
            self.box = None


class Captured:
    """The frames of a video from ``start`` seconds on, with OpenCV (or the two lenses of an Insta360 recording)."""

    decoder = ""
    sampling = cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420

    def __init__(self, path: Path, threads: int = 0, opener=None) -> None:
        from engine.survey.video import _open
        self.path, self.threads, self.opener = Path(path), threads, opener or _open
        self.video = self.opener(self.path, threads)
        if not self.video.isOpened():
            raise ValueError(f"{self.path.name} cannot be read as a video")

    def read(self, start: float = 0.0) -> Iterator[Frame]:
        video = self.video
        if start > 0:
            video.set(cv2.CAP_PROP_POS_MSEC, max(0.0, start * 1000 - 1000))
        found = video.grab()
        if start > 0 and (not found or video.get(cv2.CAP_PROP_POS_MSEC) / 1000 > start):
            video.release()  # It cannot jump there: read up to it.
            video = self.video = self.opener(self.path, self.threads)
            found = video.grab()
        while found:
            at = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if at >= start:
                yield _Retrieved(video, at)
            found = video.grab()

    def near(self, at: float) -> Frame | None:
        """The frame at ``at`` seconds."""
        return next(iter(self.read(at)), None)

    def close(self) -> None:
        self.video.release()


def devices() -> tuple[str, ...]:
    """The graphics card's decoders this computer has, in the order they are asked; none unless
    ``AERTAK_VIDEO_HARDWARE=1``."""
    if os.environ.get("AERTAK_VIDEO_HARDWARE") != "1":
        return ()
    try:
        from av.codec.hwaccel import hwdevices_available
        there = set(hwdevices_available())
    except Exception:  # An FFmpeg built without them.
        return ()
    return tuple(d for d in HARDWARE.get(sys.platform, ()) if d in there)


def _sampling(pixels: str) -> int:
    """How a JPEG keeps the colour: as finely as the video has it, no finer."""
    if pixels.startswith(_FULL):
        return cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444
    if pixels.startswith(_HALF_HIGH) or not pixels.startswith(("yuv422", "yuvj422", "nv16", "nv61", "p210", "p216")):
        return cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420
    return cv2.IMWRITE_JPEG_SAMPLING_FACTOR_422


def open_frames(path: Path, threads: int = 0, hardware: bool = True):
    """The best reader there is for the video at ``path``."""
    from engine.survey import gopro360, insta360
    path = Path(path)
    if path.suffix.lower() == gopro360.SUFFIX:
        return gopro360.Frames(path, threads, hardware)
    if path.suffix.lower() != insta360.SUFFIX:
        try:
            return Frames(path, threads, hardware)
        except Exception:  # PyAV is not there, or cannot open it: OpenCV may.
            pass
    return Captured(path, threads)

