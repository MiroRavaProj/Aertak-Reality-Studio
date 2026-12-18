"""A video's frame at the time the window asks for, small, read in a process of its own: in a thread of
Studio's, every call waits for the window's drawing to let go of Python, and the picture falls behind."""
from __future__ import annotations

from pathlib import Path

WIDE = 480  # Pixels of the preview's longest side.
AHEAD = 2.0  # Seconds it reads on to a later time, instead of looking for it.


class Preview:
    """``show`` a time; ``pixels`` then becomes the frame there (RGBA), and ``at`` its time. Playing is
    showing later times: the frames are then read one after another."""

    def __init__(self, path: str | Path) -> None:
        import multiprocessing
        self.path, self.want = Path(path), 0.0
        self._pixels, self._at, self._problem = None, -1.0, ""
        spawn = multiprocessing.get_context("spawn")
        self._conn, theirs = spawn.Pipe()
        spawn.Process(target=_serve, args=(theirs, str(self.path)), daemon=True, name="aertak-preview").start()
        theirs.close()
        self._send(0.0)

    @property
    def pixels(self):
        return self._take()._pixels

    @property
    def at(self) -> float:
        return self._take()._at

    @property
    def problem(self) -> str:
        return self._take()._problem

    def show(self, seconds: float) -> None:
        if seconds != self.want:
            self.want = seconds
            self._send(seconds)

    def close(self) -> None:
        self._send(None)
        self._conn.close()

    def _send(self, seconds: float | None) -> None:
        try:
            self._conn.send(seconds)
        except OSError:  # It has stopped, or was closed: what it said is in problem.
            pass

    def _take(self) -> Preview:
        """Takes the frames the process has read, keeping the last."""
        try:
            while self._conn.poll():
                pixels, self._at, self._problem = self._conn.recv()
                self._pixels = self._pixels if pixels is None else pixels
        except (EOFError, OSError):
            pass
        return self


def _serve(conn, path: str) -> None:
    """In the process: reads the frame at each time asked for, the latest first, and sends it back."""
    import cv2

    from engine.survey.video import _frames
    frames, at = None, -1.0
    try:
        while True:
            want = conn.recv()
            while conn.poll():  # Only the latest time matters.
                want = conn.recv()
            if want is None:
                return
            if frames is None or not at <= want < at + AHEAD:
                if frames is not None:
                    frames.close()
                frames = _frames(Path(path), want, 2)
            for video, at in frames:
                if at >= want - 0.5 / max(1.0, video.get(cv2.CAP_PROP_FPS)):
                    found, picture = video.retrieve()
                    break
            else:  # Past the last frame: show that one.
                frames, found, last = None, False, at
                for video, now in _frames(Path(path), max(0.0, want - 1.0), 2):
                    got, seen = video.retrieve()
                    if got:
                        found, picture, at = True, seen, now
                at = at if found else last
            if found:
                scale = min(1.0, WIDE / max(picture.shape[:2]))
                small = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                conn.send((cv2.cvtColor(small, cv2.COLOR_BGR2RGBA), at, ""))
    except (EOFError, BrokenPipeError):
        pass  # Studio closed the preview.
    except (OSError, ValueError, cv2.error) as error:
        try:
            conn.send((None, -1.0, str(error)))
        except OSError:
            pass
    finally:
        if frames is not None:
            frames.close()
        conn.close()
