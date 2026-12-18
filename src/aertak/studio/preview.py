"""A video's frame at the time the window asks for, small, read on a thread of its own."""
from __future__ import annotations

import threading
from pathlib import Path

WIDE = 480  # Pixels of the preview's longest side.
AHEAD = 2.0  # Seconds it reads on to a later time, instead of looking for it.


class Preview:
    """Set ``want`` to a time; ``pixels`` then becomes the frame there (RGBA), and ``at`` its time. Playing is
    moving ``want`` on: the frames are then read one after another."""

    def __init__(self, path: str | Path) -> None:
        self.path, self.want = Path(path), 0.0
        self.pixels, self.at, self.problem = None, -1.0, ""
        self._cond, self._closed = threading.Condition(), False
        threading.Thread(target=self._work, daemon=True, name="aertak-preview").start()

    def show(self, seconds: float) -> None:
        with self._cond:
            if seconds != self.want:
                self.want = seconds
                self._cond.notify()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify()

    def _work(self) -> None:
        import cv2

        from engine.survey.video import _frames
        frames, at, done = None, -1.0, None
        try:
            while True:
                with self._cond:
                    while not self._closed and self.want == done:
                        self._cond.wait()
                    if self._closed:
                        return
                    want = done = self.want
                if frames is None or not at <= want < at + AHEAD:
                    if frames is not None:
                        frames.close()
                    frames = _frames(self.path, want, 2)
                video = None
                for video, at in frames:
                    if at >= want - 0.5 / max(1.0, video.get(cv2.CAP_PROP_FPS)):
                        break
                else:
                    frames = None  # At the end.
                    continue
                found, picture = video.retrieve()
                if found:
                    scale = min(1.0, WIDE / max(picture.shape[:2]))
                    small = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    self.pixels, self.at = cv2.cvtColor(small, cv2.COLOR_BGR2RGBA), at
        except (OSError, ValueError, cv2.error) as error:
            self.problem = str(error)
        finally:
            if frames is not None:
                frames.close()
