"""Where the studio keeps its own settings (not the projects): ``~/.aertak``."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

HOME = Path(os.environ.get("AERTAK_HOME") or Path.home() / ".aertak")
ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "projects": str(Path.home() / "Aertak Projects"),
    "last_folder": "",
    "at_once": "smart",
    "web": False,
    "port": 8870,
    "free_noise": False,
    "basemap": "osm",
    "region_points": 90,
    "gpu_api": "auto",  # "vulkan", "d3d12" or "metal": the graphics API every step runs on; auto: one that works.
    "gpu": "",  # The GPU's name; empty: a dedicated GPU before an integrated one.
    "live_view": "",  # Show the model while it trains, "on" or "off"; empty: on, but a small GPU asks first.
    "update_check": True,  # Look for a newer version on opening and offer to install it.
    "text_size": 100,  # Percent of the display scale, 80 to 200, for Studio's whole interface.
    "theme": "dark",  # Studio's colours: "dark", "light", or "system".
    "tutorial_seen": False,  # The tour opens by itself until it is finished or skipped.
    "video_card": False,  # Decode videos with the graphics card's decoder: frees the processor, exact only on an idle card.
}
GPU_APIS = ("vulkan", "d3d12", "metal")
GPU_CHOICES = ("auto", *GPU_APIS)


def write_json(path: Path, data) -> None:
    """Write ``data`` so that a reader never sees half of it."""
    from engine.survey.engine import replace_file
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")  # Two threads may save at once.
    tmp.write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")
    if not replace_file(tmp, path):
        tmp.unlink(missing_ok=True)
        raise PermissionError(f"{path} is in use by another program")


def read_json(path: Path, default=None):
    for _ in range(3):
        try:
            return json.loads(path.read_text(encoding="utf-8-sig"))  # A BOM, as PowerShell 5 writes.
        except PermissionError:
            continue
        except (OSError, ValueError):
            break
    return default


def swap(new: Path, old: Path, patience: float = 10.0) -> None:
    """Put ``new`` in the place of ``old``, which another program may be reading just now."""
    until = time.time() + patience
    while True:
        try:
            os.replace(new, old)
            return
        except PermissionError:
            if time.time() > until:
                raise
            time.sleep(0.1)


def installed() -> bool:
    """A copy from the Windows installer or the Mac app, not a checkout."""
    return (ROOT / "Uninstall.exe").is_file() or (sys.platform == "darwin" and (ROOT / "runtime" / "id.txt").is_file())


def work_dir() -> Path:
    """Where the programs run, and so where they write logs/, outputs/ and .stbn/: the checkout, or for an
    installed copy (whose folder must not change) the settings folder."""
    if installed():
        HOME.mkdir(parents=True, exist_ok=True)
        return HOME
    return ROOT


def gpu_api() -> str:
    """The graphics API to run on; also points the engine at the chosen GPU (``AERTAK_GPU``)."""
    s = settings()
    if s.get("gpu"):
        os.environ["AERTAK_GPU"] = str(s["gpu"])
    if s["gpu_api"] == "auto":
        from aertak import gpucheck
        return gpucheck.chosen()
    if s["gpu_api"] in GPU_APIS:
        return s["gpu_api"]
    from engine.backend.compute.device import default_backend
    return default_backend()


_VIDEO_HARDWARE = os.environ.get("AERTAK_VIDEO_HARDWARE")  # Set before Aertak started: it wins over the setting.


def video_decoder() -> None:
    """Tell the video import, which runs in processes of its own, whether to ask the graphics card's decoder."""
    if _VIDEO_HARDWARE is None:
        os.environ["AERTAK_VIDEO_HARDWARE"] = "1" if settings()["video_card"] else "0"


def settings() -> dict:
    file = HOME / "settings.json"
    saved = read_json(file)
    if saved is None:
        # A file that cannot be read is left alone: closing the tour would write over it.
        return {**DEFAULTS, "tutorial_seen": file.exists()}
    # The installer writes a file with only the projects folder. One with more, from before the tour, has been used.
    return {**DEFAULTS, "tutorial_seen": bool(saved.keys() - {"projects"}), **saved}


def change(**values) -> dict:
    unknown = [k for k in values if k not in DEFAULTS]
    if unknown:
        raise ValueError(f"unknown setting {unknown[0]}")
    new = {**settings(), **values}
    write_json(HOME / "settings.json", new)
    return new
