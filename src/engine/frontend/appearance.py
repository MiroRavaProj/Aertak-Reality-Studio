# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Each photo's appearance as training fitted it, kept after training (#75): ``appearance.json``.

The per-photo ISP maps the canonical model to how one photo saw it: exposure, colour and tone. Its
parameters are written centred, exactly as the ISP used them, so the viewer can show the model "as photo
37 saw it", tiles can compare what they learned for the same photo (#78), and the fitted exposures stay as
a diagnostic."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from engine.common import isp

FILE = "appearance.json"
VERSION = 1


def appearance_record(ppisp, names: list[str]) -> dict:
    """The record of a training's ISP; ``names`` are the photos of its views, in order."""
    fitted = ppisp.appearance()
    params, visits = np.asarray(fitted["params"], np.float64), fitted["visits"]
    config = ppisp.config
    exposure = params[:, isp.EXPOSURE] if len(params) else np.zeros(1)
    chroma = np.linalg.norm(params[:, isp.CHROMA], axis=1) if len(params) else np.zeros(0)
    largest = [names[i] for i in np.argsort(-chroma)[:5]] if config.colour == isp.CHROMA_MODEL else []
    return {
        "version": VERSION,
        "gauge": config.gauge,
        "colour": config.colour,
        "response": bool(config.response),
        "params": ["exposure", *(f"chroma_{k}" for k in range(8)), "response_r", "response_g", "response_b"],
        "photos": [{"name": name, "params": [round(float(v), 7) for v in row], "visits": int(n)}
                   for name, row, n in zip(names, params, visits)],
        "summary": {
            "exposure_std_stops": float(np.std(exposure)),
            "exposure_min_stops": float(np.min(exposure)),
            "exposure_max_stops": float(np.max(exposure)),
            "largest_chroma": largest,
        },
    }


def write_appearance(record: dict, run_dir: Path) -> Path:
    path = Path(run_dir) / FILE
    fresh = path.with_suffix(".saving")
    fresh.write_text(json.dumps(record, indent=1), encoding="utf-8")
    fresh.replace(path)
    return path


def read_appearance(path: Path) -> dict | None:
    """The record, or None when there is none or it cannot be read (a run before #75 has none)."""
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or not isinstance(record.get("photos"), list):
        return None
    return record


def photo_params(record: dict, name: str) -> np.ndarray | None:
    """The 12 ISP parameters of one photo, as used in training; None when the photo was not trained."""
    for photo in record.get("photos", []):
        if photo.get("name") == name:
            values = np.zeros(isp.PARAMS, np.float32)
            row = np.asarray(photo.get("params", []), np.float32)[:isp.PARAMS]
            values[:len(row)] = row
            return values
    return None
