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


def beside_model(model_path: Path) -> Path:
    """Where a model file's record is kept: named after the model, as several models may share a folder."""
    return Path(model_path).with_suffix(".appearance.json")


def write_appearance(record: dict, run_dir: Path, path: Path | None = None) -> Path:
    path = Path(path) if path is not None else Path(run_dir) / FILE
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


def _summary(names: list[str], params: np.ndarray, colour: str) -> dict:
    """The record's summary of these photos, as :func:`appearance_record` writes it."""
    params = np.asarray(params, np.float64).reshape(-1, isp.PARAMS)
    exposure = params[:, isp.EXPOSURE] if len(params) else np.zeros(1)
    chroma = np.linalg.norm(params[:, isp.CHROMA], axis=1) if len(params) else np.zeros(0)
    largest = [names[i] for i in np.argsort(-chroma)[:5]] if colour == isp.CHROMA_MODEL else []
    return {
        "exposure_std_stops": float(np.std(exposure)),
        "exposure_min_stops": float(np.min(exposure)),
        "exposure_max_stops": float(np.max(exposure)),
        "largest_chroma": largest,
    }


def merge_appearance(records: list[dict]) -> dict | None:
    """One record for the tiles of a survey. A photo trained in several tiles keeps the entry of the tile
    that visited it most (the first on a tie). The tiles must share the gauge and the colour model: when
    they do not, the first tile's record is kept as it is, marked ``"mixed": True``. None without a record."""
    records = [r for r in records if isinstance(r, dict) and isinstance(r.get("photos"), list)]
    if len(records) < 2:
        return records[0] if records else None
    first = records[0]
    if any(r.get("gauge") != first.get("gauge") or r.get("colour") != first.get("colour") for r in records[1:]):
        return {**first, "mixed": True}
    kept: dict[str, dict] = {}
    for record in records:
        for photo in record["photos"]:
            name = photo.get("name") if isinstance(photo, dict) else None
            if name is None:
                continue
            if name not in kept or int(photo.get("visits", 0)) > int(kept[name].get("visits", 0)):
                kept[name] = photo
    names = list(kept)
    params = np.zeros((len(names), isp.PARAMS))
    for row, name in zip(params, names):
        row[:] = photo_params({"photos": [kept[name]]}, name)
    return {**first, "response": any(bool(r.get("response")) for r in records),
            "photos": [kept[name] for name in names], "tiles": len(records),
            "summary": _summary(names, params, first.get("colour"))}


def copy_next_to_model(run_dir: Path | list[Path], model_path: Path) -> Path | None:
    """``appearance.json`` of a training run, or the merged records of several (a survey's tiles), written
    beside the model file (``<model>.appearance.json``) so the viewer finds it with the model. Replaces an older one there; None, and
    nothing written, when no run has a record."""
    run_dirs = [run_dir] if isinstance(run_dir, (str, Path)) else list(run_dir)
    record = merge_appearance([read_appearance(Path(d) / FILE) for d in run_dirs])
    if record is None:
        return None
    return write_appearance(record, Path(model_path).parent, beside_model(model_path))


def photo_params(record: dict, name: str) -> np.ndarray | None:
    """The 12 ISP parameters of one photo, as used in training; None when the photo was not trained."""
    for photo in record.get("photos", []):
        if photo.get("name") == name:
            values = np.zeros(isp.PARAMS, np.float32)
            row = np.asarray(photo.get("params", []), np.float32)[:isp.PARAMS]
            values[:len(row)] = row
            return values
    return None


# ---------------------------------------------------------------- where each photo's ISP begins (#75, #78)

EXIF_REACH = 2.0  # Stops around the median: an HDR or strongly tone-mapped photo's EXIF says little.


def params_for_gains(stops: np.ndarray, colour: str) -> np.ndarray:
    """The 12 ISP parameters of a per-channel gain in stops (exposure and white balance, no tone change).
    In the chroma model the exposure is the mean gain, which the homography's kept intensity leaves to it."""
    g = np.asarray(stops, np.float64).reshape(3)
    params = np.zeros(isp.PARAMS)
    if colour == isp.CHROMA_MODEL:
        params[isp.EXPOSURE] = np.log2(np.mean(np.exp2(g)))
        params[isp.CHROMA] = isp.latents_for_gains(g)
    else:
        params[isp.EXPOSURE] = g.mean()
        params[1], params[2] = g[0] - g.mean(), g[2] - g.mean()
    return params


def _anchor(start: np.ndarray, gauge: str) -> np.ndarray:
    """The mean of the starts in the ISP's gauge: with it as the anchor, every photo begins exactly at its
    start, and the canonical model keeps the appearance the starts average to."""
    anchor = start.mean(axis=0)
    if gauge == "gain" and len(start):
        anchor[isp.EXPOSURE] = np.log2(np.mean(np.exp2(start[:, isp.EXPOSURE])))
    return anchor


def start_params(scene_dir: Path, image_dir: Path, names: list[str], mode: str, colour: str, gauge: str,
                 log=print) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """Where the ISP of each of ``names`` begins, the anchor of its centred values, and where they came from.

    ``mode`` "anchor": every photo begins at the mean of the survey-wide photometric solve over ``names``
    (``appearance-prior.json`` beside the scene, written by the alignment of a tiled survey and copied into each
    tile), which also anchors the run, so a tile keeps the survey's appearance (#78) while each photo's own ISP
    is learned from there; neutral when there is none, as for a single training (measured the same on Charlie,
    Papi and Paestum), or when the solve is not good enough. "solve": each photo begins at its own gains from
    the solve (solved now from the scene's points when there is no file), else as "exif": the cameras' own
    exposures (#75), centred
    and clamped to ``EXIF_REACH`` stops around their median. "off": neutral.

    "solve" starts are measured worse: the solve gives each photo one gain for the light its points send it,
    some of which depends on the direction; started there, the ISP keeps it and the splats never learn it
    (Charlie, raw held-out PSNR 0.3 dB lower)."""
    from engine.survey import appearance as survey
    if mode == "off" or not names:
        return None, None, "neutral"
    if mode in ("anchor", "solve"):
        path = Path(scene_dir) / survey.PRIOR_FILE
        prior = survey.read(path)
        how = "the survey's photometric solve"
        if prior is None and mode == "anchor":
            return None, None, "neutral (one training: no survey-wide solve to share)"
        if prior is None and (Path(scene_dir) / "sparse").is_dir():
            try:
                prior = survey.solve(scene_dir)
                how = "a photometric solve of the scene"
            except Exception as error:                   # noqa: BLE001 - the EXIF start remains
                log(f"[appearance] no photometric solve: {type(error).__name__}: {error}")
        if prior is not None and prior.usable:
            known = sum(n in prior.photos for n in names)
            if known:
                start = np.stack([params_for_gains(g, colour) for g in prior.gains(names)])
                anchor = _anchor(start, gauge)
                said = f"{known} of {len(names)} photos (median residual {prior.residual_stops:.3f} stops)"
                if mode == "anchor":
                    return np.tile(anchor, (len(names), 1)), anchor, f"the mean of {how}, {said}"
                return start, anchor, f"{how}, {said}"
        elif prior is not None:
            log(f"[appearance] {prior.summary()}")
        if mode == "anchor":
            return None, None, "neutral (no photometric solve to anchor to)"
    exposures = np.array([survey.exif_exposure(Path(image_dir) / n) for n in names], dtype=object)
    known = np.array([e is not None for e in exposures])
    if not known.any():
        return None, None, "neutral (no EXIF exposure)"
    values = np.array([float(e) if e is not None else np.nan for e in exposures])
    median = float(np.nanmedian(values))
    centred = np.where(known, np.clip(values - median, -EXIF_REACH, EXIF_REACH), 0.0)
    start = np.zeros((len(names), isp.PARAMS))
    start[:, isp.EXPOSURE] = centred
    return start, None, f"the cameras' exposures, {int(known.sum())} of {len(names)} photos"
