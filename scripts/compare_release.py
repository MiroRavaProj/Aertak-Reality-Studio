"""Benchmark a release: one Aertak checkout before, one after, on the same datasets and seeds.

    python scripts/compare_release.py prepare [--data DIR]
    python scripts/compare_release.py run --before REF_OR_FOLDER --after REF_OR_FOLDER --out DIR [options]
    python scripts/compare_release.py report DIR
    python scripts/compare_release.py seed DIR... [--as REF]

``prepare`` copies the benchmark datasets under DIR (default D:\\Aertak Research\\bench\\data) and never writes into
their sources: Charlie (photos and its ready training scene), Papi (photos) and Paestum (unzipped).

``run`` aligns and trains each dataset with each seed, before and after, on Vulkan: the alignment with
scripts/baseline.py's settings (from the photos' GPS, or from the matches when they have none), then balanced
training scored on every 8th photo, which it never trains on (white STBN, fixed seed). Charlie trains on its
reference scene, Papi and Paestum on their own alignment. A checkout is a folder (a clone or a worktree) or a git
ref of this repository, exported under the output folder. Each side runs with its own runtime when it has one,
else with this Python.

Before each run it waits until no other process uses the graphics card; a run that had to share it is marked
shared. It records the alignment's wall time and registered photos, the training's wall time, splats, held-out
PSNR and SSIM, and the peak dedicated video memory of its own processes (Windows' GPU Process Memory counter).
With --repeat it runs the after side's first seed once more to check that the results repeat (times aside):
the same numbers and the same trained model, by the SHA-256 of its .ply (#107). It writes ``results.md`` with
before, after, the difference and PASS or FAIL by the campaign's limits. Finished runs are kept: run again with
the same --out to resume. ``report`` writes results.md again from runs.json.

The before side is usually a release that was already measured, so its runs are kept in a cache
(D:\\Aertak Research\\bench\\cache\\<commit>\\<dataset>-seed<n>.json) and reused: only the after side trains. A
cached run is reused when everything that decides its numbers is the same: the commit, the API, the graphics
card and its driver, the benchmark's settings and the dataset's photos (``cache_key``). A run that shared the
graphics card is never cached. To see that the card still runs at the cached speed, the first cached run is run
again; if its alignment or training time is more than 3% away from the cache, the whole before side runs again
and refreshes the cache. --fresh-before always runs it again. ``seed`` fills the cache from finished benchmarks.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

BENCH = Path(r"D:\Aertak Research\bench")
SOURCES = {
    "charlie": Path(r"D:\Aertak Baseline\charlie-88-v1"),
    "papi": Path(r"D:\Metashape\papi_test\papi_test"),
    "paestum": Path(r"D:\Aertak Datasets\paestum-116-v1.zip"),
    "frana": Path(r"D:\Aertak Baseline\frana-v1\Frana.m4v"),
    "bigsur": Path(r"D:\Datasets\BigSur-360\images"),
}
DATASETS = ("charlie", "papi", "paestum")
# Only when asked (--bigsur), for the 360 groups: 100 real 360 panoramas of 7680 x 3840 (CC BY 4.0).
OPTIONAL_DATASETS = ("bigsur",)
# Run only when asked (--frana), seed 0 only: a video of a large scene, about 6 million splats.
EXTRA_DATASETS = ("frana",)
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".dng"}

# The campaign's limits (PLAN.md rule 9), on the mean over seeds of each dataset.
LIMITS = {"psnr_db": 0.05, "ssim": 0.002, "time_fraction": 0.03, "vram_fraction": 0.05}
# Other processes' GPU use (sum of their busiest engine, percent) that counts as sharing the card.
BUSY_PERCENT = 5.0
QUIET_SECONDS = 15

# The cache of measured runs. CACHE_VERSION changes whenever what a run measures, or how, changes.
CACHE = BENCH / "cache"
CACHE_VERSION = 1
# A cached before side is reused only while the card's speed is within this of the cache's.
DRIFT_FRACTION = 0.03
# The alignment (scripts/baseline.py align) and the training's arguments besides scene, API and seed.
ALIGN_ARGS = ("align",)
TRAIN_ARGS = ("--preset", "balanced", "--downsample", "1", "--eval", "1", "--eval-holdout-stride", "8",
              "--stbn-source", "white", "--no-viewer", "--run-report", "--save-ply")
# The fields of a record that results.md and the verdict use: a cached record must hold them all.
RECORD_FIELDS = ("align_wall_s", "registered", "photos", "train_wall_s", "splats", "psnr", "ssim",
                 "peak_vram_bytes", "model_sha256")


# ---------------------------------------------------------------- data

def prepare(data: Path, frana: bool = False, optional: tuple[str, ...] = ()) -> dict[str, Path]:
    """The datasets' copies under ``data``, made when missing, with those of ``optional`` that are named; the
    sources are only read."""
    data.mkdir(parents=True, exist_ok=True)
    charlie = data / "charlie-88-v1"
    for part in ("photos", "training/scene"):
        _copy_tree(SOURCES["charlie"] / part, charlie / part)
    papi = data / "papi-45"
    _copy_tree(SOURCES["papi"], papi / "photos")
    paestum = data / "paestum-116-v1"
    if not _complete(paestum / "photos", 116):
        with zipfile.ZipFile(SOURCES["paestum"]) as archive:
            members = [m for m in archive.namelist() if m.startswith("paestum-116-v1/") and not m.endswith("/")]
            for member in members:
                target = data / member
                if target.resolve().is_relative_to(data.resolve()) and not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(member) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
    folders = {"charlie": charlie, "papi": papi, "paestum": paestum}
    if "bigsur" in optional:
        folders["bigsur"] = data / "bigsur-100"
        _copy_tree(SOURCES["bigsur"], folders["bigsur"] / "photos")
    if frana:
        folders["frana"] = _prepare_frana(data / "frana")
    for name, folder in folders.items():
        count = len(_photos(folder / "photos"))
        print(f"[data] {name}: {count} photos in {folder / 'photos'}", flush=True)
    return folders


def _prepare_frana(folder: Path, c: Checkout | None = None) -> Path:
    """Frana's photos, taken from the video once by a checkout's import with its Studio's defaults: ``c``'s, kept
    apart for each side and commit (``frana/<side>-<commit>``), so a release that changes the import is measured with
    it; without ``c``, this checkout's, in ``frana`` itself."""
    video = folder / SOURCES["frana"].name
    if not video.is_file() or video.stat().st_size != SOURCES["frana"].stat().st_size:
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SOURCES["frana"], video)
    repo = Path(__file__).resolve().parents[1]
    here = folder / f"{c.side}-{c.commit[:12]}" if c else folder
    photos = here / "photos"
    if _photos(photos):
        return here
    python, src = (c.python, c.folder / "src") if c else (Path(sys.executable), repo / "src")
    work = here / "import"
    shutil.rmtree(work, ignore_errors=True)
    env = dict(os.environ, PYTHONPATH=str(src), AERTAK_HOME=str(work / "home"),
               AERTAK_FEEDBACK_URL="http://127.0.0.1:9/none")
    flags = studio_video_flags(python, env)
    began = time.perf_counter()
    try:
        for command in (["new", "frana", "--in", str(work)], ["add", "frana", str(video), *flags]):
            subprocess.run([str(python), "-m", "aertak.cli", *command], env=env, check=True)
    finally:
        # The commands started a background service for this home: stop it, or it keeps the folder open.
        subprocess.run([str(python), "-m", "aertak.cli", "server", "stop"], env=env, check=False)
    took = time.perf_counter() - began
    taken = [p for p in (work / "frana" / "photos").rglob("*") if p.suffix.lower() in PHOTO_SUFFIXES]
    photos.mkdir(parents=True, exist_ok=True)
    for p in sorted(taken):
        shutil.move(p, photos / p.name)
    shutil.rmtree(work, ignore_errors=True)
    (here / "import.json").write_text(json.dumps({"flags": flags, "photos": len(taken), "seconds": round(took, 1)},
                                                 indent=2), encoding="utf-8")
    print(f"[frana] {c.side if c else 'this checkout'}: {len(taken)} photos from the video in {took:.1f} s "
          f"({' '.join(flags) or 'the command line defaults'})", flush=True)
    return here


# What Studio's import dialog asks for by default, as ``aertak add`` flags: its settings by name.
STUDIO_FLAGS = {"video_rate": "--video-rate", "video_every": "--video-every", "video_blur": "--video-blur",
                "video_repeat": "--video-repeat"}
_STUDIO_DEFAULTS = ("import json\nfrom aertak.studio.ui import StudioPanels as S\n"
                    "print(json.dumps(S._video_settings(S._video_choices())))")


def studio_video_flags(python: Path, env: dict) -> list[str]:
    """The flags that make ``aertak add`` import a video as that checkout's Studio does by default; none (the command
    line's defaults) when its Studio cannot say."""
    try:
        done = subprocess.run([str(python), "-c", _STUDIO_DEFAULTS], env=env, capture_output=True, text=True,
                              timeout=120)
        settings = json.loads(done.stdout.strip().splitlines()[-1]) if done.returncode == 0 else {}
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        settings = {}
    return [x for key, flag in STUDIO_FLAGS.items() if key in settings for x in (flag, f"{settings[key]:g}")]


def _photos(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES) if folder.is_dir() else []


def _complete(folder: Path, count: int) -> bool:
    return len(_photos(folder)) >= count


def _copy_tree(source: Path, target: Path) -> None:
    """Copy files missing in ``target`` or of another size; nothing is ever written in ``source``."""
    if not source.is_dir():
        raise SystemExit(f"{source} is missing")
    for path in source.rglob("*"):
        if path.is_file():
            to = target / path.relative_to(source)
            if not to.exists() or to.stat().st_size != path.stat().st_size:
                to.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, to)


# ---------------------------------------------------------------- checkouts

@dataclass
class Checkout:
    side: str
    folder: Path
    python: Path
    commit: str
    label: str


def checkout(side: str, spec: str, out: Path, python: str) -> Checkout:
    """A folder as it is, or a git ref of this repository exported (git archive) under ``out``."""
    repo = Path(__file__).resolve().parents[1]
    folder = Path(spec)
    if folder.is_dir() and (folder / "src" / "engine").is_dir():
        commit = _git(folder, "rev-parse", "HEAD") or "unknown"
        dirty = " (with uncommitted changes)" if _git(folder, "status", "--porcelain", "--untracked-files=no") else ""
        label = f"{folder.name} {commit[:9]}{dirty}"
    else:
        commit = _git(repo, "rev-parse", f"{spec}^{{commit}}")
        if not commit:
            raise SystemExit(f"{spec} is neither an Aertak folder nor a git ref of {repo}")
        folder = out / "checkouts" / f"{re.sub(r'[^A-Za-z0-9._-]', '_', spec)}-{commit[:9]}"
        if not (folder / "src" / "engine").is_dir():
            folder.mkdir(parents=True, exist_ok=True)
            archive = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", commit],
                                     capture_output=True, check=True).stdout
            import io
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                tar.extractall(folder, filter="data")
        label = f"{spec} {commit[:9]}"
    own = folder / "runtime" / "python" / "python.exe"
    chosen = Path(python) if python else own if own.is_file() else Path(sys.executable)
    return Checkout(side, folder, chosen, commit, label)


def _git(folder: Path, *args: str) -> str:
    try:
        done = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


# ---------------------------------------------------------------- the graphics card

class GpuCounters:
    """Windows' per-process GPU counters (PDH): dedicated memory and engine utilization.

    nvidia-smi reports no per-process memory under WDDM, so the GPU Process Memory counter is read instead."""

    _MORE_DATA = 0x800007D2

    def __init__(self) -> None:
        self.ok = False
        if os.name != "nt":
            return
        try:
            self._pdh = ctypes.WinDLL("pdh")
            self._query = ctypes.c_void_p()
            if self._pdh.PdhOpenQueryW(None, None, ctypes.byref(self._query)):
                return
            self._memory = self._add(r"\GPU Process Memory(*)\Dedicated Usage")
            self._engines = self._add(r"\GPU Engine(*)\Utilization Percentage")
            self._pdh.PdhCollectQueryData(self._query)
            self.ok = self._memory is not None and self._engines is not None
        except OSError:
            self.ok = False

    def _add(self, path: str):
        counter = ctypes.c_void_p()
        failed = self._pdh.PdhAddEnglishCounterW(self._query, path, None, ctypes.byref(counter))
        return None if failed else counter

    def _values(self, counter, large: bool) -> list[tuple[str, float]]:
        from ctypes import wintypes

        class Value(ctypes.Union):
            _fields_ = [("long", ctypes.c_long), ("double", ctypes.c_double), ("large", ctypes.c_longlong)]

        class Formatted(ctypes.Structure):
            _fields_ = [("status", wintypes.DWORD), ("value", Value)]

        class Item(ctypes.Structure):
            _fields_ = [("name", ctypes.c_wchar_p), ("value", Formatted)]
        size, count = wintypes.DWORD(0), wintypes.DWORD(0)
        fmt = 0x400 if large else 0x200       # PDH_FMT_LARGE, PDH_FMT_DOUBLE
        found = self._pdh.PdhGetFormattedCounterArrayW(counter, fmt, ctypes.byref(size), ctypes.byref(count), None)
        if found & 0xFFFFFFFF != self._MORE_DATA:
            return []
        buffer = (ctypes.c_byte * size.value)()
        if self._pdh.PdhGetFormattedCounterArrayW(counter, fmt, ctypes.byref(size), ctypes.byref(count), buffer):
            return []
        items = ctypes.cast(buffer, ctypes.POINTER(Item))
        return [(items[i].name, float(items[i].value.value.large if large else items[i].value.value.double))
                for i in range(count.value)]

    def sample(self) -> tuple[dict[int, int], dict[int, float]]:
        """Dedicated bytes and the busiest engine's percent, per process."""
        if not self.ok:
            return {}, {}
        self._pdh.PdhCollectQueryData(self._query)
        return per_process_memory(self._values(self._memory, True)), per_process_busy(self._values(self._engines,
                                                                                                    False))


def per_process_memory(values: list[tuple[str, float]]) -> dict[int, int]:
    """Instance names are pid_<pid>_luid_..._phys_<n>; a process's adapters are added."""
    out: dict[int, int] = {}
    for name, value in values:
        found = re.match(r"pid_(\d+)_", name)
        if found:
            out[int(found[1])] = out.get(int(found[1]), 0) + int(value)
    return out


def per_process_busy(values: list[tuple[str, float]]) -> dict[int, float]:
    """Instance names are pid_<pid>_luid_..._eng_<n>_engtype_<kind>; a process's busiest engine counts."""
    out: dict[int, float] = {}
    for name, value in values:
        found = re.match(r"pid_(\d+)_", name)
        if found:
            out[int(found[1])] = max(out.get(int(found[1]), 0.0), float(value))
    return out


def descendants(root: int) -> set[int]:
    """``root`` and every process it started, from a Toolhelp snapshot."""
    if os.name != "nt":
        return {root}
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD),
                    ("heap", ctypes.c_size_t), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
                    ("parent", wintypes.DWORD), ("priority", ctypes.c_long), ("flags", wintypes.DWORD),
                    ("exe", ctypes.c_wchar * 260)]
    kernel = ctypes.windll.kernel32
    kernel.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    snapshot = kernel.CreateToolhelp32Snapshot(0x2, 0)
    parents: dict[int, int] = {}
    entry = Entry()
    entry.size = ctypes.sizeof(Entry)
    more = kernel.Process32FirstW(ctypes.c_void_p(snapshot), ctypes.byref(entry))
    while more:
        parents[int(entry.pid)] = int(entry.parent)
        more = kernel.Process32NextW(ctypes.c_void_p(snapshot), ctypes.byref(entry))
    kernel.CloseHandle(ctypes.c_void_p(snapshot))
    family, grew = {root}, True
    while grew:
        grew = False
        for pid, parent in parents.items():
            if parent in family and pid not in family:
                family.add(pid)
                grew = True
    return family


def others_busy(busy: dict[int, float], own: set[int]) -> float:
    """Percent of the graphics card that other processes keep busy (their busiest engines, added)."""
    return sum(v for pid, v in busy.items() if pid not in own and pid != 0 and pid != 4)


def wait_for_quiet(counters: GpuCounters, limit_s: float) -> tuple[bool, float]:
    """Wait until no other process has used the card for QUIET_SECONDS; False if it never got quiet."""
    if not counters.ok:
        return True, 0.0
    start = time.monotonic()
    quiet_since = time.monotonic()
    told = False
    mine = {os.getpid()}
    while time.monotonic() - start < limit_s:
        _, busy = counters.sample()
        load = others_busy(busy, mine)
        if load > BUSY_PERCENT:
            quiet_since = time.monotonic()
            if not told:
                users = ", ".join(f"{pid} ({v:.0f}%)" for pid, v in sorted(busy.items(), key=lambda x: -x[1])[:4])
                print(f"[gpu] waiting: other processes use the graphics card: {users}", flush=True)
                told = True
        elif time.monotonic() - quiet_since >= QUIET_SECONDS:
            return True, time.monotonic() - start
        time.sleep(1.0)
    return False, time.monotonic() - start


@dataclass
class Watch:
    """Samples a running process: its family's dedicated memory, and the others' GPU use."""
    counters: GpuCounters
    pid: int
    peak_bytes: int = 0
    other_samples: list[float] = field(default_factory=list)
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None

    def start(self) -> Watch:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        family, next_family = {self.pid}, 0.0
        while not self._stop.is_set():
            if time.monotonic() >= next_family:
                family = descendants(self.pid) | {self.pid}
                next_family = time.monotonic() + 2.0
            memory, busy = self.counters.sample()
            self.peak_bytes = max(self.peak_bytes, sum(memory.get(pid, 0) for pid in family))
            self.other_samples.append(others_busy(busy, family | {os.getpid()}))
            self._stop.wait(0.25)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    @property
    def shared(self) -> bool:
        """Others kept the card more than lightly busy: on average, or for three seconds in a row."""
        s = self.other_samples
        if not s:
            return False
        run = longest = 0
        for v in s:
            run = run + 1 if v > 4 * BUSY_PERCENT else 0
            longest = max(longest, run)
        return sum(s) / len(s) > BUSY_PERCENT or longest >= 12


# ---------------------------------------------------------------- one run

class Progress:
    """One line per run for whoever follows the benchmark: which run, and how far its training is."""

    STEP = re.compile(r"^iter (\d+): train step done")
    FOLDER = re.compile(r"^\[diagnostics\] run folder: (.+)$")

    def __init__(self, label: str = "") -> None:
        self.label = label
        self.folder: Path | None = None
        self.total = 0
        self.shown = -1

    def say(self, what: str) -> None:
        if self.label:
            print(f"{self.label}: {what}", flush=True)

    def read(self, line: str) -> None:
        """The trainer's step lines, shown every 10% of its steps (the total from its config.json)."""
        if not self.label:
            return
        found = self.FOLDER.match(line)
        if found:
            self.folder = Path(found[1].strip())
            return
        found = self.STEP.match(line)
        if not found:
            return
        step = int(found[1])
        if not self.total and self.folder is not None:
            try:
                self.total = int(json.loads((self.folder / "config.json").read_text(encoding="utf-8"))["iters"])
            except (OSError, ValueError, KeyError, TypeError):
                self.total = -1
        if self.total > 0:
            tenth = 10 * step // self.total
            if tenth > self.shown:
                self.shown = tenth
                self.say(f"step {step}/{self.total} ({100 * step // self.total}%)")


def run_logged(command: list[str], cwd: Path, env: dict, log: Path, counters: GpuCounters,
               progress: Progress | None = None) -> tuple[int, float, Watch]:
    """Run ``command``, its output to ``log`` and the screen; its exit code, wall time and watch."""
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with open(log, "w", encoding="utf-8") as sink, subprocess.Popen(
            command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace") as process:
        watch = Watch(counters, process.pid).start()
        try:
            for line in process.stdout:
                sink.write(line)
                if progress is not None:
                    progress.read(line)
                if line.startswith(("[run-report]", "[memory]")) or "aligned" in line or "Error" in line:
                    print("    " + line.rstrip(), flush=True)
        except KeyboardInterrupt:
            process.kill()
            raise
        finally:
            watch.stop()
    return process.returncode, time.perf_counter() - start, watch


def environment(c: Checkout, home: Path) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(c.folder / "src")
    env["AERTAK_HOME"] = str(home)
    env["AERTAK_FEEDBACK_URL"] = "http://127.0.0.1:9/none"
    env["AERTAK_NO_UPDATE_CHECK"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def one_run(c: Checkout, dataset: str, folder: Path, seed: int, where: Path, api: str, counters: GpuCounters,
            wait_s: float, progress: Progress | None = None) -> dict:
    """Align ``dataset``, then train (Charlie on its reference scene, the others on this alignment)."""
    done = where / "run.json"
    if done.is_file():
        return json.loads(done.read_text(encoding="utf-8"))
    if where.exists():
        shutil.rmtree(where)          # an unfinished run of ours: start it again from nothing
    where.mkdir(parents=True)
    env = environment(c, where / "home")
    record: dict = {"side": c.side, "commit": c.commit, "label": c.label, "dataset": dataset, "seed": seed,
                    "api": api, "shared": False}

    quiet, waited = wait_for_quiet(counters, wait_s)
    record["waited_s"] = round(waited, 1)
    record["shared"] |= not quiet
    align = where / "align"
    progress = progress or Progress()
    progress.say("aligning")
    code, wall, watch = run_logged([str(c.python), str(c.folder / "scripts" / "baseline.py"), *ALIGN_ARGS,
                                    str(folder / "photos"), str(align), "--api", api],
                                   where, env, where / "align.log", counters)
    if code:
        raise SystemExit(f"the alignment failed ({c.side}, {dataset}, seed {seed}): see {where / 'align.log'}")
    result = json.loads((align / "result.json").read_text(encoding="utf-8"))
    record.update(align_wall_s=wall, registered=int(result["registered"]), photos=int(result["photos"]),
                  points=int(result.get("points", 0)), aligner=result.get("aligner", ""),
                  align_vram_bytes=watch.peak_bytes, align_timings=result.get("timings", {}))
    record["shared"] |= watch.shared

    scene = folder / "training" / "scene" if dataset == "charlie" else align / "_survey" / "scene"
    if not (scene / "sparse").is_dir():
        raise SystemExit(f"no scene to train on in {scene}")
    quiet, waited = wait_for_quiet(counters, wait_s)
    record["waited_s"] += round(waited, 1)
    record["shared"] |= not quiet
    train = where / "train"
    train.mkdir()
    env["AERTAK_RUN_DIR"] = str(train / "runs")
    command = [str(c.python), "-m", "engine.frontend.app", "--scene", str(scene), "--backend", api,
               *TRAIN_ARGS, "--seed", str(seed), "--stbn-seed", str(seed)]
    progress.say("training")
    code, wall, watch = run_logged(command, train, env, where / "train.log", counters, progress)
    text = (where / "train.log").read_text(encoding="utf-8")
    found = re.search(r"^\[run-report\].*-> (.+)$", text, re.MULTILINE)
    if code or not found:
        raise SystemExit(f"the training failed ({c.side}, {dataset}, seed {seed}): see {where / 'train.log'}")
    report = json.loads(Path(found[1].strip()).read_text(encoding="utf-8"))
    shutil.copyfile(found[1].strip(), where / "run_report.json")
    record["model_sha256"] = _model_digest(Path(found[1].strip()).parent / "output.ply")
    record.update(train_wall_s=float(report["timing"]["train_wall_s"]), train_process_s=wall,
                  splats=int(report["model"]["n_gaussians"]), psnr=float(report["quality"]["psnr_srgb"]),
                  ssim=float(report["quality"]["ssim_srgb"]), test_views=int(report["quality"]["n_test_views"]),
                  # Each photo's colour taken out (#73); not in runs of versions before it.
                  psnr_cc=report["quality"].get("psnr_cc"), ssim_cc=report["quality"].get("ssim_cc"),
                  psnr_isp=report["quality"].get("psnr_isp"),
                  allocated_mb=float(report["memory"]["total_mb"]), train_vram_bytes=watch.peak_bytes)
    record["shared"] |= watch.shared
    record["peak_vram_bytes"] = max(record["align_vram_bytes"], record["train_vram_bytes"])
    done.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def _model_digest(ply: Path) -> str:
    """The SHA-256 of the trained model, which is then deleted: only the digest is kept."""
    if not ply.is_file():
        return ""
    digest = hashlib.sha256()
    with ply.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    ply.unlink()
    return digest.hexdigest()


# ---------------------------------------------------------------- the cache of measured runs

def gpu_identity() -> dict:
    """The graphics card's name and driver; empty when they cannot be read (then nothing is cached)."""
    try:
        done = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    lines = [line for line in done.stdout.splitlines() if line.strip()] if done.returncode == 0 else []
    if len(lines) != 1:
        return {}                     # none, or several cards: which one ran is not known
    name, _, driver = lines[0].rpartition(",")
    return {"name": name.strip(), "driver": driver.strip()}


def dataset_fingerprint(folder: Path) -> str:
    """The photos' names and sizes, hashed: a dataset copied again, or Frana imported again, is the same only
    when its photos are."""
    digest = hashlib.sha256()
    for p in _photos(folder / "photos"):
        digest.update(f"{p.name}\0{p.stat().st_size}\n".encode())
    return digest.hexdigest()


def cache_key(commit: str, dataset: str, seed: int, api: str, gpu: dict, fingerprint: str) -> dict:
    """What decides a run's numbers. A cached run is reused only when its key is equal to this."""
    return {"cache_version": CACHE_VERSION, "commit": commit, "dataset": dataset, "seed": int(seed), "api": api,
            "gpu": dict(gpu), "align_args": list(ALIGN_ARGS), "train_args": list(TRAIN_ARGS),
            "photos": fingerprint}


def cache_path(key: dict, root: Path | None = None) -> Path:
    return (root or CACHE) / key["commit"] / f"{key['dataset']}-seed{key['seed']}.json"


def cacheable(record: dict, key: dict | None) -> bool:
    return (key is not None and bool(key["gpu"]) and not record.get("shared") and not record.get("repeat")
            and all(record.get(k) not in (None, "") for k in RECORD_FIELDS))


def cache_store(record: dict, key: dict | None, root: Path | None = None, measured: str = "") -> bool:
    """Keep a run that did not share the card; False when it cannot be kept."""
    if not cacheable(record, key):
        return False
    kept = {k: v for k, v in record.items() if k not in ("cached", "repeat")}
    path = cache_path(key, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"key": key, "measured": measured or time.strftime("%Y-%m-%d"), "record": kept}
    path.write_text(json.dumps(entry, indent=2), encoding="utf-8")
    return True


def cache_load(key: dict | None, root: Path | None = None) -> dict | None:
    """The cached record for ``key``, marked with the date it was measured; None when there is none to reuse."""
    if key is None or not key["gpu"]:
        return None
    path = cache_path(key, root)
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    record = entry.get("record", {})
    if entry.get("key") != key or not cacheable(record, key):
        return None
    return dict(record, cached=entry.get("measured", ""))


def drift(fresh: dict, cached: dict) -> list[str]:
    """How far a fresh run's times are from the cached run's, when more than DRIFT_FRACTION (empty: no drift)."""
    found = []
    for k, name in (("align_wall_s", "alignment"), ("train_wall_s", "training")):
        if float(cached[k]) and abs(float(fresh[k]) / float(cached[k]) - 1) > DRIFT_FRACTION:
            found.append(f"{name} {float(fresh[k]):.1f} s against {float(cached[k]):.1f} s cached")
    return found


# ---------------------------------------------------------------- results

METRICS = (  # key, title, format, which way is better
    ("align_wall_s", "Alignment s", "{:.1f}", "lower"),
    ("registered", "Registered", "{:d}", "higher"),
    ("train_wall_s", "Training s", "{:.1f}", "lower"),
    ("splats", "Splats", "{:,}", None),
    ("psnr", "PSNR dB", "{:.3f}", "higher"),
    ("ssim", "SSIM", "{:.4f}", "higher"),
    ("psnr_cc", "PSNR cc dB", "{:.3f}", "higher"),
    ("ssim_cc", "SSIM cc", "{:.4f}", "higher"),
    ("psnr_isp", "PSNR isp dB", "{:.3f}", "higher"),
    ("peak_vram_bytes", "Peak VRAM MB", "{:,.0f}", "lower"),
)
REPEATED = ("registered", "points", "splats", "psnr", "ssim", "allocated_mb", "model_sha256")


def mean(records: list[dict], key: str) -> float:
    return sum(float(r[key]) for r in records) / len(records)


def shown_mean(records: list[dict], key: str) -> float | None:
    """The mean for the table; None when a run has no value (a version before the score existed)."""
    return None if any(r.get(key) is None for r in records) else mean(records, key)


def verdict(before: list[dict], after: list[dict]) -> list[str]:
    """What fails the campaign's limits on one dataset, from the means over seeds (empty: it passes)."""
    failed = []
    if mean(after, "psnr") < mean(before, "psnr") - LIMITS["psnr_db"]:
        failed.append(f"PSNR {mean(after, 'psnr') - mean(before, 'psnr'):+.3f} dB")
    if mean(after, "ssim") < mean(before, "ssim") - LIMITS["ssim"]:
        failed.append(f"SSIM {mean(after, 'ssim') - mean(before, 'ssim'):+.4f}")
    for key, name in (("align_wall_s", "alignment time"), ("train_wall_s", "training time")):
        if mean(after, key) > mean(before, key) * (1 + LIMITS["time_fraction"]):
            failed.append(f"{name} {100 * (mean(after, key) / mean(before, key) - 1):+.1f}%")
    if mean(after, "registered") < mean(before, "registered"):
        failed.append(f"registered {mean(after, 'registered') - mean(before, 'registered'):+.1f}")
    if mean(after, "peak_vram_bytes") > mean(before, "peak_vram_bytes") * (1 + LIMITS["vram_fraction"]):
        failed.append(f"peak VRAM {100 * (mean(after, 'peak_vram_bytes') / mean(before, 'peak_vram_bytes') - 1):+.1f}%")
    return failed


def repeats(records: list[dict]) -> list[str]:
    """Differences between runs of the same side, dataset and seed, other than times.

    By side, not by commit: a commit made during the benchmark (a checkout folder) must not hide a repeat.
    """
    groups: dict[tuple, list[dict]] = {}
    for r in records:
        groups.setdefault((r["side"], r["dataset"], r["seed"]), []).append(r)
    found = []
    for (_, dataset, seed), runs in sorted(groups.items()):
        commit = runs[-1]["commit"]
        for other in runs[1:]:
            differ = [f"{k} {_short(runs[0].get(k))} vs {_short(other.get(k))}"
                      for k in REPEATED if runs[0].get(k) != other.get(k)]
            same = "identical" + (", the same model byte for byte" if runs[0].get("model_sha256") else "")
            found.append(f"- {dataset}, seed {seed}, {commit[:9]}: " + (same if not differ else
                                                                         "DIFFERENT: " + "; ".join(differ)))
    return found


def _short(value):
    return value[:12] if isinstance(value, str) and len(value) == 64 else value


def _show(key: str, fmt: str, value: float | None) -> str:
    if value is None:
        return ""
    if key == "peak_vram_bytes":
        return fmt.format(value / 2**20)
    if fmt in ("{:d}", "{:,}"):
        return fmt.format(int(round(value)))
    return fmt.format(value)


def _difference(key: str, fmt: str, before: float | None, after: float | None) -> str:
    if before is None or after is None:
        return ""
    delta = after - before
    if key == "peak_vram_bytes":
        return f"{delta / 2**20:+,.0f} ({100 * delta / before:+.1f}%)" if before else ""
    if key in ("align_wall_s", "train_wall_s"):
        return f"{delta:+.1f} ({100 * delta / before:+.1f}%)" if before else ""
    if fmt in ("{:d}", "{:,}"):
        return f"{int(round(delta)):+,}"
    return ("{:+" + fmt[2:]).format(delta)


def write_results(out: Path, records: list[dict], sides: dict[str, str], version: str = "") -> str:
    """results.md: per dataset and seed, before, after and the difference; then the verdict."""
    main = [r for r in records if not r.get("repeat")]
    lines = [f"# Release benchmark{' ' + version if version else ''}", "",
             f"Before: {sides.get('before', '')}  ", f"After: {sides.get('after', '')}  ",
             f"API: {', '.join(sorted({r['api'] for r in records}))}. Times are wall times; the alignment's "
             "includes starting Python. Peak VRAM is the dedicated video memory of our own processes "
             "(Windows' GPU Process Memory counter).", ""]
    lines += [*sides.get("notes", []), ""] if sides.get("notes") else []
    datasets = [d for d in DATASETS + OPTIONAL_DATASETS + EXTRA_DATASETS if any(r["dataset"] == d for r in main)]
    failures: dict[str, list[str]] = {}
    for dataset in datasets:
        lines += [f"## {dataset.capitalize()}", ""]
        if dataset in EXTRA_DATASETS:
            taken = sorted({r["photos"] for r in main if r["dataset"] == dataset})
            lines += [f"{', '.join(map(str, taken))} photos from the video. Seed 0 only; PSNR on every 8th photo.", ""]
        lines += ["| Seed | " + " | ".join(title for _, title, _, _ in METRICS) + " | Shared |",
                  "|---|" + "---|" * len(METRICS) + "---|"]
        rows = {}
        for side in ("before", "after"):
            rows[side] = sorted((r for r in main if r["dataset"] == dataset and r["side"] == side),
                                key=lambda r: r["seed"])
        for side in ("before", "after"):
            for r in rows[side]:
                cells = [_show(k, f, r.get(k)) for k, _, f, _ in METRICS]
                name = f"{side} {r['seed']}" + (f" (cached, {r['cached']})" if r.get("cached") else "")
                lines.append(f"| {name} | " + " | ".join(cells) + f" | {'yes' if r['shared'] else ''} |")
        if rows["before"] and rows["after"]:
            for name, picked in (("before", rows["before"]), ("after", rows["after"])):
                cells = [_show(k, f, shown_mean(picked, k)) for k, _, f, _ in METRICS]
                lines.append(f"| **{name}, mean** | " + " | ".join(cells) + " | |")
            cells = [_difference(k, f, shown_mean(rows["before"], k), shown_mean(rows["after"], k))
                     for k, _, f, _ in METRICS]
            lines.append("| **difference** | " + " | ".join(cells) + " | |")
            failures[dataset] = verdict(rows["before"], rows["after"])
            lines += ["", "PASS" if not failures[dataset] else "FAIL: " + ", ".join(failures[dataset])]
        lines.append("")
    shared = [r for r in records if r["shared"]]
    found = repeats(records)
    if found:
        lines += ["## Repeatability", "",
                  "The same side and seed run again; everything but the times should be identical.", "",
                  *found, ""]
    complete = bool(datasets) and all(d in failures for d in datasets)
    overall = ("PASS" if complete and not any(failures.values()) else
               "FAIL" if any(failures.values()) else "INCOMPLETE")
    lines += ["## Verdict", "",
              f"**{overall}**" + (f" ({len(shared)} of {len(records)} runs shared the graphics card)" if shared
                                  else ""),
              "", f"Limits, on the mean over seeds of each dataset: held-out PSNR at most "
              f"{LIMITS['psnr_db']} dB lower, SSIM at most {LIMITS['ssim']} lower, alignment and training at most "
              f"{100 * LIMITS['time_fraction']:.0f}% slower, no fewer registered photos, peak VRAM at most "
              f"{100 * LIMITS['vram_fraction']:.0f}% higher.",
              "", "PSNR cc and SSIM cc score each held-out render after the quadratic colour fit to its photo "
              "(Mip-NeRF 360); PSNR isp after Aertak's own ISP fitted on the photo's left half, on the right half "
              "(#73). They are shown beside the raw scores and do not enter the verdict; a run of a version "
              "before them has none.", ""]
    text = "\n".join(lines)
    (out / "results.md").write_text(text, encoding="utf-8")
    return text


# ---------------------------------------------------------------- main

def run(a: argparse.Namespace) -> None:
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    if getattr(a, "bigsur", False) and "bigsur" not in a.datasets:
        a.datasets = [*a.datasets, "bigsur"]
    data = prepare(a.data, optional=tuple(d for d in a.datasets if d in OPTIONAL_DATASETS))
    sides = {"before": checkout("before", a.before, out, a.before_python),
             "after": checkout("after", a.after, out, a.after_python)}
    for c in sides.values():
        print(f"[{c.side}] {c.label}: {c.folder}, Python {c.python}", flush=True)
    counters = GpuCounters()
    if not counters.ok:
        print("[gpu] WARNING: the GPU counters cannot be read: no VRAM figures, no waiting for a free card",
              flush=True)
    meta = {"before": sides["before"].label, "after": sides["after"].label, "version": a.version, "notes": []}
    plan = [(seed, dataset, side, False) for seed in a.seeds for dataset in a.datasets for side in ("before", "after")]
    if a.frana:
        plan += [(a.seeds[0], "frana", side, False) for side in ("before", "after")]
        frana = {side: _prepare_frana(a.data / "frana", c) for side, c in sides.items()}
    if a.repeat:
        plan += [(a.seeds[0], dataset, "after", True) for dataset in a.datasets]

    def photos(side: str, dataset: str) -> Path:
        """Frana's photos are each side's own import; the other datasets are the same for both."""
        return frana[side] if dataset == "frana" else data[dataset]

    # The before side from the cache, when it was measured here with the same settings. A folder with
    # uncommitted changes is not its commit, so it is neither read from the cache nor kept in it.
    before = sides["before"]
    gpu = gpu_identity()
    keys: dict[tuple, dict | None] = {}
    if gpu and "uncommitted" not in before.label:
        for seed, dataset, side, again in plan:
            if side == "before":
                keys[(seed, dataset)] = cache_key(before.commit, dataset, seed, a.api, gpu,
                                                  dataset_fingerprint(photos("before", dataset)))
    hits = {} if a.fresh_before else {k: r for k, key in keys.items() if (r := cache_load(key)) is not None}
    if a.fresh_before:
        meta["notes"].append("The before side was run again (--fresh-before), and the cache refreshed.")
    probe = next(((seed, dataset) for seed, dataset, side, _ in plan if side == "before" and (seed, dataset) in hits),
                 None)

    records = []
    checked_ok: set[tuple] = set()    # the speed check, when it passed: the cache keeps its own reference
    measured: dict[tuple, dict] = {}  # the speed check's record, taken again in its place in the plan

    def measure(number: int, seed: int, dataset: str, side: str, again: bool) -> dict:
        where = out / dataset / f"{side}-seed{seed}{'-again' if again else ''}"
        label = f"[run {number}/{len(plan)}] {dataset} seed {seed} {side}{' again' if again else ''}"
        print(label, flush=True)
        record = one_run(sides[side], dataset, photos(side, dataset), seed, where, a.api, counters, a.wait_minutes * 60,
                         Progress(label))
        record["repeat"] = again
        if side == "before" and not again and (seed, dataset) not in hits and (seed, dataset) not in checked_ok:
            cache_store(record, keys.get((seed, dataset)))
        return record

    if probe is not None:
        # The card's speed against the cache's, on one before run.
        cached = hits.pop(probe)
        print(f"[cache] {len(hits) + 1} before runs are cached; checking the card's speed on {probe[1]} "
              f"seed {probe[0]}", flush=True)
        checked_ok.add(probe)
        checked = measure(0, probe[0], probe[1], "before", False)
        measured[probe] = checked
        moved = drift(checked, cached) if not checked["shared"] else ["the check shared the graphics card"]
        if moved:
            print(f"[cache] not reused: {'; '.join(moved)}. The before side runs again.", flush=True)
            meta["notes"].append(f"The cached before side was not reused ({'; '.join(moved)}): it was run again, "
                                 "and the cache refreshed.")
            hits.clear()
            checked_ok.clear()
            cache_store(checked, keys.get(probe))
        else:
            meta["notes"].append(
                f"Before runs marked cached were measured on that date with the same commit, graphics card, driver "
                f"and settings; {probe[1]} seed {probe[0]} was run again and its times are within "
                f"{100 * DRIFT_FRACTION:.0f}% of the cache's.")
    (out / "sides.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    for number, (seed, dataset, side, again) in enumerate(plan, start=1):
        if side == "before" and not again and (seed, dataset) in hits:
            record = dict(hits[(seed, dataset)], side="before", label=before.label, repeat=False)
            print(f"[run {number}/{len(plan)}] {dataset} seed {seed} before: cached, {record['cached']}", flush=True)
        elif side == "before" and not again and (seed, dataset) in measured:
            record = measured[(seed, dataset)]
        else:
            record = measure(number, seed, dataset, side, again)
        records.append(record)
        (out / "runs.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"    {record['registered']}/{record['photos']} aligned in {record['align_wall_s']:.1f} s, "
              f"{record['splats']:,} splats in {record['train_wall_s']:.1f} s, PSNR {record['psnr']:.3f}, "
              f"SSIM {record['ssim']:.4f}, peak {record['peak_vram_bytes'] / 2**20:,.0f} MB"
              f"{', SHARED' if record['shared'] else ''}", flush=True)
    print(write_results(out, records, meta, a.version))


VERSION_ONLY = {"CHANGELOG.md", "pyproject.toml", "src/aertak/__init__.py"}


def same_code(commit: str, other: str, repo: Path) -> bool:
    """Whether two commits differ only by a release's version and changelog (a release commit on top of the
    commit that was measured)."""
    if commit == other:
        return True
    names = set(_git(repo, "diff", "--name-only", commit, other).splitlines())
    if not names or not names <= VERSION_ONLY:
        return False
    changed = [line for line in _git(repo, "diff", "-U0", commit, other, "--", "pyproject.toml",
                                     "src/aertak/__init__.py").splitlines()
               if line[:1] in "+-" and not line.startswith(("+++", "---"))]
    return all(re.match(r'^[+-](version|__version__) = "[0-9.]+"$', line) for line in changed)


def seed(folders: list[Path], data: Path, as_ref: str = "", root: Path | None = None) -> int:
    """Fill the cache from finished benchmarks: their runs that did not share the card and hold every field.

    The runs must have been measured on this card and driver (the records do not say which), with this
    script's settings. ``as_ref``: keep them as that commit's, when it differs from theirs only by a release's
    version and changelog."""
    repo = Path(__file__).resolve().parents[1]
    gpu = gpu_identity()
    if not gpu:
        raise SystemExit("the graphics card cannot be read: nothing to key the cache with")
    target = _git(repo, "rev-parse", f"{as_ref}^{{commit}}") if as_ref else ""
    if as_ref and not target:
        raise SystemExit(f"{as_ref} is not a git ref of {repo}")
    folders_by_name = {"charlie": data / "charlie-88-v1", "papi": data / "papi-45", "paestum": data / "paestum-116-v1",
                       "bigsur": data / "bigsur-100", "frana": data / "frana"}
    kept = 0
    for folder in folders:
        for record in json.loads((folder / "runs.json").read_text(encoding="utf-8")):
            commit = record.get("commit", "")
            if target and not same_code(commit, target, repo):
                continue
            where = folder / record["dataset"] / f"{record['side']}-seed{record['seed']}"
            measured = time.strftime("%Y-%m-%d", time.localtime((where / "run.json").stat().st_mtime)) \
                if (where / "run.json").is_file() else ""
            folder_of = folders_by_name[record["dataset"]]
            if record["dataset"] == "frana" and _photos(own := folder_of / f"{record['side']}-{commit[:12]}" / "photos"):
                folder_of = own.parent  # that side's own import of the video
            key = cache_key(target or commit, record["dataset"], record["seed"], record["api"], gpu,
                            dataset_fingerprint(folder_of))
            if cache_load(key, root) is None and cache_store(record, key, root, measured):
                kept += 1
                print(f"[cache] {key['commit'][:9]} {record['dataset']} seed {record['seed']} from {folder}",
                      flush=True)
    return kept


def report(out: Path) -> None:
    records = json.loads((out / "runs.json").read_text(encoding="utf-8"))
    meta = json.loads((out / "sides.json").read_text(encoding="utf-8"))
    print(write_results(out, records, meta, meta.get("version", "")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="do", required=True)
    c = sub.add_parser("prepare")
    c.add_argument("--data", type=Path, default=BENCH / "data")
    c.add_argument("--frana", action="store_true", help="also take Frana's photos from its video")
    c = sub.add_parser("run")
    c.add_argument("--before", required=True, help="folder of an Aertak checkout, or a git ref (main, v0.5.2)")
    c.add_argument("--after", required=True, help="folder of an Aertak checkout, or a git ref")
    c.add_argument("--out", type=Path, required=True, help=r"e.g. D:\Aertak Research\bench\runs\0.5.3")
    c.add_argument("--data", type=Path, default=BENCH / "data")
    c.add_argument("--datasets", type=lambda s: [d for d in s.split(",") if d], default=list(DATASETS),
                   help="comma-separated; empty (\"\") with --frana for Frana alone")
    c.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[0, 1])
    c.add_argument("--api", default="vulkan", choices=("vulkan", "d3d12", "metal"))
    c.add_argument("--before-python", default="", help="default: the checkout's runtime, else this Python")
    c.add_argument("--after-python", default="")
    c.add_argument("--wait-minutes", type=float, default=30.0,
                   help="longest wait for a free graphics card before a run; then it runs, marked shared")
    c.add_argument("--repeat", dest="repeat", action="store_true", default=False,
                   help="also run the after side's first seed again, to check that the results repeat (#107)")
    c.add_argument("--no-repeat", dest="repeat", action="store_false", help=argparse.SUPPRESS)
    c.add_argument("--fresh-before", action="store_true",
                   help="run the before side even when it is cached, and refresh the cache")
    c.add_argument("--frana", action="store_true",
                   help="also Frana (a video, about 6M splats), seed 0 only: for the releases the plan names")
    c.add_argument("--bigsur", action="store_true",
                   help="also Big Sur (100 real 360 panoramas, 7680 x 3840), with the seeds of the others: for the "
                        "360 groups")
    c.add_argument("--version", default="", help="for the title of results.md")
    c = sub.add_parser("report")
    c.add_argument("out", type=Path)
    c = sub.add_parser("seed", help="fill the cache from finished benchmarks measured on this card")
    c.add_argument("folders", type=Path, nargs="+", help="output folders of finished runs")
    c.add_argument("--as", dest="as_ref", default="",
                   help="keep the runs as this ref's, if it differs from theirs only by the version and changelog")
    c.add_argument("--data", type=Path, default=BENCH / "data")
    a = parser.parse_args()
    if a.do == "prepare":
        prepare(a.data, frana=a.frana)
    elif a.do == "run":
        unknown = set(a.datasets) - set(DATASETS)
        if unknown:
            raise SystemExit(f"unknown datasets: {', '.join(sorted(unknown))}")
        run(a)
    elif a.do == "seed":
        print(f"[cache] {seed(a.folders, a.data, a.as_ref)} runs kept")
    else:
        report(a.out)


if __name__ == "__main__":
    main()
