"""Build the Mac app in dist/:

    Aertak-Reality-Studio-<version>-macos-arm64.dmg                 everything, for a new install
    Aertak-Reality-Studio-<version>-macos-arm64-code-r<runtime>.zip  the app's code only, for an app whose runtime
                                                                    has that ID; it goes to ~/.aertak/app, never
                                                                    into the signed app (launcher.c, aertak/update.py)

    python3 installer/build_mac.py --slangpy slangpy-...-cp311-cp311-macosx_26_0_arm64.whl

Runs on an Apple Silicon Mac with Apple's command line tools (clang, codesign, hdiutil). The app holds a Python
of its own, the packages of requirements-macos.lock, our SlangPy and the committed files that the app runs from.
It is signed only for this computer's checks ("ad hoc"), not by an Apple developer account.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import plistlib
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build import DIST, HERE, ROOT, app_files, version  # noqa: E402

NAME = "Aertak Reality Studio"
LOCK = HERE / "requirements-macos.lock"
MACOS = "26.0"  # what the Slang compiler in SlangPy is built for
PYTHON, PYTHON_RELEASE = "3.11.18", "20261215"  # https://github.com/astral-sh/python-build-standalone
PYTHON_SHA256 = "4532afc17efb9c01267f8ff8e691b5cbd7479e5dfa77c8987043c8d6124af2c8"
PYTHON_LEFT_OUT = ("include", "share", "lib/pkgconfig", "lib/python3.11/test", "lib/python3.11/idlelib",
                   "lib/python3.11/ensurepip", "lib/python3.11/turtledemo", "lib/python3.11/lib2to3",
                   "lib/python3.11/site-packages/pip")


def run(*command) -> None:
    subprocess.run([str(c) for c in command], check=True)


def fetch_python(work: Path) -> Path:
    name = f"cpython-{PYTHON}+{PYTHON_RELEASE}-aarch64-apple-darwin-install_only_stripped.tar.gz"
    url = f"https://github.com/astral-sh/python-build-standalone/releases/download/{PYTHON_RELEASE}/{name.replace('+', '%2B')}"
    archive = work / "python.tar.gz"
    with urllib.request.urlopen(url, timeout=60) as answer, open(archive, "wb") as out:
        shutil.copyfileobj(answer, out)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != PYTHON_SHA256:
        raise SystemExit("The download of Python is damaged")
    with tarfile.open(archive) as tar:
        tar.extractall(work, filter="data")
    return work / "python"


def stage_runtime(at: Path, work: Path, slangpy: Path) -> Path:
    runtime = at / "runtime" / "python"
    runtime.parent.mkdir(parents=True)
    shutil.move(fetch_python(work), runtime)
    python = runtime / "bin" / "python3"
    pip = (python, "-m", "pip", "install", "--disable-pip-version-check", "--no-warn-script-location", "--no-compile",
           "--only-binary=:all:")
    run(*pip, "-r", LOCK)
    run(*pip, "--no-deps", slangpy)
    run(python, "-m", "pip", "check")
    site = runtime / "lib" / "python3.11" / "site-packages"
    (site / "aertak.pth").write_text("../../../../../src\n", encoding="utf-8")
    for name in PYTHON_LEFT_OUT:
        shutil.rmtree(runtime / name, ignore_errors=True)
    for script in (runtime / "bin").iterdir():  # pip's scripts hold this folder's path
        if not script.name.startswith("python"):
            script.unlink()
    what = "\n".join([f"python {PYTHON}+{PYTHON_RELEASE}", LOCK.read_text(encoding="utf-8"), slangpy.name])
    (at / "runtime" / "id.txt").write_text(hashlib.sha256(what.encode()).hexdigest()[:10], encoding="ascii")
    return python


def icon(path: Path) -> None:
    """The logo in white on the app's blue, with the margin that Mac icons have."""
    from PIL import Image, ImageDraw
    big = 1024
    im = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((100, 100, big - 100, big - 100), radius=186, fill=(0x3d, 0x7c, 0xf0, 255))
    s, ox, oy = 5.0, big / 2 - 250, big / 2 - 242
    mark = [(50, 0), (0, 100), (30, 100), (50, 20), (70, 100), (100, 100)]
    d.polygon([(ox + x * s, oy + y * s) for x, y in mark], fill=(255, 255, 255, 255))
    im.save(path)


def info(v: str) -> dict:
    files = "Aertak reads your photos and saves its projects here."
    return {"CFBundleName": NAME, "CFBundleDisplayName": NAME, "CFBundleIdentifier": "com.aertak.realitystudio",
            "CFBundleExecutable": NAME, "CFBundleIconFile": "aertak", "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": v, "CFBundleVersion": v, "LSMinimumSystemVersion": MACOS,
            "LSApplicationCategoryType": "public.app-category.graphics-design", "NSHighResolutionCapable": True,
            "NSDesktopFolderUsageDescription": files, "NSDocumentsFolderUsageDescription": files,
            "NSDownloadsFolderUsageDescription": files, "NSRemovableVolumesUsageDescription": files,
            "NSNetworkVolumesUsageDescription": files}


def signed_code(app: Path) -> list[Path]:
    """Every program and library in the app, the deepest first."""
    magic = (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe")
    found = []
    for path in app.rglob("*"):
        if path.is_file() and not path.is_symlink():
            with open(path, "rb") as f:
                if f.read(4) in magic:
                    found.append(path)
    return sorted(found, key=lambda p: -len(p.parts))


def code_zip(at: Path, out: Path) -> Path:
    """The app's folder ``at`` without its Python, but with runtime/id.txt, which says which runtime it needs."""
    out = out.with_name(f"{out.stem}-code-r{(at / 'runtime' / 'id.txt').read_text(encoding='ascii').strip()}.zip")
    out.unlink(missing_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(at.rglob("*")):
            name = path.relative_to(at).as_posix()
            if path.is_file() and not path.is_symlink() and not name.startswith("runtime/python/"):
                z.write(path, name)
    print(f"{out.name}: {out.stat().st_size / 1e6:.1f} MB")
    return out


def build(slangpy: Path) -> Path:
    v = version()
    work = DIST / "build-mac"
    shutil.rmtree(work, ignore_errors=True)
    app = work / "dmg" / f"{NAME}.app"
    contents = app / "Contents"
    at = contents / "Resources" / "app"
    (contents / "MacOS").mkdir(parents=True)
    for name in app_files():
        if (ROOT / name).resolve() == slangpy:
            continue  # Installed below.
        copy = at / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, copy)
    python = stage_runtime(at, work, slangpy)
    run(python, "-c", f"import sys; sys.path.insert(0, {str(HERE)!r}); from pathlib import Path; import build_mac; "
                      f"build_mac.icon(Path({str(contents / 'Resources' / 'aertak.icns')!r}))")
    run("clang", "-O2", "-Wall", "-arch", "arm64", f"-mmacosx-version-min={MACOS}", HERE / "launcher.c", "-o",
        contents / "MacOS" / NAME)
    (contents / "Info.plist").write_bytes(plistlib.dumps(info(v)))
    run(python, "-c", "import compileall, py_compile, re, sys; compileall.compile_dir(sys.argv[1], quiet=1, workers=0, "
                      "rx=re.compile(r'/(test|tests)/'), invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)", at)
    env = {k: x for k, x in os.environ.items() if not k.startswith("PYTHON")}
    subprocess.run([str(python), "-B", "-s", "-c",
                    "import aertak, aertak.start, aertak.studio, aertak.update, engine, slangpy, cv2, scipy, "
                    "imgui_bundle, fastapi, uvicorn, tkinter, AppKit, onnxruntime; from aertak import config; "
                    "from engine.backend.compute.device import SHADERS_DIR; assert SHADERS_DIR.is_dir(), SHADERS_DIR; "
                    "assert config.installed(); print('the app imports:', aertak.__version__, slangpy.__version__)"],
                   cwd=work, env=env, check=True)
    for path in signed_code(app):
        run("codesign", "--force", "--sign", "-", path)
    run("codesign", "--force", "--sign", "-", app)
    run("codesign", "--verify", "--deep", "--strict", app)
    (work / "dmg" / "Applications").symlink_to("/Applications")
    dmg = DIST / f"Aertak-Reality-Studio-{v}-macos-arm64.dmg"
    dmg.unlink(missing_ok=True)
    run("hdiutil", "create", "-volname", NAME, "-srcfolder", work / "dmg", "-format", "UDZO", "-ov", dmg)
    size = sum(p.stat().st_size for p in app.rglob("*") if p.is_file() and not p.is_symlink())
    print(f"{dmg.name}: {dmg.stat().st_size / 1e6:.0f} MB, {size / 1e6:.0f} MB installed")
    code_zip(at, dmg.with_suffix(".zip"))
    return dmg


if __name__ == "__main__":
    ask = argparse.ArgumentParser()
    ask.add_argument("--slangpy", type=Path, required=True)
    build(ask.parse_args().slangpy.resolve())
