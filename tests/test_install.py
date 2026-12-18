"""The scripts and pinned packages that install Aertak on Windows and Linux."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ("install.sh", "start-aertak.sh", "start-studio.sh", "aertak.sh")


def pins(name: str) -> dict[str, str]:
    lines = (ROOT / "installer" / name).read_text(encoding="utf-8").splitlines()
    return dict(line.split("==") for line in lines if line and not line.startswith("#"))


def test_both_systems_use_the_same_versions():
    windows, linux = pins("requirements.lock"), pins("requirements-linux.lock")
    del windows["onnxruntime-directml"], linux["onnxruntime"]       # Another package on each system,
    only_windows = {"mpmath", "sympy"}                              # and these are what the first one needs.
    assert {name: v for name, v in windows.items() if name not in only_windows} == linux


def test_the_mac_app_uses_the_same_versions():
    mac, linux = pins("requirements-macos.lock"), pins("requirements-linux.lock")
    del linux["slangpy"]                                            # Our own build on Macs: macos-app.yml.
    only_mac = {"pyobjc-core", "pyobjc-framework-Cocoa"}
    assert only_mac <= set(mac) and {name: v for name, v in mac.items() if name not in only_mac} == linux


@pytest.mark.parametrize("name", SCRIPTS)
def test_the_scripts_run_on_linux(name):
    script = ROOT / name
    assert script.read_bytes().startswith(b"#!/usr/bin/env bash\n") and b"\r" not in script.read_bytes()
    if os.name != "nt":
        assert os.access(script, os.X_OK)


@pytest.mark.parametrize("name", SCRIPTS)
def test_the_users_own_packages_are_left_alone(name):
    # Without it pip uninstalls packages from ~/.local, and Aertak loads those it finds there.
    script = (ROOT / name).read_text(encoding="utf-8")
    start = script.index('"$python" -m')
    assert re.search(r"^export .*\bPYTHONNOUSERSITE=1\b", script[:start], re.M)


@pytest.mark.skipif(sys.platform.startswith("linux") and not os.environ.get("DISPLAY"), reason="no screen")
def test_the_start_window_gets_its_icon():
    # In its own process: macOS ends one that opens a Tk window after SlangPy's window library has run.
    code = "import tkinter as tk; from aertak.tray import put_icon; root = tk.Tk(); put_icon(root); root.update(); root.destroy()"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                          env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(sys.platform.startswith("linux") and not os.environ.get("DISPLAY"), reason="no screen")
@pytest.mark.parametrize("window", ["crash.Window(None, None).top", "update.Window().root"])
def test_the_small_windows_open(window, tmp_path):
    code = (f"from aertak import crash, update; update.check = lambda **_k: None; top = {window}; top.update(); "
            "top.after(400, top.quit); top.mainloop()")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, cwd=tmp_path,
                          env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "AERTAK_HOME": str(tmp_path)})
    assert done.returncode == 0 and "Error" not in done.stderr, done.stderr


def test_the_mac_code_zip_has_the_code_and_the_runtime_id_but_not_python(tmp_path):
    sys.path.insert(0, str(ROOT / "installer"))
    try:
        import build_mac
    finally:
        sys.path.remove(str(ROOT / "installer"))
    at = tmp_path / "app"
    for name, text in (("runtime/id.txt", "0123abcd45"), ("runtime/python/bin/python3", "x"),
                       ("src/aertak/__init__.py", '__version__ = "1.2.3"\n'), ("shaders/a.slang", "//")):
        (at / name).parent.mkdir(parents=True, exist_ok=True)
        (at / name).write_text(text, encoding="ascii")
    import zipfile
    out = build_mac.code_zip(at, tmp_path / "Aertak-Reality-Studio-1.2.3-macos-arm64.zip")
    assert out.name == "Aertak-Reality-Studio-1.2.3-macos-arm64-code-r0123abcd45.zip"
    with zipfile.ZipFile(out) as z:
        assert sorted(z.namelist()) == ["runtime/id.txt", "shaders/a.slang", "src/aertak/__init__.py"]
