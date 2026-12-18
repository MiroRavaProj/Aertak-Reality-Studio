"""The update check: versions, the release it reads, its notes, and the cache."""
import time

import pytest

from aertak import update

RELEASE = {"tag_name": "v0.2.0", "html_url": "https://example.invalid/r",
           "assets": [{"name": "notes.txt", "browser_download_url": "x", "size": 1},
                      {"name": "Aertak-Reality-Studio-Setup-0.2.0.exe", "browser_download_url": "https://example.invalid/s",
                       "size": 123, "digest": "sha256:ABC"},
                      {"name": "Aertak-Reality-Studio-Update-0.2.0-r0123abcd45.exe",
                       "browser_download_url": "https://example.invalid/u", "size": 7, "digest": "sha256:DEF"}]}


@pytest.fixture(autouse=True)
def windows(monkeypatch):
    """The release's files for Windows are looked for, also where the tests run on a Mac."""
    monkeypatch.setattr(update.sys, "platform", "win32")


def test_versions_compare_as_numbers():
    assert update.parse("v1.10.0") == (1, 10, 0)
    assert update.newer("1.10.0", "1.9.3")
    assert not update.newer("0.1.0", "0.1.0")
    assert not update.newer("0.1.0-beta", "0.1.0")


def test_release_finds_the_installer():
    found = update.release(RELEASE)
    assert found == {"version": "0.2.0", "page": "https://example.invalid/r", "installer": "https://example.invalid/s",
                     "size": 123, "sha256": "ABC",
                     "code": {"installer": "https://example.invalid/u", "size": 7, "sha256": "DEF",
                              "runtime": "0123abcd45"}}
    bare = update.release({"tag_name": "v0.2.0", "assets": []})
    assert bare["installer"] is None and bare["sha256"] is None and bare["page"] == update.PAGE


def test_each_opening_checks_but_not_twice_in_a_row(tmp_path, monkeypatch):
    monkeypatch.setattr(update.config, "HOME", tmp_path)
    asked = []
    monkeypatch.setattr(update, "latest", lambda: asked.append(1) or update.release(RELEASE))
    monkeypatch.setattr(update, "__version__", "0.1.0")
    assert update.check()["version"] == "0.2.0"
    assert update.check()["version"] == "0.2.0"
    assert len(asked) == 1
    cache = tmp_path / "update.json"
    update.config.write_json(cache, {**update.config.read_json(cache), "at": time.time() - update.FRESH - 1})
    assert update.check()["version"] == "0.2.0" and len(asked) == 2
    monkeypatch.setattr(update, "__version__", "0.2.0")
    assert update.check(force=True) is None and len(asked) == 3


NOTES = """**New**
- Camera path: press `K`, see [the guide](https://example.invalid).

**Fixed**
- A **bad** crash.

**New install:** download it.

## What's Changed
* everything"""


def test_the_notes_end_where_installing_starts_and_read_as_plain_lines():
    text = update.notes({"body": NOTES.replace("\n", "\r\n")})
    assert text.endswith("- A **bad** crash.")
    assert update.lines(text) == [("head", "New"), ("item", "Camera path: press K, see the guide."),
                                  ("head", "Fixed"), ("item", "A bad crash.")]
    assert update.notes({"body": "Plain.\n\n**Full Changelog**: x"}) == "Plain."
    assert update.notes({}) == update.notes({"body": None}) == ""


def test_what_is_new_covers_the_versions_in_between(monkeypatch):
    monkeypatch.setattr(update, "__version__", "0.1.0")
    listed = [{"tag_name": v, "body": f"- {v}"} for v in ("v0.2.0", "v0.1.5", "v0.1.0")]
    listed += [{"tag_name": "v0.3.0", "body": "- not yet", "draft": True}, {"tag_name": "v0.1.6", "body": ""}]
    monkeypatch.setattr(update, "_ask", lambda url, timeout: {**RELEASE, "body": "- v0.2.0"}
                        if url == update.LATEST else listed)
    assert update.news(update.latest()) == [("0.2.0", "- v0.2.0"), ("0.1.5", "- v0.1.5")]

    def only_latest(url, timeout):
        if url != update.LATEST:
            raise OSError("busy")
        return {**RELEASE, "body": "- v0.2.0"}
    monkeypatch.setattr(update, "_ask", only_latest)
    assert update.news(update.latest()) == [("0.2.0", "- v0.2.0")]
    assert update.news({"version": "0.2.0"}) == []  # An answer kept by an older version.


def test_offline_is_quiet_unless_asked(tmp_path, monkeypatch):
    monkeypatch.setattr(update.config, "HOME", tmp_path)

    def offline():
        raise OSError("no network")
    monkeypatch.setattr(update, "latest", offline)
    assert update.check() is None
    try:
        update.check(force=True, quiet=False)
    except OSError:
        pass
    else:
        raise AssertionError("expected the error")


def test_only_the_code_when_the_runtime_is_the_same(monkeypatch):
    found = update.release(RELEASE)
    monkeypatch.setattr(update, "runtime_id", lambda: "0123abcd45")
    small = update.pick(found)
    assert small["small"] and small["installer"] == "https://example.invalid/u" and small["sha256"] == "DEF"
    for other in ("ffffffffff", None):
        monkeypatch.setattr(update, "runtime_id", lambda other=other: other)
        full = update.pick(found)
        assert not full["small"] and full["installer"] == "https://example.invalid/s" and full["size"] == 123


def test_the_preference_turns_the_check_off(tmp_path, monkeypatch):
    monkeypatch.setattr(update.config, "HOME", tmp_path)
    monkeypatch.delenv("AERTAK_NO_UPDATE_CHECK", raising=False)
    assert update.enabled()
    update.config.change(update_check=False)
    assert not update.enabled()


def test_a_version_is_offered_at_most_once_a_day(tmp_path, monkeypatch):
    monkeypatch.setattr(update.config, "HOME", tmp_path)
    assert not update.offer(None)
    assert update.offer({"version": "0.2.0"})
    assert not update.offer({"version": "0.2.0"})
    assert update.offer({"version": "0.3.0"})
    update.config.write_json(tmp_path / "asked.json", {"version": "0.3.0", "at": 0})
    assert update.offer({"version": "0.3.0"})


def test_a_mac_is_offered_only_a_release_with_a_mac_app(tmp_path, monkeypatch):
    monkeypatch.setattr(update.config, "HOME", tmp_path)
    monkeypatch.setattr(update.sys, "platform", "darwin")
    monkeypatch.setattr(update, "__version__", "0.1.0")
    monkeypatch.setattr(update, "latest", lambda: update.release(RELEASE))
    assert update.check(force=True) is None
    image = {"name": "Aertak-Reality-Studio-0.2.0-macos-arm64.dmg", "browser_download_url": "https://example.invalid/m", "size": 9}
    monkeypatch.setattr(update, "latest", lambda: update.release({**RELEASE, "assets": [*RELEASE["assets"], image]}))
    found = update.check(force=True)
    assert found["size"] == 9 and found["installer"].endswith("/m") and "code" not in found


MAC = {"tag_name": "v0.2.0", "assets": [
    {"name": "Aertak-Reality-Studio-0.2.0-macos-arm64.dmg", "browser_download_url": "https://example.invalid/m", "size": 9},
    {"name": "Aertak-Reality-Studio-0.2.0-macos-arm64-code-r0123abcd45.zip", "browser_download_url": "https://example.invalid/z",
     "size": 3, "digest": "sha256:AB"}, *RELEASE["assets"]]}


def test_a_mac_takes_only_the_code_when_the_runtime_is_the_same(monkeypatch):
    monkeypatch.setattr(update.sys, "platform", "darwin")
    found = update.release(MAC)
    assert found["installer"].endswith("/m") and found["code"]["installer"].endswith("/z")
    monkeypatch.setattr(update, "runtime_id", lambda: "0123abcd45")
    small = update.pick(found)
    assert small["small"] and small["installer"].endswith("/z") and small["size"] == 3 and small["sha256"] == "AB"
    monkeypatch.setattr(update, "runtime_id", lambda: "ffffffffff")
    assert not update.pick(found)["small"] and update.pick(found)["installer"].endswith("/m")
    monkeypatch.setattr(update.sys, "platform", "win32")  # Windows keeps its own files.
    assert update.release(MAC)["code"]["installer"] == "https://example.invalid/u"


def code_zip(path, runtime="0123abcd45", version="0.2.0"):
    import zipfile
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("runtime/id.txt", runtime)
        z.writestr("src/aertak/__init__.py", f'__version__ = "{version}"\n')
    return path


def test_a_mac_update_goes_beside_the_app_whole_or_not_at_all(tmp_path, monkeypatch):
    import subprocess
    import zipfile
    home = tmp_path / "home"
    monkeypatch.setattr(update.config, "HOME", home)
    monkeypatch.setattr(update, "runtime_id", lambda: "0123abcd45")
    starts, fails = [], []

    def run(command, **kw):  # Trying the new code with the app's Python.
        starts.append(kw["env"]["PYTHONPATH"])
        return subprocess.CompletedProcess(command, 1 if fails else 0, "", "ImportError: no")
    monkeypatch.setattr(update.subprocess, "run", run)

    def now():
        return home / (home / "app.txt").read_text().strip()

    first = update.install_code(code_zip(tmp_path / "a.zip"))
    assert now() == first and starts == [str(first / "src")]
    assert (now() / "runtime" / "id.txt").read_text() == "0123abcd45"
    second = update.install_code(code_zip(tmp_path / "b.zip", version="0.3.0"))
    third = update.install_code(code_zip(tmp_path / "c.zip", version="0.4.0"))
    assert now() == third and second.is_dir() and not first.exists()  # The one before stays.

    def refused(zip_path, error):
        with pytest.raises(error):
            update.install_code(zip_path)
        assert now() == third and sorted(p.name for p in home.glob("app-*")) == sorted([second.name, third.name])
    refused(code_zip(tmp_path / "d.zip", runtime="ffffffffff"), OSError)    # Made for another runtime.
    (tmp_path / "e.zip").write_bytes(b"half a zip")
    refused(tmp_path / "e.zip", zipfile.BadZipFile)
    fails.append(True)
    refused(code_zip(tmp_path / "f.zip", version="0.5.0"), OSError)          # Does not start.
