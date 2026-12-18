"""The icon at the right of the Mac's menu bar while the service runs for the web pages.

A program of its own, started by the service: macOS wants such an icon in a program's main thread.
It ends with the service that started it, and when the web pages are turned off."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

from aertak import APP_NAME, config
from aertak.client import Client, ServiceError

MISSES = 5  # Seconds without an answer before the service counts as gone.


def doing(runs: list[dict]) -> str:
    """What the service works on, in one line."""
    run = next((r for r in runs if r["state"] == "running"), None)
    if run is None:
        return "Ready"
    step = next((s for s in run["steps"] if s["state"] == "running"), None)
    return run["project_name"][:50] + (f": {step['title']} {round(step['fraction'] * 100)}%" if step else "")


def app_of(root: Path) -> Path | None:
    """The app that ``root``, the folder of the code, is in."""
    return next((p for p in root.parents if p.suffix == ".app"), None)


def studio_command(root: Path) -> list[str]:
    app = app_of(root) or app_of(Path(sys.executable).resolve())  # The code of an update is outside the app.
    if app is None:
        return [sys.executable, "-u", "-m", "aertak.studio"]
    home = os.environ.get("AERTAK_HOME")
    return ["open", *(["--env", f"AERTAK_HOME={home}"] if home else []), str(app)]  # Shows Studio if it is open.


class Watch:
    """What the icon knows of the service with the process number ``pid``."""

    def __init__(self, pid: int, client: Client | None = None) -> None:
        self.pid = pid
        self.fresh = (lambda: client) if client else Client  # One for each thread: it is not made for two.
        self.client = self.fresh()
        self.line, self.address, self.busy, self.misses = "Ready", "", False, 0

    def look(self) -> bool:
        """Ask the service; False when the icon has to go."""
        try:
            ping = self.client.call("GET", "/ping", timeout=2.0)
            settings = self.client.call("GET", "/settings", timeout=2.0)
            runs = self.client.call("GET", "/runs", timeout=2.0)
        except (ConnectionError, ServiceError):
            self.misses += 1
            return self.misses < MISSES
        self.misses = 0
        if ping["pid"] != self.pid or not settings["web_on"]:
            return False
        self.line, self.address, self.busy = doing(runs), settings["address"], ping["busy"]
        return True

    def stop(self) -> None:
        client = self.fresh()
        client.patch("/settings", web=False)
        client.post("/shutdown")


def main() -> None:
    import AppKit
    import objc
    from Foundation import NSObject, NSRunLoop, NSRunLoopCommonModes, NSTimer

    watch = Watch(int(sys.argv[1]))
    if not watch.look():
        return
    gone = threading.Event()

    def ask_again() -> None:  # Not in the main thread: a busy service must not hold the menu.
        try:
            while watch.look():
                time.sleep(1.0)
        finally:
            gone.set()

    class AertakMenuBar(NSObject):
        def build(self):
            app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)  # No icon in the Dock.
            self.item = AppKit.NSStatusBar.systemStatusBar().statusItemWithLength_(AppKit.NSVariableStatusItemLength)
            image = AppKit.NSImage.alloc().initWithContentsOfFile_(str(Path(__file__).with_name("aertak-black.ico")))
            if image is not None:
                image.setSize_((18, 18))
                image.setTemplate_(True)  # macOS makes it white on a dark menu bar.
                self.item.button().setImage_(image)
            else:
                self.item.button().setTitle_("Aertak")
            self.item.button().setToolTip_(APP_NAME)
            menu = AppKit.NSMenu.alloc().init()
            menu.setAutoenablesItems_(False)
            self.line = self.add(menu, "Ready", None)
            self.address = self.add(menu, "", None)
            menu.addItem_(AppKit.NSMenuItem.separatorItem())
            self.add(menu, "Open the web page", "openWeb:")
            self.add(menu, "Open Studio", "openStudio:")
            menu.addItem_(AppKit.NSMenuItem.separatorItem())
            self.add(menu, "Stop Aertak", "stopAll:")
            self.item.setMenu_(menu)
            self.said = False
            self.tick_(None)

        @objc.python_method
        def add(self, menu, title, action):
            item = menu.addItemWithTitle_action_keyEquivalent_(title, action, "")
            item.setTarget_(self)
            item.setEnabled_(action is not None)
            return item

        def tick_(self, timer):
            if gone.is_set():
                AppKit.NSStatusBar.systemStatusBar().removeStatusItem_(self.item)
                app.terminate_(None)
                return
            self.line.setTitle_(watch.line)
            self.address.setTitle_(watch.address)
            self.item.button().setToolTip_(f"{APP_NAME}\n{watch.line}")
            if timer is not None and not self.said:
                at = self.item.button().window().frame()
                print(f"[menubar] shown at {at.origin.x:.0f}, {at.origin.y:.0f}, width {at.size.width:.0f}", flush=True)
                self.said = True

        def openWeb_(self, _sender):
            webbrowser.open(f"http://127.0.0.1:{watch.address.rsplit(':', 1)[-1]}")

        def openStudio_(self, _sender):
            with open(config.HOME / "menubar.log", "ab") as log:
                subprocess.Popen(studio_command(Path(__file__).resolve()), cwd=str(config.work_dir()),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)

        def stopAll_(self, _sender):
            if watch.busy:
                app.activateIgnoringOtherApps_(True)
                alert = AppKit.NSAlert.alloc().init()
                alert.setMessageText_("Aertak is working on a project. Stop it too?")
                alert.setInformativeText_("Processing continues the next time Aertak starts. Photos that are being added have to be added again.")
                alert.addButtonWithTitle_("Stop")
                alert.addButtonWithTitle_("Cancel")
                if alert.runModal() != AppKit.NSAlertFirstButtonReturn:
                    return
            try:
                watch.stop()
            except (ConnectionError, ServiceError) as error:
                print(f"[menubar] {error}", flush=True)

    app = AppKit.NSApplication.sharedApplication()
    bar = AertakMenuBar.alloc().init()
    bar.build()
    threading.Thread(target=ask_again, daemon=True).start()
    timer = NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(1.0, bar, "tick:", None, True)
    NSRunLoop.mainRunLoop().addTimer_forMode_(timer, NSRunLoopCommonModes)  # Also while the menu is open.
    print("[menubar] started", flush=True)
    app.run()


if __name__ == "__main__":
    main()
