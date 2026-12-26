"""Between the window and the background service.

Three threads meet here: this module's own (asks the service, runs what the buttons start), the
UI's (reads what was found, draws) and the hub's (loads models into the viewer)."""
from __future__ import annotations

import json
import math
import queue
import shutil
import sys
import threading
import time
import traceback
import webbrowser
from pathlib import Path

import numpy as np

from aertak import APP_NAME, region
from aertak.client import Client, ServiceError
from aertak.projects import MODEL, safe_name
from engine.backend.errors import NOT_SHOWN, out_of_memory
from engine.frontend.viewer.placed import PlacedModels

REFRESH_S = 0.7
WATCH_S = 5.0
LOG_CHARS = 60_000
SMALL_GPU = 7.5 * 1024**3  # bytes of video memory a program can use: less on most 8 GB cards

EXPLORER, PROJECT, CLASSIC = "explorer", "project", "classic"


def _load_early() -> None:
    """Import what opening a project needs: many times slower once the window draws."""
    import PIL.ImageGrab
    import PIL.JpegImagePlugin
    import PIL.PngImagePlugin
    import PIL.TiffImagePlugin
    import PIL.WebPImagePlugin
    import scipy.spatial

    import engine.data.ply
    import engine.data.stereo
    import engine.frontend.autosave
    import engine.frontend.folder_dialog
    import engine.frontend.viewer.floaters
    import engine.frontend.viewer.ui.photos
    import engine.survey.engine  # noqa: F401
    import engine.survey.products
    assert PIL, scipy and engine


class ShownRegion:
    """The reconstruction region of the alignment shown, as the viewer's box."""

    def __init__(self, workspace, place: Path, folder: Path) -> None:
        self.ws, self.place, self.folder = workspace, place, folder
        found = region.of(place, folder)
        self.ground = found.ground if found else None
        self.clip = workspace.clip
        if found is not None:
            self._put(found)
            workspace.clip_edit = False
            workspace.region = self
        self.saved = self._now()

    def _put(self, new: region.Region) -> None:
        self.clip.load_json({**new.to_json(), "enabled": True, "export_crop": True})

    def _now(self) -> dict:
        box = self.clip
        return region.Region(box.center.copy(), np.maximum(box.half, 1e-3), box.yaw_deg, self.ground).to_json()

    def keep(self) -> None:
        """Save the region if the user changed it."""
        if self.ws.region is not self or self.ws.clip is not self.clip or self.ws.gizmo.active is not None:
            return
        now = self._now()
        if now != self.saved:
            region.save(self.folder, region.Region.from_json(now))
            self.saved = now

    def reset(self) -> None:
        found = region.default(self.place)
        if found is None:
            return
        self.ground = found.ground
        self._put(found)
        self.saved = self._now()
        region.save(self.folder, found)


class ShownModels(PlacedModels):
    """The 3D models placed in the chunk shown (#160), with what brings them in and takes them out."""

    def __init__(self, link: StudioLink, workspace, chunk_folder: Path, frame: dict, alignment: str) -> None:
        self.link = link
        super().__init__(workspace, chunk_folder, frame, alignment)

    def add(self) -> None:
        from engine.mesh.model_readers import READERS
        self.link.pick_picture(self.bring_in, [("3D models", ";".join(f"*{kind}" for kind in READERS))])

    def bring_in(self, path: Path) -> None:
        """Copy a model into the project and set it on the ground in the middle of the view."""
        from engine.mesh import models, placed
        self.adding = f"Reading {path.name}..."
        try:
            known = self.ws.metric
            new, problems = models.import_model(
                path, self.chunk_folder, scale=1.0 / self.ws.scale() if known else 1.0,
                **placed.from_scene(self.ws.rig.cam.pivot, self.frame, self.alignment))
            self.refresh()
            self.selected, self.edit = new.id, True
            if self.item is not None:
                self.drop(self.item)
                if self.ws.rig.cam.pivot_dist > 10.0 * float(max(self.item.size())):
                    self.fly_to(self.item)      # From far above it would hardly be seen.
        finally:
            self.adding = ""
        self.link.say(f"{new.name} is placed. Drag its handles, or give exact numbers under 3D models")
        for problem in problems:
            self.link.say(problem, bad=True)

    def remove(self, item) -> None:
        def take_out(_client) -> None:
            from aertak.projects import recycle
            recycle(item.folder)
            self.refresh()
        self.link.ask(take_out)

    def read_as(self, item, units: str = "", up: str = "") -> None:
        def read(_client) -> None:
            from engine.mesh.models import convert_again
            self.save()
            convert_again(item.folder, units, up)
            self.refresh()
        self.link.ask(read)


class StudioLink:
    title = APP_NAME
    icon = Path(__file__).resolve().parent.parent / "aertak.ico"
    short_title = "Aertak"

    def __init__(self, hub) -> None:
        _load_early()
        self.hub = hub
        self.client = Client()
        args = hub.app.args
        self.page = CLASSIC if args.scene or args.survey or args.survey_out else EXPLORER
        self.projects: list[dict] = []
        self.runs: list[dict] = []
        self.settings: dict = {}
        from aertak import config
        self.tutorial_pending = not config.settings()["tutorial_seen"]
        self.presets: list[dict] = []
        self.default_preset = ""
        self.tools: list[dict] = []
        self.keys: list[dict] = []
        self.project: dict | None = None
        self.project_id = ""
        self.open_tabs: list[str] = []
        self.log_text, self._log_at, self._log_of = "", 0, ""
        self.problem = "starting the background service"
        self.connected = False
        self.shown: tuple[str, str, str] = ("", "", "")
        self.shown_scene = ""
        self.region: ShownRegion | None = None
        self.models: ShownModels | None = None
        self.tiles: list[dict] = []
        self.follow = True  # Show each result when it is ready, until the user picks something else.
        self.live: bool | None = None  # Show the model while it trains; None: not known yet.
        self.video_gb = 0.0
        self._preview_path = ""
        self._preview_framed = False
        self._left = False  # The preview is being replaced.
        self._watched_at = 0.0
        self._asked: queue.Queue = queue.Queue()
        self._views: queue.Queue = queue.Queue()
        self._last_states: dict[str, str] = {}
        from aertak.studio.ui import StudioPanels
        self.ui = StudioPanels(self)
        threading.Thread(target=self._loop, daemon=True, name="aertak-link").start()
        from aertak import update
        update.offer_in_background()

    # what studio.py asks

    @property
    def active(self) -> bool:
        return self.page == PROJECT

    def full_page(self, st, top: float, height: float, width: float) -> bool:
        return self.ui.full_page(st, top, height, width)

    @property
    def covered(self) -> bool:
        """Whether a map or the photos are shown instead of the 3D view."""
        return self.ui.flat.covers

    def view_bar(self, st, left: float, top: float, width: float) -> float:
        return self.ui.flat.bar(st, left, top, width)

    def flat_view(self, st) -> None:
        self.ui.flat.draw(st, st.viewport)

    def panel(self, st, view) -> None:
        self.ui.panel(st, view)

    def tabs(self, st, room: float) -> None:
        self.ui.tabs(st, room)

    def tabs_width(self, st) -> tuple[float, float]:
        return self.ui.tabs_width(st)

    def look(self) -> tuple[float, str]:
        """The text size, 1.0 for 100%, and the theme, as saved."""
        from aertak import config
        saved = config.settings()
        size = saved["text_size"]
        return size / 100 if isinstance(size, (int, float)) else 1.0, saved["theme"]

    def keep_look(self, size: float, theme: str) -> None:
        from aertak import config
        self.ask(lambda _client: config.change(text_size=round(size * 100), theme=theme))

    def overlays(self, st, info) -> None:
        self.ui.overlays(st, info)

    def file_menu(self, st) -> None:
        self.ui.file_menu(st)

    def feedback(self) -> None:
        self.ui.ask_feedback()

    def about(self, st) -> None:
        self.ui.about(st)

    def help_menu(self, st) -> None:
        from imgui_bundle import imgui

        from aertak import update
        if imgui.menu_item_simple("Start guided tour"):
            self.ui.start_tutorial()
        if imgui.menu_item_simple("Open Studio documentation"):
            webbrowser.open("https://documentation.studio.aertak.com/")
        imgui.separator()
        if imgui.menu_item_simple("Check for updates..."):
            update.open_window()

    def mark_tutorial_seen(self) -> None:
        from aertak import config
        self.tutorial_pending = False
        # Off the UI thread: the file may be in use, which must not stop the window.
        self.ask(lambda _client: config.change(tutorial_seen=True))

    def status(self) -> tuple[str, str]:
        """(badge, line) about everything that runs."""
        running = [r for r in self.runs if r["state"] == "running"]
        if not running:
            return "", ""
        step = next((s for s in running[0]["steps"] if s["state"] == "running"), None)
        line = running[0]["project_name"]
        if step:
            line += f": {step['title'].lower()}, {step['fraction'] * 100:.0f}%"
        return f"{len(running)} RUNNING", line

    def empty_text(self) -> tuple[str, str]:
        if self.page != PROJECT:
            return "Drop photo folders or videos here", ""
        project = self.project
        if project and any(c["count"] for c in project["chunks"]):
            return "Nothing to show yet", "Press Start on the left to process the photos."
        return "Drop photo folders or videos here", "Or use Add photos on the left."

    # this module's thread

    def ask(self, what, *, done=None) -> None:
        """Run ``what(client)`` off the UI thread; a problem is shown as a message."""
        self._asked.put((what, done))

    def say(self, text: str, bad: bool = False) -> None:
        from engine.frontend.viewer.session import ERROR, OK
        try:
            self.hub.app._viewer.state.notify(text, ERROR if bad else OK)
        except AttributeError:
            print(text, flush=True)

    def _loop(self) -> None:
        due = 0.0
        while True:
            try:
                what, done = self._asked.get(timeout=max(0.02, due - time.time()))
            except queue.Empty:
                what = done = None
            try:
                if what is not None:
                    answer = what(self.client)
                    if done is not None:
                        done(answer)
                if what is not None or time.time() >= due:
                    self._refresh()
                    due = time.time() + REFRESH_S
            except ServiceError as error:
                self.say(str(error), bad=True)
            except ConnectionError as error:
                self._reconnect(error)
            except Exception as error:                 # noqa: BLE001 - the link must go on
                traceback.print_exc()
                self.say(str(error), bad=True)
                due = time.time() + REFRESH_S

    def _reconnect(self, error) -> None:
        self.connected = False
        self.problem = "starting the background service"
        try:
            self.client.ensure()
            self.presets = []
        except (ConnectionError, OSError) as problem:
            self.problem = str(problem or error)
            time.sleep(2.0)

    def _keep_region(self) -> None:
        shown = self.region
        if shown is not None:
            try:
                shown.keep()
            except OSError as error:
                self.say(f"The region could not be saved: {error}", bad=True)
        if self.models is not None:
            self.models.save()

    def _refresh(self) -> None:
        self._keep_region()
        if self.models is not None:
            self.models.refresh()       # The browser and the command line may have placed one.
        c = self.client
        if not self.connected:
            c.ensure()
        if not self.presets:
            found = c.get("/presets")
            self.presets, self.default_preset = found["presets"], found["default"]
            self.tools = c.get("/tools")
            self.settings = c.get("/settings")
        wanted = self.project_id if self.page == PROJECT else ""
        run, _, item = self._log_of.partition("/")
        watch = self._watch()
        try:
            found = c.get(f"/state?project={wanted}&run={run}&item={item}&after={self._log_at}&watch={watch}")
        except ServiceError:
            if wanted:
                self.close_tab(wanted)
            return
        self.runs, self.projects = found["runs"], found["projects"]
        self.connected, self.problem = True, ""
        self._open_at_start()
        if wanted and wanted == self.project_id:
            self.project = found["project"]
            self._follow_runs(found["project"])
            self._read_log(found["log"])

    def _open_at_start(self) -> None:
        import aertak.studio as studio
        path, studio.OPEN_AT_START = studio.OPEN_AT_START, ""
        if path:
            self.open_path(path)

    def _watch(self) -> str:
        """The run to ask for previews of the model it trains, now and then."""
        run = self.live_run() if self.active and self.follow and self._live() else None
        if (run is None or time.time() - self._watched_at < WATCH_S or not any(
                s["state"] == "running" and s["step"] in ("train", "refine") for s in run["steps"])):
            return ""
        self._watched_at = time.time()
        return run["id"]

    def _live(self) -> bool:
        """What the user chose, else on; a small GPU asks first, and shows nothing until then."""
        if self.live is None and self.settings:
            chosen = self.settings.get("live_view", "")
            if chosen:
                self.live = chosen == "on"
            elif not self.video_gb:
                from engine.backend.platform import query_video_memory
                measured = query_video_memory(self.hub.app.device.info.adapter_name)
                self.video_gb = measured[0] / 1024**3 if measured else math.inf
                if self.video_gb * 1024**3 >= SMALL_GPU:
                    self.live = True
        return bool(self.live)

    def ask_live(self) -> bool:
        """Whether to suggest, as a training is about to run, not to show the model meanwhile."""
        run = self.live_run()
        return (not self._live() and self.live is None and bool(self.settings) and run is not None
                and any(s["step"] in ("train", "refine") and s["state"] in ("queued", "running") for s in run["steps"]))

    def set_live(self, on: bool) -> None:
        self.live = on
        self.set(live_view="on" if on else "off")

    def reload(self) -> None:
        """Presets or settings changed."""
        self.presets = []

    def live_run(self, project_id: str = "") -> dict | None:
        mine = [r for r in self.runs if r["project"] == (project_id or self.project_id)]
        return (next((r for r in mine if r["state"] == "running"), None)
                or next((r for r in mine if r["state"] == "queued"), None))

    def last_run(self, project_id: str = "") -> dict | None:
        mine = [r for r in self.runs if r["project"] == (project_id or self.project_id)]
        return self.live_run(project_id) or (mine[-1] if mine else None)

    def _follow_runs(self, project: dict) -> None:
        """Watch the model being made, and show each result when it is ready."""
        run = self.live_run()
        if run is not None and run["state"] == "running" and self.follow and self.live:
            preview = run.get("preview")
            self._left = False
            if preview and preview["path"] != self._preview_path:
                self._preview_path = preview["path"]
                self._views.put(("preview", preview))
        states = {f"{project['id']}/{c['id']}/{i['id']}": i["state"]
                  for c in project["chunks"] for i in c["items"]}
        for key, state in states.items():
            if state == "done" and self._last_states.get(key) not in (None, "done") and self.follow:
                _, chunk, item = key.split("/")
                self.show(chunk, item)
                self._left = True
                found = self.find(chunk, item)
                if found is not None:
                    self.say(f"{found['name']} is ready")
        self._last_states = {**self._last_states, **states}
        if self.shown[2] == "preview" and not self._left and (run is None or run["state"] != "running"):  # It failed or was stopped.
            self._left = True
            self._show_best(project)

    def _read_log(self, log: dict | None) -> None:
        if log is None:
            self.log_text, self._log_of, self._log_at = "", "", 0
            return
        if log["fresh"]:
            self.log_text, self._log_of = "", f"{log['run']}/{log['item']}"
        self._log_at = log["next"]
        self.log_text = (self.log_text + log["text"])[-LOG_CHARS:]

    # what the buttons do

    def find(self, chunk_id: str, item_id: str) -> dict | None:
        for c in (self.project or {}).get("chunks", []):
            if c["id"] == chunk_id:
                return next((i for i in c["items"] if i["id"] == item_id), None)
        return None

    def open_project(self, project_id: str) -> None:
        """Show a project in the window."""
        if project_id not in self.open_tabs:
            self.open_tabs.append(project_id)
        self.page = PROJECT
        if project_id == self.project_id and self.project is not None:
            return
        self.project, self.project_id = None, project_id
        self.log_text, self._log_at, self._log_of = "", 0, ""
        self._last_states, self._preview_path, self.follow = {}, "", True
        self._preview_framed = self._left = False

        def load(client):
            project = client.get(f"/projects/{project_id}")
            if self.project_id != project_id:
                return
            self.project = project
            self._show_best(project)
        self.ask(load)

    def _show_best(self, project: dict) -> None:
        """The starred model, else the newest, else the newest alignment, else nothing."""
        every = [i for c in project["chunks"] for i in c["items"] if i["state"] == "done"]
        best = ([i for i in every if i["kind"] == MODEL and i["star"]]
                or [i for i in every if i["kind"] == MODEL][-1:] or every[-1:])
        if best:
            self.show(best[0]["chunk"], best[0]["id"])
        else:
            self._views.put(("clear", None))

    def close_tab(self, project_id: str) -> None:
        if project_id in self.open_tabs:
            self.open_tabs.remove(project_id)
        if project_id == self.project_id:
            self.project, self.project_id = None, ""
            if self.page == PROJECT:
                self.page = EXPLORER
            self._views.put(("clear", None))

    def explorer(self) -> None:
        self.page = EXPLORER

    def show(self, chunk_id: str, item_id: str) -> None:
        """Show an alignment or a model in the viewer."""
        found = self.find(chunk_id, item_id)
        if found is None or self.project is None or found["state"] != "done":
            return
        align = found if found["kind"] != MODEL else self.find(chunk_id, found.get("alignment", ""))
        self._views.put(("show", (self.project, chunk_id, found, align)))

    def compare(self, chunk_id: str, item_id: str) -> None:
        found = self.find(chunk_id, item_id)
        if found is not None:
            self._views.put(("compare", (found["file"], found["name"])))

    def stop_compare(self) -> None:
        self._views.put(("compare", None))

    def run(self, project_ids: list[str], preset: str, steps: list[dict] | None = None,
            chunk: str = "", source: str = "", realign: bool = False) -> None:
        self.follow = True

        def start(client):
            for project_id in project_ids:
                try:
                    client.post("/runs", project=project_id, chunk=chunk, preset=preset, steps=steps,
                                source=source, realign=realign)
                except ServiceError as error:
                    name = next((p["name"] for p in self.projects if p["id"] == project_id), "")
                    self.say(f"{name}: {error}", bad=True)
        self.ask(start)

    def call(self, method: str, path: str, /, **body) -> None:
        """One request whose answer does not matter."""
        self.ask(lambda client: client.call(method, path, body or None))

    def set(self, **values) -> None:
        def change(client):
            self.settings = client.patch("/settings", **values)
        self.ask(change)

    def run_in_background(self, password: str = "") -> None:
        """Turn the web pages on and close Studio; it stays open when they do not start."""
        def change(client):
            if password:
                client.post("/users", name="admin", password=password)
            self.settings = client.get("/settings")
            if not self.settings["web_on"]:  # Turning them on again would cut off who is using them.
                self.settings = client.patch("/settings", web=True)
            if not self.settings["web_on"]:
                raise ServiceError(f"The web pages could not start. {self.settings['web_error']}")
            webbrowser.open(f"http://127.0.0.1:{self.settings['address'].rsplit(':', 1)[-1]}")
            self.hub.app._viewer.stop()
        self.ask(change)

    def open_in_browser(self, project_id: str, chunk_id: str, item_id: str) -> None:
        """Open a model in the web viewer, through its share link (no login on this PC's browser). Only with
        the web pages on: turning them on opens Aertak to the network, which is the user's choice."""
        def open_it(client):
            self.settings = client.get("/settings")
            if not self.settings["web_on"]:
                raise ServiceError("Turn on the web pages in Settings first: the browser opens the model there.")
            token = client.post("/shares", project=project_id, chunk=chunk_id, item=item_id)["token"]
            webbrowser.open(f"http://127.0.0.1:{self.settings['address'].rsplit(':', 1)[-1]}/s/{token}")
        self.ask(open_it)

    def pick_folders(self, title: str, then, several: bool = True, start: str = "") -> None:
        """Ask for folders, then call ``then(paths)`` on this module's thread."""
        def ask(_client):
            from engine.frontend.folder_dialog import choose_folders
            viewer = self.hub.app._viewer
            found = viewer.call_on_main_thread(lambda: choose_folders(title, start, several))
            if found is None:
                from slangpy import platform

                from engine.frontend.hub import _choose_folder_dialog
                one = viewer.call_on_main_thread(lambda: _choose_folder_dialog(platform))
                found = [Path(one)] if one else []
            if found:
                then([str(p) for p in found])
        self.ask(ask)

    def pick_photos(self, then) -> None:
        """Ask for photos and videos, on a Mac folders too, then call ``then(paths)`` on this module's thread."""
        def ask(_client):
            from engine.frontend.folder_dialog import choose_folders
            from engine.frontend.project_hub import _dialog
            from engine.survey.photos import PHOTO_SUFFIXES
            from engine.survey.video import VIDEO_SUFFIXES
            kinds = ("Photos and videos", ";".join(f"*{s}" for s in (*PHOTO_SUFFIXES, *VIDEO_SUFFIXES)))
            title = ("Choose photos or videos, or whole folders of them" if sys.platform == "darwin"
                     else "Choose photos or videos: several with Ctrl or Shift, all with Ctrl+A")
            viewer = self.hub.app._viewer
            found = viewer.call_on_main_thread(lambda: choose_folders(title, files=kinds))
            if found is None:
                one = viewer.call_on_main_thread(lambda: _dialog("open", [kinds]))
                found = [Path(one)] if one else []
            if found:
                then([str(p) for p in found])
        self.ask(ask)

    def add_photos(self, folders: list[str], chunk: str = "", keep: bool = False, **video) -> None:
        """``video``: ``videos`` and ``video_rate``, as the service takes them."""
        project = self.project_id

        def add(client):
            chunks = client.get(f"/projects/{project}")["chunks"]
            target = chunk or chunks[0]["id"]
            client.post(f"/projects/{project}/chunks/{target}/folders", folders=folders, keep=keep, **video)
        self.ask(add)

    def create(self, name: str, folder: str, photos: list[str], keep: bool = False, **video) -> None:
        def new(client):
            project = client.post("/projects", name=name, folder=folder)
            self.settings = client.get("/settings")
            if photos:
                client.post(f"/projects/{project['id']}/chunks/{project['chunks'][0]['id']}/folders",
                            folders=photos, keep=keep, **video)
            self.open_project(project["id"])
            if not photos:  # Then ask for them at once: a project without photos does nothing.
                self.ui.ask_add([], project["chunks"][0]["id"])
        self.ask(new)

    def open_path(self, path: str) -> None:
        """A project, an older survey, or a file only the viewer knows."""
        target = Path(path)

        def open_it(client):
            try:
                project = client.post("/projects/open", path=str(target))
            except ServiceError:
                if target.is_file() and target.suffix.lower() in (".perfgs", ".ply"):
                    self._views.put(("file", str(target)))
                    return
                raise
            self.open_project(project["id"])
        self.ask(open_it)

    def pick_file(self) -> None:
        def ask(_client):
            from engine.frontend.project_hub import _dialog
            chosen = self.hub.app._viewer.call_on_main_thread(lambda: _dialog("open", [
                ("Project", "*.aertak"), ("Older project", "*.perfgs"), ("Gaussian model", "*.ply")]))
            if chosen:
                self.open_path(str(chosen))
        self.ask(ask)

    def pick_picture(self, then, kinds=(("Pictures", "*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.tif;*.tiff"),)) -> None:
        """Ask for a picture, or a file of other ``kinds``, then call ``then(path)`` on this module's thread."""
        def ask(_client):
            from engine.frontend.project_hub import _dialog
            chosen = self.hub.app._viewer.call_on_main_thread(lambda: _dialog("open", list(kinds)))
            if chosen:
                then(Path(chosen))
        self.ask(ask)

    def export(self, item: dict, to: str) -> None:
        """Copy a model, its orthophoto, surface model and mesh to a folder."""
        place, target = Path(item["products"]), Path(to)

        def copy() -> None:
            try:
                files = [Path(item["file"])]
                if place.is_dir():
                    files += [f for f in sorted(place.iterdir())
                              if f.suffix.lower() in (".tif", ".tfw", ".prj", ".vrt")]
                label = f"{(self.project or {}).get('name', 'model')} {item['name']}"
                for f in files:
                    shutil.copy2(f, target / (f"{label}.ply" if f.suffix == ".ply" else f"{label} {f.name}"
                                              if f.suffix != ".vrt" else f.name))
                count = len(files)
                if item.get("mesh_folder"):  # a folder of its own: OBJ files name their materials and textures
                    meshes = [f for f in sorted(Path(item["mesh_folder"]).iterdir()) if f.is_file()]
                    (target / f"{label} mesh").mkdir(exist_ok=True)
                    for f in meshes:
                        shutil.copy2(f, target / f"{label} mesh" / f.name)
                    count += len(meshes)
                self.say(f"Copied {count} files to {target}")
            except OSError as error:
                self.say(str(error), bad=True)
        threading.Thread(target=copy, daemon=True, name="aertak-export").start()

    @staticmethod
    def reveal(path: str) -> None:
        from engine.frontend.hub import _reveal_folder
        try:
            _reveal_folder(Path(path))
        except (OSError, AttributeError):
            pass

    # the hub's thread

    def dropped(self, paths: list[str]) -> bool:
        """Take files dropped on the window; False leaves them to the viewer."""
        from engine.survey.photos import is_photo
        from engine.survey.video import is_video

        def is_picture(path: str) -> bool:
            return is_photo(path) or is_video(path)
        if self.page == CLASSIC:
            if not any(map(is_picture, paths)):
                return False
            self.page = EXPLORER  # The viewer by itself cannot use them: make a project of them.
        if len(paths) == 1 and not is_picture(paths[0]):
            target = Path(paths[0])
            known = target.is_file() or any(target.glob("*.aertak")) or (
                (target / "survey.json").is_file() and (target / "_survey").is_dir())
            if known:
                self.open_path(str(target))
                return True
            if (target / "sparse").is_dir():
                self.page = CLASSIC
                return False
        folders = [p for p in paths if Path(p).is_dir() or is_picture(p)]
        if not folders or self.ui.take_dropped(folders):
            return True
        if self.page == PROJECT:
            self.ui.ask_add(folders)
        else:
            self.ui.ask_new(folders)
        return True

    def serve(self, command: str | None) -> str | None:
        """Show what was asked for; gives back the command for the hub unless it was taken."""
        if command and command.startswith("survey_add_paths:"):
            if self.dropped([p for p in command.split(":", 1)[1].split("|") if p]):
                command = None
        elif command and (command == "open_project" or command.startswith("open_recent:")):
            self.page = CLASSIC
        todo: dict = {}
        while True:
            try:
                kind, what = self._views.get_nowait()
            except queue.Empty:
                break
            if kind in ("show", "clear"):
                todo.pop("preview", None)
                todo.pop("show", None)
                todo.pop("clear", None)
            todo[kind] = what
        for kind, what in todo.items():
            viewer = self.hub.app._viewer
            # A training's next preview takes the place of the one in view between two frames. Paused, the view
            # would go grey under a spinner every few seconds.
            pause = kind != "preview" or self.shown[2] != "preview"
            if pause:
                viewer.suspend_rendering()
            try:
                getattr(self, f"_view_{kind}")(what)
            except Exception as error:                 # noqa: BLE001 - the hub must go on
                traceback.print_exc()
                self.say(NOT_SHOWN if out_of_memory(error) else f"Could not show it: {error}", bad=True)
            finally:
                if pause:
                    viewer.resume_rendering()
        return command

    def _view_clear(self, _what) -> None:
        self._keep_region()
        self.region = self.models = None
        self.hub._hub_clear_session(notify=False)
        self.shown, self.shown_scene, self.tiles = ("", "", ""), "", []

    def _view_file(self, path: str) -> None:
        self.page = CLASSIC
        self._keep_region()
        self.region = self.models = None
        self.shown, self.shown_scene = ("", "", ""), ""
        self.hub.projects.ask_open(Path(path))

    def _view_compare(self, what: tuple[str, str] | None) -> None:
        if what:
            self.hub.products.compare_open(Path(what[0]))
            viewer = self.hub.products.viewer
            viewer.compare_label = viewer.workspace.compare_label = what[1]
        else:
            self.hub.products.compare_close()

    def _view_show(self, what) -> None:
        from engine.frontend.project import Project
        project, chunk_id, item, align = what
        place = Path(align["place"]) if align else None
        report = {}
        if place is not None:
            try:
                report = json.loads((place / "survey.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        scene = str(report.get("scene") or "")
        model = item["file"] if item["kind"] == MODEL else ""
        if self.hub.products.viewer._compare is not None:
            self.hub.products.compare_close()
        same = self.shown[:2] == (project["id"], chunk_id) and scene and scene == self.shown_scene
        if same and model and Path(model).is_file():
            self.hub.projects._show_model_file(Path(model))
        else:
            self._keep_region()
            self.region = self.models = None
            file = Path(project["folder"]) / "chunks" / chunk_id / f"{safe_name(project['name'])}.perfgs"
            try:
                saved = Project.from_json(json.loads(file.read_text(encoding="utf-8")), file.parent)
            except (OSError, ValueError, KeyError, TypeError):
                saved = Project()
            first = saved.camera is None
            saved.dataset = (report.get("folders") or [""])[0]
            saved.scene_dir, saved.model = scene, model
            frame = report.get("frame") or {}
            if frame.get("origin"):
                saved.origin = tuple(float(v) for v in frame["origin"])
                saved.crs = frame.get("crs") or saved.crs
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps(saved.to_json(file.parent), indent=1), encoding="utf-8")
            self.hub.projects.open_project(file)
            if first:
                self._oblique()
            if align and align.get("folder"):
                self.region = ShownRegion(self.hub.app.viewer.workspace, place, Path(align["folder"]))
            if align:
                workspace = self.hub.app.viewer.workspace
                self.models = workspace.placed = ShownModels(
                    self, workspace, Path(project["folder"]) / "chunks" / chunk_id, report.get("frame") or {},
                    align["id"])
        if self.hub.app.viewer.load_failure is not None:     # Said already. A click on it tries again.
            self.shown, self.shown_scene, self.tiles = ("", "", ""), "", []
            return
        self.shown, self.shown_scene = (project["id"], chunk_id, item["id"]), scene
        self.tiles = report.get("tiles") or []
        survey = self.hub.app.viewer.workspace.survey
        if survey is not None:
            survey.show_cameras = item["kind"] != MODEL

    def _oblique(self) -> None:
        """Look at the whole scene from above the south."""
        import numpy as np

        from engine.frontend.viewer.tools import view_matrix
        rig = self.hub.app._viewer._viewer._rig
        if rig.center is None:
            return
        forward = np.array([0.0, 0.75, -0.66])
        forward /= np.linalg.norm(forward)
        rig.leave()
        rig.cam.set_from_view_matrix(view_matrix(np.asarray(rig.center) - forward * rig.radius * 1.5,
                                                 forward, (0.0, forward[2], -forward[1])))
        rig.cam.pivot_dist = rig.radius * 1.5

    def _view_preview(self, what: dict) -> None:
        import numpy as np

        from engine.data.ply import gaussians_to_snapshot
        if self.page != PROJECT or not self.follow or not self.live or self.live_run() is None:
            return
        try:
            splats = np.load(what["path"])
        except (OSError, ValueError):
            return
        data = gaussians_to_snapshot(splats)
        origin = what.get("origin") or (0.0, 0.0, 0.0)
        if any(origin):
            data["means"] = (data["means"].astype(np.float64) + np.asarray(origin)).astype(np.float32)
        self.hub.app._viewer.preview_points(data)
        if not self._preview_framed and not any(self.shown):
            self._oblique()
        self._preview_framed = True
        self.shown = (*self.shown[:2], "preview")
