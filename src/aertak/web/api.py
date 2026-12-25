"""The API under ``/api/v1``, and the web pages that use it.

The same application serves this PC's programs (``local=True``: a token, and paths on this PC
allowed) and the local network (a login or an access key, and nothing outside the projects)."""
from __future__ import annotations

import hmac
import base64
import io
import mimetypes
import os
import shutil
import tempfile
import threading
import time
import zlib
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from aertak import APP_NAME, __version__, basemap, config, feedback, placing, presets
from aertak.projects import MODEL, safe_name
from engine import computer
from engine.mesh.models import MAX_BYTES
from engine.mesh.model_readers import READERS
from engine.survey.photos import PHOTO_SUFFIXES
from engine.survey.video import AUTO
from aertak.tools import all_tools
from aertak.users import ADMIN, PERMISSIONS

PAGES = Path(__file__).parent / "static"
COOKIE = "aertak_session"
MIN_FREE = 5e9
PHOTO_SIZES = (240, 2048, 4096)
POLICY = ("default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
          "script-src 'self' 'wasm-unsafe-eval' blob: data:; worker-src 'self' blob: data:; "
          "connect-src 'self' data: blob:")
OPEN_TO_ALL = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "Range",
               "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
               "Access-Control-Expose-Headers": "Content-Range, Content-Length, Accept-Ranges, ETag"}
# Windows may call .js plain text, which browsers then refuse to run.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")


# What a request from the network needs. Reading needs nothing; a request that is not here and
# changes something needs an administrator.
NEEDS = {
    ("GET", "/projects/{project}/files/{path:path}"): "download",
    ("POST", "/projects"): "upload",
    ("POST", "/projects/{project}/chunks"): "upload",
    ("POST", "/projects/{project}/chunks/{chunk}/photos"): "upload",
    ("POST", "/projects/{project}/chunks/{chunk}/placed/files"): "upload",
    ("PATCH", "/projects/{project}/chunks/{chunk}/placed/{placed}"): "edit",
    ("DELETE", "/projects/{project}/chunks/{chunk}/placed/{placed}"): "delete",
    ("PATCH", "/projects/{project}/chunks/{chunk}"): "edit",
    ("PATCH", "/projects/{project}/items/{chunk}/{item}"): "edit",
    ("DELETE", "/projects/{project}"): "delete",
    ("DELETE", "/projects/{project}/chunks/{chunk}"): "delete",
    ("DELETE", "/projects/{project}/items/{chunk}/{item}"): "delete",
    ("POST", "/runs"): "run",
    ("POST", "/runs/{run}/stop"): "run",
    ("POST", "/runs/{run}/resume"): "run",
    ("POST", "/runs/{run}/move"): "run",
    ("DELETE", "/runs/{run}"): "run",
    ("POST", "/presets"): "run",
    ("DELETE", "/presets/{name}"): "run",
    ("PATCH", "/preferences"): "run",
    ("GET", "/feedback"): "run",
    ("POST", "/feedback"): "run",
    ("GET", "/shares"): "share",
    ("POST", "/shares"): "share",
    ("DELETE", "/shares/{token}"): "share",
    ("GET", "/keys"): ADMIN,
    ("GET", "/users"): ADMIN,
}


class NewProject(BaseModel):
    name: str
    folder: str = ""


class PathOnPC(BaseModel):
    path: str


class Name(BaseModel):
    name: str = ""


class Folders(BaseModel):
    folders: list[str]  # Or photos, or videos.
    keep: bool = False
    videos: bool | None = None  # Use the videos in the folders: None, only in those without photos.
    video_rate: float = AUTO  # Photos per second of video; 0 follows the camera.
    video_every: int = 0  # Instead, one photo every so many frames; 1: all.
    video_start: float = 0.0  # Seconds of each video to use: from,
    video_end: float = 0.0  # and to; 0: its end.
    video_blur: float = 0.0  # Leave out photos blurred by more than so many pixels; 0: none.
    video_repeat: int = 0  # Leave out photos that differ from the last by fewer than so many bits of 64; 0: none.
    video_photos: int = 0  # Following the camera, about so many from all the videos together; 0: as many as it takes.
    video_spacing: str = "slide"  # Following the camera: "slide", by how far the picture slid; "view", by what is new.
    video_colour: str = ""  # The videos' colour curve, e.g. "dji-dlog-m", turned into BT.709; "": what each file says.


class NewPlaced(PathOnPC):
    name: str = ""
    units: str = Field("", description="m, cm, mm, in, ft or the metres in one unit; empty: what the file says, or a guess")
    up: str = Field("", description="The file's up axis, y or z; empty: what the file says, or a guess")
    position: list[float] | None = Field(None, description="Of the middle of its base: easting, northing and height, "
                                         "or without GPS the scene's own x, y, z; empty: the middle of the site")
    heading_deg: float = Field(0.0, description="Clockwise seen from above")
    scale: float = 1.0


class PlacedChange(BaseModel):
    name: str | None = None
    units: str = ""
    up: str = ""
    position: list[float] | None = None
    alignment: str = Field("", description="Without GPS: the alignment whose units the position is in; empty: the newest")
    heading_deg: float | None = None
    scale: float | None = None
    visible: bool | None = None


class ItemChange(BaseModel):
    name: str | None = None
    star: bool | None = None


class Step(BaseModel):
    tool: str
    settings: dict = {}


class NewRun(BaseModel):
    project: str
    chunk: str = ""
    preset: str = ""
    steps: list[Step] | None = None
    source: str = ""
    realign: bool = False


class Move(BaseModel):
    by: int


class NewPreset(BaseModel):
    title: str
    about: str = ""
    steps: list[Step]


class NewShare(BaseModel):
    project: str
    chunk: str
    item: str


class Login(BaseModel):
    name: str
    password: str


class NewUser(Login):
    permissions: list[str] | None = None
    projects: list[str] | None = None


class UserChange(BaseModel):
    password: str | None = None
    permissions: list[str] | None = None
    projects: list[str] | None = None


class Preferences(BaseModel):
    region_points: float | None = Field(
        None, ge=50, le=100, description="Percent of the aligned points a new alignment's region holds")
    update_check: bool | None = Field(None, description="Look for a newer version on opening and offer it")


class Feedback(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=20000)
    email: str = Field("", max_length=200, description="Where an answer may go; private")
    logs: bool = Field(True, description="Attach the recent logs (public)")
    machine: bool = Field(True, description="Attach what this computer is (public)")
    pictures: list[str] = Field([], max_length=feedback.MAX_PICTURES,
                                description="Pictures in base64, any format; sent as WebP (public)")


class Settings(BaseModel):
    projects: str | None = None
    at_once: str | None = None
    web: bool | None = None
    port: int | None = None
    free_noise: bool | None = None
    basemap: str | None = None
    gpu_api: str | None = None
    gpu: str | None = None
    live_view: str | None = None
    video_card: bool | None = None


def make_app(service, local: bool) -> FastAPI:
    lib, users = service.library, service.users
    app = FastAPI(title=APP_NAME, version=__version__, docs_url="/api/docs", redoc_url=None,
                  openapi_url="/api/openapi.json")

    @app.exception_handler(ValueError)
    def bad_value(_request, error):
        return JSONResponse({"detail": str(error)}, 400)

    @app.exception_handler(OSError)
    def bad_file(_request, error):
        return JSONResponse({"detail": str(error)}, 500)

    @app.middleware("http")
    async def guard(request: Request, go):
        shared = request.url.path.startswith("/s/")
        if shared and request.method == "OPTIONS":
            return Response(status_code=204, headers=OPEN_TO_ALL)
        origin = request.headers.get("origin")
        if origin and request.method not in ("GET", "HEAD") and (
                origin.split("://", 1)[-1] != request.headers.get("host")):
            return JSONResponse({"detail": "that page may not use this server"}, 403)
        reply = await go(request)
        reply.headers["X-Content-Type-Options"] = "nosniff"
        reply.headers["X-Frame-Options"] = "DENY"
        reply.headers["Referrer-Policy"] = "no-referrer"
        reply.headers.setdefault("Cache-Control", "no-cache")
        if not request.url.path.startswith("/api/docs"):
            reply.headers["Content-Security-Policy"] = POLICY
        if shared:
            reply.headers.update(OPEN_TO_ALL)
        return reply

    def who(request: Request) -> str:
        """Who is asking; 401 when nobody we know."""
        kind, _, given = request.headers.get("authorization", "").partition(" ")
        given = given.strip() if kind.lower() == "bearer" else ""
        if local:
            if not hmac.compare_digest(given.encode(), service.token.encode()):
                raise HTTPException(401, "not allowed")
            service.touched = time.time()
            return "this PC"
        user = users.of_key(given) if given else users.of_session(request.cookies.get(COOKIE))
        if user is None:
            raise HTTPException(401, "log in first")
        request.state.rights = ({"permissions": [p for p in PERMISSIONS if p != ADMIN], "projects": None}
                                if given else users.rights(user))
        return user

    def sees(request: Request, project_id: str) -> bool:
        if local:
            return True
        mine = request.state.rights["projects"]
        return mine is None or project_id in mine

    def find(request: Request, name: str):
        """The project, if who is asking may see it."""
        if local:
            return lib.find(name)
        try:
            found = lib.find(name)
        except ValueError:
            found = None
        if found is None or not sees(request, found.id):
            raise HTTPException(404, "no such project")
        return found

    def allowed(request: Request, _user: str = Depends(who)) -> None:
        """403 or 404 unless who is asking may do this."""
        if local:
            return
        path = request.scope["route"].path.removeprefix("/api/v1")
        need = NEEDS.get((request.method, path), None if request.method in ("GET", "HEAD") else ADMIN)
        if need and need not in request.state.rights["permissions"]:
            raise HTTPException(403, "you do not have permission to do that")
        asked = request.path_params
        if "project" in asked:
            find(request, asked["project"])
        if "run" in asked:
            try:
                project = lib.queue.get(asked["run"])["project"]
            except ValueError:
                project = None
            if project is None or not sees(request, project):
                raise HTTPException(404, "no such run")

    def this_pc() -> None:
        if not local:
            raise HTTPException(403, "only possible on the PC that runs Aertak")

    api = APIRouter(prefix="/api/v1", dependencies=[Depends(allowed)])

    def tell(project) -> dict:
        data = lib.full(project)
        return data if local else _public(data)

    @api.get("/ping")
    def ping():
        return {"app": APP_NAME, "version": __version__, "stamp": service.stamp, "pid": os.getpid(),
                "busy": lib.busy}

    @api.get("/state")
    def state(project: str = "", run: str = "", item: str = "", after: int = 0, watch: str = ""):
        """All that Studio shows, in one answer."""
        this_pc()
        if watch:
            lib.queue.watch(watch)
        out = {"runs": list(lib.queue.runs), "projects": all_projects(), "project": None, "log": None}
        if project:
            found = lib.find(project)
            out["project"] = lib.full(found)
            mine = lib.runs_of(found)
            live = [r for r in mine if r["state"] == "running"] or [
                r for r in mine if r["state"] == "queued"] or mine[-1:]
            if live:
                fresh = (live[0]["id"], _now(live[0])) != (run, item)
                out["log"] = {"run": live[0]["id"], "fresh": fresh,
                              **run_log(live[0]["id"], 0 if fresh else after)}
        return out

    @api.get("/me")
    def me(request: Request, user: str = Depends(who)):
        rights = {"permissions": list(PERMISSIONS)} if local else request.state.rights
        return {"user": user, "permissions": rights["permissions"]}

    @api.get("/tools")
    def tools():
        return [t.to_json() for t in all_tools().values()]

    @api.get("/presets")
    def list_presets():
        return {"default": presets.DEFAULT, "presets": [{"name": k, **v} for k, v in presets.presets().items()]}

    @api.post("/presets")
    def save_preset(new: NewPreset):
        return {"name": presets.save(new.title, [s.model_dump() for s in new.steps], new.about)}

    @api.delete("/presets/{name}")
    def remove_preset(name: str):
        presets.remove(name)
        return {}

    def all_projects():
        found = []
        for p in list(lib._projects.values()):
            try:
                found.append(lib.brief(p) if local else _public(lib.brief(p)))
            except (OSError, ValueError) as error:
                print(f"[projects] {p.name}: {error}", flush=True)
        return sorted(found, key=lambda b: -b["created"])

    @api.get("/projects")
    def projects(request: Request):
        return [p for p in all_projects() if sees(request, p["id"])]

    @api.post("/projects")
    def new_project(new: NewProject, user: str = Depends(who)):
        if new.folder:
            this_pc()
        made = lib.create(new.name, new.folder, "studio" if local else "web")
        if not local:
            users.let_see(user, made.id)
        return tell(made)

    @api.post("/projects/open")
    def open_project(where: PathOnPC):
        this_pc()
        return tell(lib.open(where.path))

    @api.get("/projects/{project}")
    def one_project(project: str):
        return tell(lib.find(project))

    @api.delete("/projects/{project}")
    def remove_project(project: str, files: bool = False):
        lib.remove(lib.find(project), files)
        return {}

    @api.get("/projects/{project}/thumb")
    def thumb(project: str):
        path = lib.thumb(lib.find(project))
        if path is None:
            raise HTTPException(404, "no picture yet")
        return FileResponse(path, headers={"Cache-Control": "no-cache"})

    @api.post("/projects/{project}/chunks")
    def new_chunk(project: str, new: Name):
        return lib.find(project).add_chunk(new.name.strip()[:60])

    @api.patch("/projects/{project}/chunks/{chunk}")
    def rename_chunk(project: str, chunk: str, new: Name):
        p = lib.find(project)
        p.chunk(chunk)["name"] = new.name.strip()[:60] or p.chunk(chunk)["name"]
        p.save()
        return {}

    @api.delete("/projects/{project}/chunks/{chunk}")
    def remove_chunk(project: str, chunk: str):
        lib.remove_chunk(lib.find(project), chunk)
        return {}

    @api.post("/projects/{project}/chunks/{chunk}/folders")
    def add_folders(project: str, chunk: str, new: Folders):
        this_pc()
        lib.add_folders(lib.find(project), chunk, new.folders, new.keep, new.videos, new.video_rate,
                        new.video_every, new.video_start, new.video_end, new.video_blur, new.video_repeat,
                        new.video_photos, new.video_spacing, new.video_colour)
        return {}

    @api.post("/projects/{project}/chunks/{chunk}/photos")
    def upload(project: str, chunk: str, files: list[UploadFile], folder: str = ""):
        p = lib.find(project)
        target = lib.upload_folder(p, chunk, folder)
        saved, skipped = 0, []
        for file in files:
            name = safe_name(Path(file.filename or "").name)
            if not name or Path(name).suffix.lower() not in PHOTO_SUFFIXES:
                skipped.append(file.filename)
                continue
            if shutil.disk_usage(target).free < MIN_FREE:
                raise HTTPException(507, "the disk is full")
            part = target / f"{name}.part"
            with part.open("wb") as out:
                shutil.copyfileobj(file.file, out, 1 << 20)
            os.replace(part, target / name)
            saved += 1
        return {"saved": saved, "skipped": skipped, "photos": lib.uploaded(p, chunk, target)}

    @api.get("/projects/{project}/chunks/{chunk}/placed")
    def placed_models(project: str, chunk: str):
        """The 3D models placed in a chunk, for example a planned house."""
        return placing.models_of(lib.find(project), chunk)

    @api.post("/projects/{project}/chunks/{chunk}/placed")
    def place_model(project: str, chunk: str, new: NewPlaced):
        """Import a 3D model from a file on this PC."""
        this_pc()
        return placing.add(lib.find(project), chunk, **new.model_dump())

    @api.post("/projects/{project}/chunks/{chunk}/placed/files")
    def upload_model(project: str, chunk: str, files: list[UploadFile], name: str = "", units: str = "", up: str = ""):
        """Import a 3D model: its file, with the materials and textures it names, all in one request."""
        p = lib.find(project)
        names = [safe_name(Path((f.filename or "").replace("\\", "/")).name) for f in files]
        main = [n for n in names if Path(n).suffix.lower() in READERS] or names[:1]
        if len(main) != 1 or not main[0]:
            raise ValueError("send one 3D model at a time, with its materials and textures")
        if sum(f.size or 0 for f in files) > MAX_BYTES:
            raise HTTPException(413, f"the files are larger than {MAX_BYTES // 1_000_000} MB")
        with tempfile.TemporaryDirectory(prefix="aertak-model-") as folder:
            for file, plain in zip(files, names):
                if plain:
                    with (Path(folder) / plain).open("wb") as out:
                        shutil.copyfileobj(file.file, out, 1 << 20)
            return placing.add(p, chunk, Path(folder) / main[0], name, units, up)

    @api.patch("/projects/{project}/chunks/{chunk}/placed/{placed}")
    def change_placed(project: str, chunk: str, placed: str, new: PlacedChange):
        """Move, turn, scale, name, show or hide a placed model, or correct its unit and up axis."""
        return placing.change(lib.find(project), chunk, placed, **new.model_dump(exclude_none=True))

    @api.delete("/projects/{project}/chunks/{chunk}/placed/{placed}")
    def remove_placed(project: str, chunk: str, placed: str):
        placing.remove(lib.find(project), chunk, placed)
        return {}

    @api.patch("/projects/{project}/items/{chunk}/{item}")
    def change_item(project: str, chunk: str, item: str, new: ItemChange):
        p = lib.find(project)
        p.item(chunk, item)
        if new.star:
            for other in p.items(chunk):
                if other["star"]:
                    p.label(chunk, other["id"], star=False)
        p.label(chunk, item, **new.model_dump(exclude_none=True))
        return {}

    @api.delete("/projects/{project}/items/{chunk}/{item}")
    def remove_item(project: str, chunk: str, item: str):
        lib.remove_item(lib.find(project), chunk, item)
        return {}

    @api.get("/projects/{project}/items/{chunk}/{item}/log")
    def log(project: str, chunk: str, item: str, after: int = 0):
        p = lib.find(project)
        p.item(chunk, item)
        return lib.log(p, chunk, item, after)

    @api.get("/projects/{project}/items/{chunk}/{item}/files")
    def files(project: str, chunk: str, item: str):
        return lib.files(lib.find(project), chunk, item)

    @api.get("/projects/{project}/items/{chunk}/{item}/tiles")
    def tiles(project: str, chunk: str, item: str):
        this_pc()
        return lib.tiles(lib.find(project), chunk, item)

    views = service.views

    @api.get("/projects/{project}/items/{chunk}/{item}/view")
    def view(project: str, chunk: str, item: str):
        """A model's 3D scene and maps, for a viewer."""
        p = lib.find(project)
        return views.about(p, views.model(p, chunk, item),
                           f"/api/v1/projects/{p.id}/items/{chunk}/{item}/view", "/api/v1/basemap")

    @api.get("/projects/{project}/items/{chunk}/{item}/view/scene.rad")
    def view_scene(project: str, chunk: str, item: str):
        p = lib.find(project)
        return _scene(views, p, views.model(p, chunk, item))

    @api.get("/projects/{project}/items/{chunk}/{item}/view/mesh/{name}")
    def view_mesh(project: str, chunk: str, item: str, name: str):
        """A GLB tile of the model's mesh, as its mesh.json lists them."""
        p = lib.find(project)
        return _glb(views.mesh_file, p, views.model(p, chunk, item), name)

    @api.get("/projects/{project}/items/{chunk}/{item}/view/placed/{name}")
    def view_placed(project: str, chunk: str, item: str, name: str):
        """The GLB of a placed model that is shown in the model's 3D scene."""
        p = lib.find(project)
        return _glb(views.placed_file, p, views.model(p, chunk, item), name)

    @api.get("/projects/{project}/items/{chunk}/{item}/view/{name}/tiles.json")
    def view_map(project: str, chunk: str, item: str, name: str, request: Request):
        p = lib.find(project)
        here = str(request.base_url) + f"api/v1/projects/{p.id}/items/{chunk}/{item}/view/{name}"
        return views.map(p, views.model(p, chunk, item), name, here)

    @api.get("/projects/{project}/items/{chunk}/{item}/view/{name}/tiles/{z}/{x}/{y}.png")
    def view_tile(project: str, chunk: str, item: str, name: str, z: int, x: int, y: int):
        """An orthophoto or surface map tile (XYZ, web Mercator)."""
        p = lib.find(project)
        return _tile(views.png(p, views.model(p, chunk, item), name, z, x, y))

    @api.get("/basemap/{source}/{z}/{x}/{y}.png")
    def ground_tile(source: str, z: int, x: int, y: int):
        """A tile of a background map."""
        return _ground(source, z, x, y)

    @api.get("/projects/{project}/chunks/{chunk}/photos")
    def photos(project: str, chunk: str):
        p = lib.find(project)
        p.chunk(chunk)
        found = lib.photos(p, chunk)
        return {"photos": [{"name": f.name, **({"path": str(f)} if local else {})} for f in found],
                "version": f"{zlib.crc32(chr(10).join(map(str, found)).encode()):08x}"}

    @api.get("/projects/{project}/chunks/{chunk}/photos/{number}.jpg")
    def photo(project: str, chunk: str, number: int, size: int = 2048):
        p = lib.find(project)
        p.chunk(chunk)
        return Response(lib.photo(p, chunk, number, min((s for s in PHOTO_SIZES if s >= size),
                                                        default=PHOTO_SIZES[-1])),
                        media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

    @api.get("/shares")
    def shares(request: Request):
        return [{"token": t, **s} for t, s in list(views.shares.items()) if sees(request, s["project"])]

    @api.post("/shares")
    def share(new: NewShare, request: Request):
        """A link that opens one model, its maps and its tiles without a login."""
        return views.share(find(request, new.project), new.chunk, new.item)

    @api.delete("/shares/{token}")
    def unshare(token: str, request: Request):
        found = views.shares.get(token)
        if found and not sees(request, found["project"]):
            raise HTTPException(404, "no such link")
        views.unshare(token)
        return {}

    @api.get("/projects/{project}/files/{path:path}")
    def download(project: str, path: str):
        found = lib.file(lib.find(project), path)
        return FileResponse(found, filename=found.name)

    @api.get("/runs")
    def runs(request: Request):
        return [r if local else _public(r) for r in list(lib.queue.runs) if sees(request, r["project"])]

    @api.post("/runs")
    def new_run(new: NewRun, request: Request):
        run = lib.run(find(request, new.project), new.chunk, new.preset,
                      [s.model_dump() for s in new.steps] if new.steps else None, new.source, new.realign)
        return run if local else _public(run)

    @api.get("/runs/{run}")
    def one_run(run: str):
        found = lib.queue.get(run)
        return found if local else _public(found)

    @api.get("/runs/{run}/log")
    def run_log(run: str, after: int = 0):
        r = lib.queue.get(run)
        item = _now(r)
        return {"item": item, **lib.log(lib.find(r["project"]), r["chunk"], item, after)}

    @api.post("/runs/{run}/stop")
    def stop(run: str):
        lib.queue.stop(run)
        return {}

    @api.post("/runs/{run}/resume")
    def resume(run: str):
        lib.queue.resume(run)
        return {}

    @api.post("/runs/{run}/move")
    def move(run: str, how: Move):
        lib.queue.move(run, how.by)
        return {}

    @api.post("/runs/{run}/watch")
    def watch(run: str):
        this_pc()
        lib.queue.watch(run)
        return {}

    @api.delete("/runs/{run}")
    def forget(run: str):
        lib.queue.forget(run)
        return {}

    @api.get("/preferences")
    def get_preferences():
        """What new work starts from, and whether to look for updates."""
        s = config.settings()
        return {"region_points": s["region_points"], "update_check": s["update_check"]}

    @api.patch("/preferences")
    def set_preferences(new: Preferences):
        values = new.model_dump(exclude_none=True)
        if "region_points" in values:
            lib.keep_regions()
        config.change(**values)
        return get_preferences()

    @api.get("/feedback")
    def feedback_contents():
        """What a feedback report would send along: this machine's code and description, and the logs' names."""
        return {"sender": computer.code(), "machine": feedback.machine(), "logs": ["runs.log", *feedback.logs()]}

    @api.post("/feedback")
    def send_feedback(new: Feedback):
        """Send feedback to the developer, as a public GitHub issue with the pictures, the latest
        session's logs and the machine description. The email stays private."""
        try:
            return feedback.send(new.title, new.description, new.email, new.logs, new.machine,
                                 [base64.b64decode(p) for p in new.pictures])
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        except OSError as error:
            raise HTTPException(502, f"studio.aertak.com could not be reached: {error}") from None

    @api.get("/settings")
    def get_settings():
        this_pc()
        return {**config.settings(), "web_on": service.web is not None, "web_error": service.web_error,
                "address": service.address(), "users": sorted(users.data["users"])}

    @api.patch("/settings")
    def set_settings(new: Settings):
        this_pc()
        values = new.model_dump(exclude_none=True)
        if values.get("at_once", "smart") not in ("smart", "one"):
            raise ValueError("at_once is smart or one")
        if not 1024 <= values.get("port", 8870) <= 65535:
            raise ValueError("the port must be between 1024 and 65535")
        if values.get("gpu_api", "auto") not in config.GPU_CHOICES:
            raise ValueError(f"gpu_api is one of {', '.join(config.GPU_CHOICES)}")
        config.change(**values)
        if "web" in values or "port" in values:
            service.set_web(bool(config.settings()["web"]))
        return get_settings()

    @api.get("/users")
    def list_users():
        return {"permissions": [{"id": k, "title": v} for k, v in PERMISSIONS.items()], "users": users.all()}

    @api.post("/users")
    def set_user(new: NewUser):
        """A new user. On the PC that runs Aertak, without ``permissions``: a user's new password."""
        if local and new.permissions is None:
            users.set_password(new.name, new.password)
        else:
            users.add(new.name, new.password, new.permissions or [], new.projects)
        if config.settings()["web"] and service.web is None:
            service.set_web(True)
        return {}

    @api.patch("/users/{name}")
    def change_user(name: str, new: UserChange):
        users.change(name, **new.model_dump(exclude_unset=True))
        return {}

    @api.delete("/users/{name}")
    def remove_user(name: str, user: str = Depends(who)):
        if name == user:
            raise ValueError("you cannot delete yourself")
        users.remove(name)
        return {}

    @api.get("/keys")
    def keys():
        return users.keys()

    @api.post("/keys")
    def new_key(new: Name):
        return {"key": users.new_key(new.name)}

    @api.delete("/keys/{key}")
    def remove_key(key: str):
        users.remove_key(key)
        return {}

    @api.post("/shutdown")
    def shutdown():
        this_pc()
        threading.Timer(0.3, service.closing.set).start()
        return {}

    app.include_router(api)
    if not local:
        @app.post("/api/v1/login", tags=["login"])
        def login(new: Login, request: Request, response: Response):
            token = users.login(new.name, new.password, request.client.host if request.client else "?")
            if token is None:
                raise HTTPException(401, "wrong name or password")
            response.set_cookie(COOKIE, token, httponly=True, samesite="strict", max_age=7 * 24 * 3600)
            return {"user": new.name.strip().lower()}

        @app.post("/api/v1/logout", tags=["login"])
        def logout(request: Request, response: Response):
            users.logout(request.cookies.get(COOKIE, ""))
            response.delete_cookie(COOKIE)
            return {}

        def shared(token: str):
            try:
                return views.shared(token)
            except ValueError as error:
                raise HTTPException(404, str(error)) from None

        @app.get("/s/{token}", tags=["shared"], include_in_schema=False)
        def shared_page(token: str):
            shared(token)
            return FileResponse(PAGES / "share.html")

        @app.get("/s/{token}/view", tags=["shared"])
        def shared_view(token: str):
            return views.about(*shared(token), f"/s/{token}", f"/s/{token}/basemap")

        @app.get("/s/{token}/scene.rad", tags=["shared"])
        def shared_scene(token: str):
            """The 3D scene, for Spark and other readers of .rad."""
            return _scene(views, *shared(token))

        @app.get("/s/{token}/mesh/{name}", tags=["shared"])
        def shared_mesh(token: str, name: str):
            """A GLB tile of the shared model's mesh."""
            return _glb(views.mesh_file, *shared(token), name)

        @app.get("/s/{token}/placed/{name}", tags=["shared"])
        def shared_placed(token: str, name: str):
            """The GLB of a placed model that is shown in the shared model's 3D scene."""
            return _glb(views.placed_file, *shared(token), name)

        @app.get("/s/{token}/{name}/tiles.json", tags=["shared"])
        def shared_map(token: str, name: str, request: Request):
            return views.map(*shared(token), name, f"{request.base_url}s/{token}/{name}")

        @app.get("/s/{token}/{name}/tiles/{z}/{x}/{y}.png", tags=["shared"])
        def shared_tile(token: str, name: str, z: int, x: int, y: int):
            """An orthophoto or surface map tile (XYZ, web Mercator)."""
            return _tile(views.png(*shared(token), name, z, x, y))

        @app.get("/s/{token}/basemap/{source}/{z}/{x}/{y}.png", tags=["shared"])
        def shared_ground(token: str, source: str, z: int, x: int, y: int):
            shared(token)
            return _ground(source, z, x, y)

        app.mount("/", StaticFiles(directory=PAGES, html=True), name="pages")
    return app


def _now(run: dict) -> str:
    """The alignment or model a run is making."""
    step = next((s for s in run["steps"] if s["state"] in ("running", "failed", "stopped")), run["steps"][-1])
    return step["item"]


def _blank() -> bytes:
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGBA", (256, 256)).save(out, "PNG")
    return out.getvalue()


BLANK = _blank()


def _tile(data: bytes | None) -> Response:
    return Response(data or BLANK, media_type="image/png", headers={"Cache-Control": "private, max-age=300"})


def _ground(source: str, z: int, x: int, y: int) -> Response:
    data = basemap.tile(source, z, x, y)
    if data is None:
        raise HTTPException(404, "no map here")
    return Response(data, media_type="image/png" if data[:4] == b"\x89PNG" else "image/jpeg",
                    headers={"Cache-Control": "private, max-age=604800"})


def _scene(views, project, item) -> FileResponse:
    path = views.scene_file(project, item)
    if views.scene(project, item)["state"] != "ready":
        raise HTTPException(503, "the 3D view is being prepared; try again in a minute",
                            headers={"Retry-After": "10"})
    return FileResponse(path, media_type="application/octet-stream", filename=f"{safe_name(project.name)}.rad")


def _glb(find, project, item, name: str) -> FileResponse:
    try:
        path = find(project, item, name)
    except ValueError as error:
        raise HTTPException(404, str(error)) from None
    return FileResponse(path, media_type="model/gltf-binary", filename=path.name,
                        headers={"Cache-Control": "private, max-age=300"})


PRIVATE = {"folder", "file", "place", "job", "log", "preview", "folders", "products", "from",
           "ortho_place", "mesh_folder"}


def _public(data):
    """``data`` without this PC's paths."""
    if isinstance(data, dict):
        return {k: _public(v) for k, v in data.items()
                if k not in PRIVATE and not (k == "model" and isinstance(v, str) and data.get("kind") == MODEL)}
    if isinstance(data, list):
        return [_public(v) for v in data]
    return data
