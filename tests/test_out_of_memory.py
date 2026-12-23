"""Other programs can use up the memory: the viewer waits for it, and a run stops with a plain message."""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
from importlib.metadata import version
from types import SimpleNamespace

import numpy as np
import pytest

from aertak.studio.link import StudioLink
from engine.backend.compute.gpu import GpuRuntime
from engine.backend.errors import NOT_SHOWN, out_of_memory
from engine.backend.memory import buffers
from engine.data.dataset import simple_camera
from engine.frontend.viewer.session import MODE_HUB, Session
from engine.frontend.viewer.viewer import Viewer
from engine.frontend.viewer.viewer_control import ViewerSession

METAL = ("m_device->rhi_device()->waitForFences(...) failed with error: -2147024882 (SLANG_E_OUT_OF_MEMORY)\n\n"
         "RHI messages:\nlayer: Metal command buffer error: Insufficient Memory "
         "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)")


def test_lack_of_memory_is_recognised():
    assert out_of_memory(RuntimeError(METAL))
    assert out_of_memory("vkAllocateMemory: VK_ERROR_OUT_OF_DEVICE_MEMORY")
    assert not out_of_memory(RuntimeError("VK_ERROR_DEVICE_LOST"))
    with pytest.raises(RuntimeError) as hidden:     # as a frame that is refused while it is recorded
        try:
            _fail()
        finally:
            raise RuntimeError("Command encoder is finished")
    assert out_of_memory(hidden.value)


def test_the_message_names_the_mac(monkeypatch):
    from aertak.work import __main__ as work
    monkeypatch.setattr(work.sys, "platform", "darwin")
    assert work.in_words(RuntimeError(METAL)) == "The Mac ran out of memory. Close other programs, then continue."


def _fail(*_args):
    raise RuntimeError(METAL)


def test_work_lost_in_the_viewer_stops_the_training():
    viewer = object.__new__(Viewer)
    viewer.state = Session(MODE_HUB)
    for name in ("_stop_training", "_pause_event", "_closed_by_user"):
        setattr(viewer, name, threading.Event())
    runtime = GpuRuntime(SimpleNamespace(wait_for_submit=_fail, wait_for_idle=_fail))
    runtime.on_failure = viewer._note_gpu_failure
    session = ViewerSession(viewer, viewer.state)
    session.checkpoint()
    with pytest.raises(RuntimeError):
        runtime.wait_for_submit(1)
    with pytest.raises(RuntimeError) as stopped:
        session.checkpoint()
    assert out_of_memory(stopped.value)
    viewer.clear_stop_request()      # the next run starts afresh
    session.checkpoint()


# Loading a scene or a model: what was lost is only known at the end.
def _points(n: int) -> dict:
    means = np.random.default_rng(0).normal(size=(n, 3)).astype(np.float32)
    return dict(means=means, log_scales=np.full((n, 3), -2.0, np.float32),
                rot_quats=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
                opacities=np.full(n, 0.9, np.float32), color_logits=np.ones((n, 3), np.float32))


def _loads_again(viewer, count: int) -> None:
    assert viewer.preview_points(_points(count)) == count
    assert viewer.load_failure is None and viewer._has_data
    assert np.allclose(viewer._read_means(), _points(count)["means"])


@pytest.mark.parametrize("load", ["preview_points", "show_model"])
def test_a_scene_lost_on_the_way_is_not_shown(gpu_device, monkeypatch, load):
    viewer = Viewer(gpu_device, width=64, height=64, max_splats=64)
    _loads_again(viewer, 20)
    with monkeypatch.context() as short:
        short.setattr(viewer.runtime, "wait_for_idle", _fail)
        with pytest.raises(RuntimeError):
            getattr(viewer, load)(_points(30))
    assert out_of_memory(viewer.load_failure) and not viewer._has_data
    _loads_again(viewer, 30)


def test_a_loss_told_to_another_thread_counts_too(gpu_device, monkeypatch):
    viewer = Viewer(gpu_device, width=64, height=64, max_splats=64)
    viewer._note_gpu_failure(RuntimeError(METAL))
    _loads_again(viewer, 20)         # that was before this load
    upload = viewer._pipeline.set_gaussians

    def told_elsewhere(**values):
        upload(**values)
        viewer._note_gpu_failure(RuntimeError(METAL))
    monkeypatch.setattr(viewer._pipeline, "set_gaussians", told_elsewhere)
    with pytest.raises(RuntimeError):
        viewer.preview_points(_points(30))
    assert viewer.load_failure is viewer.gpu_failure and not viewer._has_data


def test_the_viewer_survives_buffers_that_could_not_be_made(gpu_device, monkeypatch):
    viewer = Viewer(gpu_device, width=64, height=64, max_splats=64)
    _loads_again(viewer, 20)
    allocate = buffers.allocate_viewer

    def refuse(device, **sizes):     # without a device it only counts the bytes
        return _fail() if device else allocate(device, **sizes)
    with monkeypatch.context() as short:
        short.setattr(buffers, "allocate_viewer", refuse)
        with pytest.raises(RuntimeError):     # a larger window: the old picture stays
            viewer._grow_frame(200, 200)
        assert (viewer.width, viewer._pipeline.width) == (64, 64) and viewer._has_data
        assert np.allclose(viewer._read_means(), _points(20)["means"])
        camera = simple_camera(64, 64, eye=(0.0, 0.0, -5.0), target=(0.0, 0.0, 0.0))
        assert viewer.render_image(camera, 64, 64).max() > 0.1
        with pytest.raises(RuntimeError):     # a larger scene: the old buffers are gone
            viewer.preview_points(_points(100))
        assert viewer.load_failure is not None and not viewer._has_data
        with pytest.raises(RuntimeError):     # still too little
            viewer.preview_points(_points(10))
    _loads_again(viewer, 10)
    _loads_again(viewer, 100)


def test_a_refused_frame_stops_drawing_the_model_and_says_it_once(gpu_device, capsys):
    viewer = Viewer(gpu_device, width=64, height=64, max_splats=64, state=Session(MODE_HUB))
    _loads_again(viewer, 20)
    for _ in range(3):
        viewer._stop_drawing(RuntimeError(METAL))
    assert not viewer._has_data and out_of_memory(viewer.load_failure)
    assert [n.text for n in viewer.state.snapshot().notices] == [NOT_SHOWN]
    assert capsys.readouterr().out.count("a frame refused for lack of memory: 20 splats") == 1
    _loads_again(viewer, 20)


def test_a_refused_frame_lets_go_of_the_memory_it_had(gpu_device):
    """A model opened after the refusal, however small, got the buffers of the large one."""
    viewer = Viewer(gpu_device, width=64, height=64, max_splats=64, state=Session(MODE_HUB))
    _loads_again(viewer, 20)
    first = viewer._pipeline.max_sort_pairs
    viewer._grow_pairs(40 * first, 30 * first)
    assert viewer._pipeline.max_sort_pairs == 40 * first
    viewer._stop_drawing(RuntimeError(METAL))
    assert viewer._pipeline.buffers is None
    camera = simple_camera(64, 64, eye=(0.0, 0.0, -5.0), target=(0.0, 0.0, 0.0))
    assert viewer.render_image(camera, 64, 64) is None
    _loads_again(viewer, 20)
    assert viewer._pipeline.max_sort_pairs == first


def test_a_model_with_many_huge_splats_is_drawn_within_bounds(gpu_device, monkeypatch):
    """The splat sizes of the model in issue 34, seen from close by: they asked for hundreds of millions
    of sort pairs. The buffer stops at its share of the memory, and it draws."""
    n, rng = 150_000, np.random.default_rng(0)
    size = np.exp(np.interp(rng.random(n), [0, 0.5, 0.9, 0.99, 0.999, 1],
                            np.log([0.05, 0.626, 3.7, 15.1, 38.4, 663.0])))
    scene = _points(n)
    scene["means"] *= np.array([150, 150, 15], np.float32)
    scene["log_scales"] = np.repeat(np.log(size)[:, None], 3, 1).astype(np.float32)
    viewer = Viewer(gpu_device, width=1024, height=576, max_splats=n, max_sort_pairs=1_000_000)
    viewer.show_model(scene)
    camera = simple_camera(1024, 576, eye=(0.0, -40.0, 20.0), target=(0.0, 0.0, 0.0))
    monkeypatch.setattr(viewer, "_pair_limit", lambda: 4_000_000)

    def frames() -> int:
        for k in range(20):
            viewer._pipeline.rasterizer.set_frame_size(1024, 576)
            viewer._pipeline.buffers.primitive.active_count.storage.copy_from_numpy(
                np.array([viewer._lod_count(False, camera) or n], np.uint32))
            viewer._pipeline.rasterize(camera)
            viewer.runtime.wait_for_idle()
            if not viewer._check_sort_overflow():
                return k
        raise AssertionError("it never stops drawing again")
    assert frames() > 0 and viewer._pipeline.max_sort_pairs == 4_000_000
    assert viewer._pair_fraction < 1.0 and viewer._pipeline.read_output_image()[..., :3].max() > 0.1


def test_a_refused_larger_sort_buffer_is_not_lost_work(gpu_device, monkeypatch, capsys):
    """The old one goes on with the most visible splats, and a training that shares the card is not stopped."""
    viewer = Viewer(gpu_device, width=64, height=64, max_splats=64, max_sort_pairs=256)
    _loads_again(viewer, 20)
    viewer._lod_ready = True
    viewer.workspace.hide_big = True     # big splats already hidden: the viewer's first answer (#150)
    allocate = buffers.allocate_viewer
    stats = viewer._pipeline.buffers.sort.stats.storage
    stats.copy_from_numpy(np.array([900, 1], np.uint32))
    with monkeypatch.context() as short:
        short.setattr(buffers, "allocate_viewer",
                      lambda device, **sizes: _fail() if device else allocate(device, **sizes))
        assert viewer._check_sort_overflow()
    assert viewer.gpu_failure is None and viewer._has_data
    assert viewer._pipeline.max_sort_pairs == 256 and viewer._pair_fraction < 1.0
    assert "sort pairs, 64x64" in capsys.readouterr().out
    assert np.allclose(viewer._read_means(), _points(20)["means"])


def test_counters_that_cannot_be_read_are_lost_work(gpu_device, monkeypatch):
    viewer = Viewer(gpu_device, width=64, height=64, max_splats=64)
    _loads_again(viewer, 20)
    lost = SimpleNamespace(storage=SimpleNamespace(to_numpy=_fail))
    monkeypatch.setattr(viewer._pipeline, "buffers", SimpleNamespace(sort=SimpleNamespace(stats=lost)))
    with pytest.raises(RuntimeError):
        viewer._check_sort_overflow()
    assert out_of_memory(viewer.gpu_failure) and viewer.gpu_failure.__traceback__ is None


def test_studio_says_it_once_and_a_click_tries_again(tmp_path):
    said, opened = [], []
    viewer = SimpleNamespace(load_failure=RuntimeError(METAL), suspend_rendering=lambda: None,
                             resume_rendering=lambda: None, workspace=SimpleNamespace(survey=None))
    link = object.__new__(StudioLink)
    link._views = queue.Queue()
    link.shown, link.shown_scene, link.tiles = ("p", "c", "old"), "old", [1]
    link.region = None
    link._keep_region = link._oblique = lambda: None
    link.say = lambda text, bad=False: said.append((text, bad))
    link.hub = SimpleNamespace(
        app=SimpleNamespace(_viewer=viewer, viewer=viewer), projects=SimpleNamespace(open_project=opened.append),
        products=SimpleNamespace(viewer=SimpleNamespace(_compare=None)))
    show = "show", ({"id": "p", "name": "P", "folder": str(tmp_path)}, "c", {"id": "a", "kind": "alignment"}, None)
    link._views.put(show)
    link.serve(None)
    assert opened and not said and link.shown == ("", "", "")
    viewer.load_failure = None
    link._views.put(show)
    link.serve(None)
    assert link.shown == ("p", "c", "a")
    link.hub.projects.open_project = _fail
    link._views.put(show)
    link.serve(None)
    assert said == [(NOT_SHOWN, True)]


def test_the_next_preview_of_a_training_does_not_pause_the_view():
    """A paused view goes grey under a spinner: every few seconds, all through a training."""
    done = []
    viewer = SimpleNamespace(suspend_rendering=lambda: done.append("pause"),
                             resume_rendering=lambda: done.append("resume"))
    link = object.__new__(StudioLink)
    link._views, link.shown = queue.Queue(), ("", "", "")
    link.hub = SimpleNamespace(app=SimpleNamespace(_viewer=viewer))

    def view(what):
        done.append(what)
        link.shown = ("", "", "preview")

    link._view_preview = view
    for name in ("first", "second"):
        link._views.put(("preview", name))
        link.serve(None)
    assert done == ["pause", "first", "resume", "second"]


# In a process of its own: a mistake here aborts it or waits forever.
METAL_SCRIPT = '''
import os, sys, time
import numpy as np, slangpy as spy
from engine.backend.compute.device import create_device
from engine.backend.compute.gpu import GpuRuntime
from engine.backend.errors import out_of_memory

pretend = sys.argv[2] == "pretend"
runtime = GpuRuntime(create_device(backend=sys.argv[1]))
device = runtime.device
usage = spy.BufferUsage.copy_source | spy.BufferUsage.copy_destination | spy.BufferUsage.shader_resource
data = np.arange(1024, dtype=np.uint32)
source = device.create_buffer(size=data.nbytes, usage=usage, data=data)
target = device.create_buffer(size=data.nbytes, usage=usage)

def copy():
    batch = runtime.command_batch("copy")
    batch.encoder.copy_buffer(target, 0, source, 0, data.nbytes)
    return runtime.submit(batch)

def pretending(on):
    os.environ["AERTAK_TEST_METAL_FAILURE"] = "1" if on and pretend else ""

def fails(what, call):
    try:
        call()
    except RuntimeError as error:
        assert pretend and out_of_memory(error), f"{what}: {error}"
    else:
        assert not pretend, f"{what} did not fail"

def works():
    runtime.wait_for_submit(copy())
    assert (target.to_numpy().view(np.uint32) == data).all()

works()
for pause in (0.0, 0.2):        # waiting before and after Metal reported it
    pretending(True)
    handle = copy()
    pretending(False)
    time.sleep(pause)
    fails("waiting", lambda: runtime.wait_for_submit(handle))
    works()
pretending(True); copy(); pretending(False)
fails("waiting for all", runtime.wait_for_idle)
works()
pretending(True); copy(); pretending(False)
fails("reading after lost work", target.to_numpy)
works()
pretending(True)
fails("reading", target.to_numpy)
def filled():                   # the upload is submitted work: a wait tells
    device.create_buffer(size=data.nbytes, usage=usage, data=data)
    runtime.wait_for_idle()
fails("a buffer with data", filled)
pretending(False)
works()
for _ in range(50):             # failed and good work in flight together
    pretending(True); copy(); pretending(False); copy()
fails("many", runtime.wait_for_idle)
works()
device.close()
print("finished")
'''


def _run_script(backend: str, how: str) -> None:
    done = subprocess.run([sys.executable, "-c", METAL_SCRIPT, backend, how], capture_output=True, text=True,
                          timeout=180, env=os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)})
    assert done.returncode == 0 and "finished" in done.stdout, done.stdout[-2000:] + done.stderr[-4000:]


def test_the_same_work_without_a_failure(gpu_device):
    _run_script(gpu_device.info.type.name, "normal")


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "darwin", reason="Metal")
def test_a_failed_metal_command_is_an_error_and_the_next_one_works():
    # slangpy.__version__ leaves out the part after the plus sign.
    build = version("slangpy").partition("+aertak.")[2]
    if not build.isdigit() or int(build) < 4:
        pytest.skip("this SlangPy lacks patches/slang-rhi-metal-command-errors.patch")
    _run_script("metal", "pretend")
