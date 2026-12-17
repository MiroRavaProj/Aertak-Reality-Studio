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
from engine.frontend.viewer.viewer import MAX_FRAME_FAILURES, FrameFailures, Viewer
from engine.frontend.viewer.viewer_control import ViewerSession
from engine.sfm import survey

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


def test_the_viewer_never_gives_up_for_lack_of_memory():
    now = [0.0]
    failures = FrameFailures(lambda: now[0])
    told = []
    for _ in range(1000):
        told.append(failures.add(RuntimeError(METAL)))
        now[0] += 0.1
    assert set(told) == {FrameFailures.REPORT_MEMORY, FrameFailures.QUIET}
    assert told.count(FrameFailures.REPORT_MEMORY) == 2


def test_the_viewer_still_stops_after_other_failures_in_a_row():
    failures, error = FrameFailures(), RuntimeError("VK_ERROR_DEVICE_LOST")
    for _ in range(MAX_FRAME_FAILURES - 1):
        assert failures.add(error) == FrameFailures.REPORT
    failures.clear()
    assert [failures.add(error) for _ in range(MAX_FRAME_FAILURES)][-1] == FrameFailures.STOP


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


def test_the_alignment_does_not_try_a_simpler_lens_for_lack_of_memory():
    tries = []

    class Adjuster:
        free_gb = 0.0

        def observations(self):
            return 10**6

        def photos(self):
            return 1000

        def adjust(self, *_args, **_kwargs):
            tries.append(1)
            _fail()

    n = survey.FULL_LENS_PHOTOS
    sv = SimpleNamespace(rot=np.zeros((n, 3, 3)), pos=np.zeros((n, 3)), cameras=np.zeros(n, int),
                         cubes=np.zeros(1, bool), params=np.zeros((1, 8)), observations=lambda _photos: 1000)
    with pytest.raises(RuntimeError, match="SLANG_E_OUT_OF_MEMORY"):
        survey.run_group(sv, np.arange(n), Adjuster(), {"chunk_photos": 1000}, lambda _text: None)
    assert len(tries) == 1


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


def test_a_refused_frame_is_drawn_with_less(gpu_device):
    # Splats larger than the picture fill the sort buffer, however few they are.
    viewer = Viewer(gpu_device, width=256, height=256, max_splats=20_000, max_sort_pairs=4_000_000)
    scene = _points(20_000)
    scene["log_scales"][:] = 1.0
    viewer.show_model(scene)
    camera = simple_camera(256, 256, eye=(0.0, 0.0, -5.0), target=(0.0, 0.0, 0.0))
    for expected in (2_000_000, 1_000_000, 1_000_000):
        viewer._draw_with_less()
        assert viewer._pipeline.max_sort_pairs == expected
        assert viewer.render_image(camera, 256, 256).max() > 0.1
        assert viewer._pipeline.max_sort_pairs == expected     # it does not grow back
        assert viewer._pair_fraction < 1.0
    viewer.show_model(_points(100))
    assert viewer._pair_ceiling is None


def test_a_model_with_many_huge_splats_is_drawn_within_bounds(gpu_device, monkeypatch):
    """The splat sizes of the model in issue 34, seen from close by: they asked for hundreds of millions
    of sort pairs. The buffer stops at its share of the memory, also after a refusal, and it draws."""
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
    viewer._draw_with_less()
    frames()
    assert viewer._pipeline.max_sort_pairs == 2_000_000
    assert viewer._pipeline.read_output_image()[..., :3].max() > 0.1


def test_each_refusal_asks_for_less_than_the_last(gpu_device, monkeypatch):
    viewer = Viewer(gpu_device, width=64, height=64, max_splats=64, max_sort_pairs=8_000_000)
    _loads_again(viewer, 20)
    asked = []

    def refuse(_width, _height, pairs):
        asked.append(pairs)
        _fail()
    monkeypatch.setattr(viewer, "_reallocate_keeping_splats", refuse)
    for _ in range(4):
        viewer._draw_with_less()
    assert asked == [4_000_000, 2_000_000, 1_000_000, 1_000_000]


def test_growing_the_sort_buffer_is_not_tried_after_every_frame(gpu_device, monkeypatch):
    viewer = Viewer(gpu_device, width=64, height=64, max_splats=64, max_sort_pairs=256)
    _loads_again(viewer, 20)
    monkeypatch.setattr(viewer, "_reallocate_keeping_splats", _fail)
    with pytest.raises(RuntimeError):
        viewer._grow_pairs(1000, 900)
    assert viewer._pair_cap() == 256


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
