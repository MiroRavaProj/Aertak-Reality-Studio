"""Other programs can use up the memory: the viewer waits for it, and a run stops with a plain message."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from importlib.metadata import version
from types import SimpleNamespace

import numpy as np
import pytest

from engine.backend.compute.gpu import GpuRuntime
from engine.backend.errors import out_of_memory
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
fails("a buffer with data", lambda: device.create_buffer(size=data.nbytes, usage=usage, data=data))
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
