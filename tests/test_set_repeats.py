"""The same photos triangulated over and over: every run must give the reference's points (#151).

On the M5 Max a few points of a run came out as a two-view point that was never refined. That choice fits error sums
that a group read from its shared memory without seeing what its lanes had just written there. A copy of the kernel
that writes down what each lane put in and what two lanes read back shows whether that happens.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest
import slangpy as spy

from engine.backend.compute.device import SHADERS_DIR, create_device, create_slang_session
from engine.backend.compute.kernels import KernelLibrary
from engine.sfm import tracks as tracks_module
from engine.sfm.precision import real64_defines
from engine.sfm.tracks import SET_GROUP
from test_sfm_tracks import gpu_tracks, make_track_scene, reference_tracks

pytestmark = pytest.mark.gpu

PASSES, LANES, WORDS = 8, SET_GROUP, 6
ROW = PASSES * LANES * WORDS
RUNS = 60


def _replace(text: str, old: str, new: str, count: int) -> str:
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


def _traced(text: str) -> str:
    """``triangulate.slang`` whose two group functions also write, per pass and lane: the count and error the lane
    put in, and those of it that lane 0 and the last lane read after the barrier."""
    hi = "asuint(float({}))"
    text = _replace(text, "void groupBest(uint lid, ",
                    "void groupBest(RWStructuredBuffer<uint> trace, uint row, uint lid, ", 1)
    text = _replace(text, "void groupSum(uint lid, ",
                    "void groupSum(RWStructuredBuffer<uint> trace, uint row, uint lid, ", 1)
    put = (f"    if (row != NONE) {{ trace[row + lid * {WORDS}u] = count; "
           f"trace[row + lid * {WORDS}u + 1u] = {hi.format('error')}; }}\n    gs_count[lid] = count;\n")
    text = _replace(text, "    gs_count[lid] = count;\n", put, 2)
    seen = ("    GroupMemoryBarrierWithGroupSync();\n    if (row != NONE && (lid == 0 || lid == SET_GROUP - 1))\n"
            "        for (uint i = 0; i < SET_GROUP; i++)\n        {\n"
            f"            uint at = row + i * {WORDS}u + (lid == 0 ? 2u : 4u);\n"
            f"            trace[at] = gs_count[i]; trace[at + 1u] = {hi.format('gs_error[i]')};\n        }}\n")
    first = "    GroupMemoryBarrierWithGroupSync();\n    for (uint i = 0; i < SET_GROUP; i++)"
    text = _replace(text, first, seen + "    for (uint i = 0; i < SET_GROUP; i++)", 1)
    first = "    GroupMemoryBarrierWithGroupSync();\n    count = 0;"
    text = _replace(text, first, seen + "    count = 0;", 1)
    text = _replace(text, "    uniform real max_sq,\n    uniform real cos2_min,",
                    "    RWStructuredBuffer<uint> trace,\n    uniform real max_sq,\n    uniform real cos2_min,", 1)
    size = f"{PASSES * LANES * WORDS}u"
    row = f"({{0}} < {PASSES}u ? s * {size} + ({{0}}) * {LANES * WORDS}u : NONE)"
    text = _replace(text, "groupBest(lid, best_count", f"groupBest(trace, {row.format('0u')}, lid, best_count", 1)
    text = _replace(text, "groupSum(lid, count, error)", f"groupSum(trace, {row.format('(1u + 2u * it)')}, lid, count, error)", 1)
    return _replace(text, "groupSum(lid, bad, flags_error)",
                    f"groupSum(trace, {row.format('(2u + 2u * it)')}, lid, bad, flags_error)", 1)


def _split_errors(text: str) -> str:
    """The shared error sums as two arrays of numbers in place of one array of pairs."""
    text = _replace(text, "groupshared real gs_error[SET_GROUP];",
                    "groupshared float gs_error_hi[SET_GROUP];\ngroupshared float gs_error_lo[SET_GROUP];\n"
                    "real sharedError(uint i) { return df64(gs_error_hi[i], gs_error_lo[i]); }", 1)
    text = _replace(text, "    gs_error[lid] = error;", "    gs_error_hi[lid] = error.hi; gs_error_lo[lid] = error.lo;", 2)
    return text.replace("gs_error[i]", "sharedError(i)")


class _Repeats:
    """One scene the M5 Max got wrong, triangulated again and again by the whole step, kernels before and after
    included; ``change`` rewrites the kernel under test."""

    def __init__(self, device, tmp_path, name: str, change) -> None:
        scene = make_track_scene("PINHOLE", 5)
        self.images = np.ones(len(scene["rotations"]), bool)
        self.images[3] = False
        cpu = reference_tracks(scene)
        cpu.triangulate_images(self.images)
        self.right = cpu.xyz
        self.t = gpu_tracks(device, scene)
        self.traces, self.calls = [], []
        if change is not None:
            text = change((SHADERS_DIR / "sfm" / "triangulate.slang").read_text(encoding="utf-8"))
            path = tmp_path / f"{name}.slang"
            path.write_text(text, encoding="utf-8")
            library = KernelLibrary(device, create_slang_session(device, real64_defines(device)))
            self.t.k.estimateSets = library.kernel(str(path), "estimateSets")
        if name == "traced":
            self._trace(device)

    def _trace(self, device) -> None:
        """Every dispatch of the traced kernel gets a buffer of its own, zeros at first."""
        t, dispatch = self.t, self.t.commands.dispatch

        def traced(kernel, marker, **kwargs):
            if kernel is t.k.estimateSets:
                if len(self.calls) == len(self.traces):
                    self.traces.append(tracks_module._Buffer(device, "uint", t.commands.runtime))
                trace, sets = self.traces[len(self.calls)], kwargs["num_sets"]
                trace.ensure(sets * ROW)
                t._fill(trace, 0, sets * ROW)
                self.calls.append(sets)
                kwargs["trace"] = trace.storage
            dispatch(kernel, marker, **kwargs)

        t.commands.dispatch = traced

    def run(self) -> tuple[np.ndarray, list[np.ndarray]]:
        t = self.t
        t.num_points = t.stream = 0
        t.point_of.write(np.full(t.num_keypoints, -1, np.int32))
        self.calls.clear()
        t.triangulate_images(self.images)
        xyz = t.read()[1].copy()
        return xyz, [trace.read(np.uint32, sets * ROW).reshape(sets, PASSES, LANES, WORDS).copy()
                     for trace, sets in zip(self.traces, self.calls)]


def _busy(stop: threading.Event, backend: str, done: list) -> None:
    """Another device's queue with work of its own, as a viewer or a training leaves it."""
    device = create_device(backend)
    session = device.slang_session
    module = session.load_module_from_source("busy", """
        groupshared uint g_pad[4096];
        [shader("compute")] [numthreads(64, 1, 1)]
        void busy(uint3 t: SV_DispatchThreadID, uint l: SV_GroupIndex, RWStructuredBuffer<uint> data)
        {
            for (uint k = 0; k < 64u; k++) g_pad[l * 64u + k] = t.x + k;
            uint v = t.x;
            for (uint r = 0; r < 24u; r++)
            {
                GroupMemoryBarrierWithGroupSync();
                v = v * 747796405u + g_pad[(v + r) & 4095u];
                GroupMemoryBarrierWithGroupSync();
                g_pad[l * 64u + (r & 63u)] = v;
            }
            data[t.x] = v;
        }""")
    kernel = device.create_compute_kernel(session.link_program([module], [module.entry_point("busy")]))
    data = device.create_buffer(size=4 << 20, usage=spy.BufferUsage.unordered_access)
    while not stop.is_set():
        kernel.dispatch(thread_count=[1 << 20, 1, 1], data=data)
        device.wait_for_idle()
        done.append(1)
    device.close()


@pytest.mark.parametrize("beside", ["alone", "beside_other_work"])
@pytest.mark.parametrize("variant", ["as_it_is", "traced", "split_errors"])
def test_the_same_photos_give_the_same_points_every_time(gpu_device, tmp_path, variant, beside) -> None:
    if variant == "split_errors" and "SFM_DF64" not in (real64_defines(gpu_device) or {}):
        pytest.skip("only where a real is a pair of floats")
    change = dict(as_it_is=None, traced=_traced, split_errors=_split_errors)[variant]
    repeats = _Repeats(gpu_device, tmp_path, variant, change)
    stop, done, thread = threading.Event(), [], None
    if beside != "alone":
        thread = threading.Thread(target=_busy, args=(stop, gpu_device.info.type.name, done), daemon=True)
        thread.start()
    off = misread = sets = 0
    lines = []
    try:
        for run in range(RUNS):
            xyz, traces = repeats.run()
            if xyz.shape != repeats.right.shape:
                off += 1
                lines.append(f"[sets] run {run}: {len(xyz)} points, the reference has {len(repeats.right)}")
            else:
                away = np.abs(xyz - repeats.right).max(1)
                for point in np.flatnonzero(~(away < 1e-6)):
                    off += 1
                    lines.append(f"[sets] run {run} point {point}: {xyz[point].tolist()}, "
                                 f"the reference {repeats.right[point].tolist()}")
            for call, trace in enumerate(traces):
                sets += len(trace)
                put = trace[..., :2]
                for lane, got in ((0, trace[..., 2:4]), (LANES - 1, trace[..., 4:6])):
                    for s, p in np.unique(np.argwhere(got != put)[:, :2], axis=0):
                        misread += 1
                        lines.append(f"[sets] run {run} call {call} set {s} pass {p} lane {lane}: put in "
                                     f"{put[s, p].tolist()}, read {got[s, p].tolist()}")
    finally:
        stop.set()
        if thread is not None:
            thread.join(60)
    print(f"\n[sets] {variant}, {beside}: {RUNS} runs of {len(repeats.right)} points, {sets} sets traced, "
          f"{len(done)} dispatches beside it; {off} points off, {misread} reads that differ from what was put in",
          *lines[:24], sep="\n")
    assert beside == "alone" or done, "nothing ran beside it"
    assert variant != "traced" or sets
    assert not off and not misread
