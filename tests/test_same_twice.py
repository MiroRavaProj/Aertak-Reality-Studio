"""The same small training again and again with nothing changed, in fp32 sums and in int32 sums (#151)."""
import numpy as np, pytest, _gpu_testkit as kit
import test_training_core_switches as sw, test_colour_terms as ct
from engine.backend.compute.fixed_point import FIXED_POINT_FP32, fixed_point_format
pytestmark = pytest.mark.gpu
def test_same_training_again(gpu_device, monkeypatch):
    fp32 = fixed_point_format(gpu_device) is FIXED_POINT_FP32
    for how in ("the device's own sums", "exact_sums"):
        if how != "exact_sums": monkeypatch.setattr(kit, "exact_sums", lambda device, defines=None: kit.get_slang_session(device, defines))
        else: monkeypatch.undo()
        for name, run in (("switches split", lambda: sw._steps(sw._pipeline(gpu_device, {}, False))), ("switches fused", lambda: sw._steps(sw._pipeline(gpu_device, {}, True))),
                          ("colour stats", lambda: {"records": ct._train(gpu_device, 6)[0][0].tobytes()})):
            r = [np.frombuffer(run()["records"], np.float32) for _ in range(12)]
            other = sum(not np.array_equal(a, r[0], equal_nan=True) for a in r[1:]); far = max(np.nanmax(np.abs(a-r[0])) for a in r[1:])
            print(f"[twice] fp32 device {fp32}, {how}, {name}: {other} of 11 repeats differ from the first, by at most {far:.2e}")
            if how == "exact_sums": assert not other
