"""pytest -p tests.guard_bytes --guard-byte=0xFF: every buffer made in Python gets a tail and starts full of that byte; tails are checked after each test (#151)."""
import os, re
import numpy as np, pytest, slangpy as spy
import sys
BYTE = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--guard-byte=")), os.environ.get("TAILS_BYTE", "0xA5")), 0); TAIL = 65536
def pytest_addoption(parser): parser.addoption("--guard-byte", default="0xA5")
MARK = re.compile(r"#asked=(\d+)$"); live, hits = [], {}
_create, _numpy, _size, _clear = spy.Device.create_buffer, spy.Buffer.to_numpy, spy.Buffer.size, spy.CommandEncoder.clear_buffer
def asked(b):
    m = MARK.search(b.desc.label or ""); return int(m.group(1)) if m else None
def fill(dev, b, at, n):
    for o in range(at, at + n, 1 << 27):
        k = min(1 << 27, at + n - o); e = dev.create_command_encoder()
        e.upload_buffer_data(b, o, np.full(k, BYTE, np.uint8)); dev.submit_command_buffer(e.finish())
def create(self, *a, **k):
    if os.environ.get("TAILS_SKIP") and os.environ["TAILS_SKIP"] in str(k.get("label")): return _create(self, *a, **k)
    if a or "data" in k and k["data"] is not None or k.get("memory_type", spy.MemoryType.device_local) != spy.MemoryType.device_local or "resource_type_layout" in k or not (k.get("size")):
        return _create(self, *a, **k)
    n = k["size"]; at = (n + 3) // 4 * 4
    k = dict(k, size=at + TAIL, label=f"{k.get('label', '')}#asked={n}")
    k["usage"] = k.get("usage", spy.BufferUsage(0)) | spy.BufferUsage.copy_destination | spy.BufferUsage.copy_source
    b = _create(self, **k); fill(self, b, 0, at + TAIL); live.append((self, b, at)); return b
spy.Device.create_buffer = create
def size(b):
    n = asked(b); return _size.fget(b) if n is None else n
spy.Buffer.size = property(size)
def to_numpy(b):
    r = _numpy(b); n = asked(b); return r if n is None else np.frombuffer(r.tobytes()[:n], r.dtype).copy()
spy.Buffer.to_numpy = to_numpy
def clear(self, buffer, range=None):
    n = asked(buffer)
    if range is not None: return _clear(self, buffer, range)
    if n is None: return _clear(self, buffer)
    n = (n + 3) // 4 * 4; o = 0
    while o < n:
        k = min(1 << 27, n - o); self.upload_buffer_data(buffer, o, np.zeros(k, np.uint8)); o += k
spy.CommandEncoder.clear_buffer = clear
_empty = spy.Tensor.empty
def empty(device, shape, dtype, usage=None, memory_type=None, **k):
    kw = {} if usage is None else {"usage": usage}
    if memory_type is not None or k: return _empty(device, shape=shape, dtype=dtype, **kw, **({} if memory_type is None else {"memory_type": memory_type}), **k)
    one = _empty(device, shape=(1,), dtype=dtype, **kw); shape = tuple(int(x) for x in (shape if hasattr(shape, "__iter__") else (shape,)))
    n = int(np.prod(shape)) * int(one.dtype.buffer_layout.reflection.stride)
    if n == 0: return _empty(device, shape=shape, dtype=dtype, **kw)
    return spy.Tensor(storage=device.create_buffer(size=n, usage=one.storage.desc.usage, label="empty"), dtype=one.dtype, shape=shape)
spy.Tensor.empty = staticmethod(empty)
def check(name, only=None):
    for dev, b, at in [x for x in live if only is None or x[0] is only]:
        st = _create(dev, size=TAIL, memory_type=spy.MemoryType.read_back, usage=spy.BufferUsage.copy_destination)
        e = dev.create_command_encoder(); e.copy_buffer(st, 0, b, at, TAIL); dev.submit_command_buffer(e.finish()); dev.wait_for_idle()
        t = np.frombuffer(_numpy(st).tobytes(), np.uint8); bad = np.flatnonzero(t != BYTE)
        if len(bad): hits.setdefault((b.desc.label, f"first +{bad[0]}, {len(bad)} bytes, value {t[bad[0]:bad[0]+8].tobytes().hex()}"), []).append(name)
        counts[0] += 1
    live[:] = [x for x in live if only is not None and x[0] is not only]
current = ["?"]; _close = spy.Device.close
def close(self):
    check(current[0], self); return _close(self)
spy.Device.close = close
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    current[0] = item.name
    yield
    check(item.name)
counts = [0]
def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f"[tails] byte {BYTE:#x}: {counts[0]} buffers checked, {len(hits)} kinds written past the end")
    for (l, h), t in list(hits.items())[:40]: terminalreporter.write_line(f"[tails] {l}: {h}; {len(t)} tests, e.g. {t[0]}")
