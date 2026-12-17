"""What an error of the graphics card means. Imports nothing, so every process can use it."""
from __future__ import annotations

# Vulkan, Direct3D 12, SlangPy and Metal ("Insufficient Memory (...kIOGPUCommandBufferCallbackErrorOutOfMemory)").
_OUT_OF_MEMORY = ("out_of_device_memory", "out of device memory", "e_outofmemory", "0x8007000e",
                  "slang_e_out_of_memory", "insufficient memory", "callbackerroroutofmemory")


NOT_SHOWN = "Too little memory is free to show it. Close other programs, then open it again."


def out_of_memory(error: BaseException | str) -> bool:
    """Whether the graphics API refused work because too little memory was free. On a Mac that is the
    memory of the whole computer, so other programs can cause it and it can pass by itself.

    Cleaning up after it can fail as well, so the errors behind ``error`` count too."""
    return any(text in str(e).lower() for e in _chain(error) for text in _OUT_OF_MEMORY)


def release(error: BaseException) -> None:
    """Let go of what the failed call held, such as its buffers: an error keeps it alive. Call it once the
    error is reported, as its traceback is lost."""
    for e in _chain(error):
        e.__traceback__ = None


def _chain(error) -> list:
    """``error`` and the errors behind it."""
    out = []
    while error is not None and not any(error is e for e in out):
        out.append(error)
        error = getattr(error, "__cause__", None) or getattr(error, "__context__", None)
    return out
