"""What an error of the graphics card means. Imports nothing, so every process can use it."""
from __future__ import annotations

# Vulkan, Direct3D 12, SlangPy and Metal ("Insufficient Memory (...kIOGPUCommandBufferCallbackErrorOutOfMemory)").
_OUT_OF_MEMORY = ("out_of_device_memory", "out of device memory", "e_outofmemory", "0x8007000e",
                  "slang_e_out_of_memory", "insufficient memory", "callbackerroroutofmemory")


def out_of_memory(error: BaseException | str) -> bool:
    """Whether the graphics API refused work because too little memory was free. On a Mac that is the
    memory of the whole computer, so other programs can cause it and it can pass by itself."""
    text = str(error).lower()
    return any(words in text for words in _OUT_OF_MEMORY)
