# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Ground-truth target images: upload, selection, and the streamed structure texture."""

from __future__ import annotations

import numpy as np
import slangpy as spy

from engine.backend.compute.gpu import CommandRecorder

_TEXTURE_USAGE = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access


def srgb01_to_u8(rgba: np.ndarray) -> np.ndarray:
    """Quantize [0, 1] sRGB to contiguous uint8 (round to nearest); uint8 passes through."""
    if rgba.dtype == np.uint8:
        return np.ascontiguousarray(rgba)
    u8 = np.clip(np.rint(rgba.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(u8)


def padded(packed: np.ndarray, width: int, height: int) -> np.ndarray:
    """``packed`` in the top-left corner of a ``width`` x ``height`` image: a smaller view fills only
    the part of the allocated texture that its frame reads."""
    if packed.shape[1] == width and packed.shape[0] == height:
        return packed
    if packed.shape[1] > width or packed.shape[0] > height:
        raise ValueError(f"target {packed.shape[1]}x{packed.shape[0]} is larger than the frame "
                         f"allocation {width}x{height}")
    out = np.zeros((height, width) + packed.shape[2:], dtype=packed.dtype)
    out[:packed.shape[0], :packed.shape[1]] = packed
    return out


class TargetImages:
    """The rgba8_unorm (8-bit sRGB) target the next loss compares against.

    A pre-uploaded texture is bound by reference; a packed host image streams into the
    owned texture inside the next recorded step. Each photo has its own size, at most the
    allocated ``width`` x ``height`` (#53).
    """

    def __init__(self, device: spy.Device, commands: CommandRecorder,
                 owned: spy.Texture, width: int, height: int) -> None:
        self._device = device
        self._commands = commands
        self._owned = owned
        self.width = width
        self.height = height
        self.frame = (width, height)
        self.active: spy.Texture = owned
        self._pending: np.ndarray | None = None
        self._structure: spy.Texture | None = None

    def set_frame(self, width: int, height: int) -> None:
        self.frame = (int(width), int(height))

    def set_image(self, rgb: np.ndarray) -> None:
        """Upload ``(H, W, 3)`` sRGB into the owned target and make it active."""
        self._owned.copy_from_numpy(padded(self.pack(rgb), self.width, self.height))
        self.active = self._owned

    def pack(self, image: np.ndarray) -> np.ndarray:
        """CPU half of :meth:`create` (pure numpy, so it can run on a thread pool)."""
        if image.ndim == 3 and image.shape[2] == 4:
            return srgb01_to_u8(image)
        assert image.ndim == 3 and image.shape[2] == 3, f"target shape {image.shape} is not (H, W, 3)"
        return srgb01_to_u8(self._with_alpha(image))

    def upload(self, packed: np.ndarray) -> spy.Texture:
        """GPU half of :meth:`create`; must run on the device's thread. The texture has the photo's size."""
        texture = self._device.create_texture(
            type=spy.TextureType.texture_2d,
            format=spy.Format.rgba8_unorm,
            width=packed.shape[1], height=packed.shape[0],
            usage=_TEXTURE_USAGE,
            label="target_image_cached",
        )
        texture.copy_from_numpy(packed)
        return texture

    def create(self, image: np.ndarray) -> spy.Texture:
        """A new target texture from ``(H, W, 3)`` RGB or ``(H, W, 4)`` RGBA."""
        return self.upload(self.pack(image))

    def select(self, target: spy.Texture | np.ndarray) -> None:
        """Bind a pre-uploaded texture, or stream a packed image with the next loss."""
        if isinstance(target, np.ndarray):
            self._pending = target
            self.active = self._owned
        else:
            self._pending = None
            self.active = target

    def flush(self) -> None:
        """Upload a streamed target into the owned texture (inside the active batch)."""
        if self._pending is not None:
            self._commands.upload_texture(self._owned, padded(self._pending, self.width, self.height))
            self._pending = None

    def structure_texture(self, builder, source: spy.Texture | None = None) -> spy.Texture:
        """Structure field of the streamed active target (or of ``source``, the photo as the loss read it),
        derived on the GPU by ``builder.record(source, destination, size)``."""
        source = self.active if source is None else source
        if self._structure is None:
            self._structure = self._device.create_texture(
                type=spy.TextureType.texture_2d, format=spy.Format.rgba16_float,
                width=self.width, height=self.height, usage=_TEXTURE_USAGE,
                label="structure_tensor_streamed")
        if builder.commands is self._commands:
            builder.record(source, self._structure, self.frame)
        else:
            with builder.commands.attached(self._commands.batch):
                builder.record(source, self._structure, self.frame)
        return self._structure

    @staticmethod
    def _with_alpha(rgb: np.ndarray) -> np.ndarray:
        return np.concatenate([rgb, np.ones(rgb.shape[:2] + (1,), rgb.dtype)], axis=-1)
