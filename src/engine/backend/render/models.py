"""Drawing placed 3D models among the splats (#160).

The models are drawn with the graphics pipeline, ``SAMPLES`` times at shifted places within the pixel, and gathered
into two layers: the opaque surfaces and the nearest pane of glass before them, each with its colour, its coverage
and its view depth. The forward (``forward_models.slang``) blends these layers with the splats by depth. Nothing
here is made or run until a model is shown."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import slangpy as spy

from engine.backend.compute.device import SHADERS_DIR

SHADER = "viewer/models.slang"
# The usual places of 8 samples in a pixel, in sixteenths from its middle.
SAMPLES = ((1, -3), (-1, 3), (5, 1), (-3, -5), (-5, 5), (-7, -1), (3, 7), (7, -7))
NEAR = 1e-3
MAX_TEXTURE = 4096
_WRAPS = {33071: spy.TextureAddressingMode.clamp_to_edge, 33648: spy.TextureAddressingMode.mirror_repeat}


@dataclass
class Material:
    color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)  # Linear.
    texture: np.ndarray | None = None    # (h, w, 4) sRGB bytes.
    mode: str = "OPAQUE"                 # glTF's alphaMode: OPAQUE, MASK or BLEND.
    cutoff: float = 0.5
    wrap: tuple[int, int] = (10497, 10497)      # As in glTF: 10497 repeats, 33071 clamps, 33648 mirrors.


@dataclass
class ModelGeometry:
    """A model in metres, (east, north, up) from the middle of its base."""
    vertices: np.ndarray                 # (n, 3)
    normals: np.ndarray                  # (n, 3)
    faces: np.ndarray                    # (m, 3)
    uv: np.ndarray | None = None         # (n, 2), v down the picture.
    colors: np.ndarray | None = None     # (n, 4), linear.
    materials: list[Material] = field(default_factory=lambda: [Material()])
    # Which faces each material has: (first face, faces, material).
    parts: list[tuple[int, int, int]] = field(default_factory=list)


@dataclass
class _GpuModel:
    vertices: spy.Buffer
    indices: spy.Buffer
    draws: list[tuple[int, int, Material, spy.Texture]]
    glass: bool


def _mips(pixels: np.ndarray) -> list[np.ndarray]:
    """The picture (no side over ``MAX_TEXTURE``) and its halves down to one pixel."""
    from PIL import Image
    image = Image.fromarray(np.ascontiguousarray(pixels), "RGBA")
    if max(image.size) > MAX_TEXTURE:
        image.thumbnail((MAX_TEXTURE, MAX_TEXTURE), Image.BOX)
    out = [np.asarray(image)]
    while max(image.size) > 1:
        image = image.resize((max(1, image.width // 2), max(1, image.height // 2)), Image.BOX)
        out.append(np.asarray(image))
    return out


class ModelLayers:
    """The placed models on the GPU, and their layers in the size of the frame."""

    def __init__(self, device: spy.Device, kernels) -> None:
        self._device = device
        program = kernels.session.load_program(str(SHADERS_DIR / SHADER), ["modelVertex", "modelFragment"])
        self._pipeline = device.create_render_pipeline(
            program=program, input_layout=None, targets=[{"format": spy.Format.rgba8_unorm}],
            depth_stencil={"format": spy.Format.d32_float, "depth_test_enable": True, "depth_write_enable": True,
                           "depth_func": spy.ComparisonFunc.greater},
            rasterizer={"cull_mode": spy.CullMode.none}, label="placed_models")
        self._gather = kernels.kernel(SHADER, "gatherSample")
        self._clear = kernels.kernel(SHADER, "clearLayer")
        self._samplers: dict[tuple[int, int], spy.Sampler] = {}
        self._white = self._texture(np.full((1, 1, 4), 255, np.uint8))
        self._size = (0, 0)
        self.solid = self.glass = self.depth = self._color = self._z = None
        # What the next frames show: (model, 4 x 4 from the model's metres to the scene).
        self.shown: list[tuple[_GpuModel, np.ndarray]] = []
        self.up = np.array([0.0, 0.0, 1.0])

    def _texture(self, pixels: np.ndarray) -> spy.Texture:
        mips = _mips(pixels)
        texture = self._device.create_texture(
            format=spy.Format.rgba8_unorm_srgb, width=mips[0].shape[1], height=mips[0].shape[0],
            mip_count=len(mips), usage=spy.TextureUsage.shader_resource, label="placed_model_texture")
        for level, data in enumerate(mips):
            texture.copy_from_numpy(np.array(data), layer=0, mip=level)   # a copy: PIL's cannot be written to
        return texture

    def _sampler(self, wrap: tuple[int, int]) -> spy.Sampler:
        if wrap not in self._samplers:
            u, v = (_WRAPS.get(w, spy.TextureAddressingMode.wrap) for w in wrap)
            self._samplers[wrap] = self._device.create_sampler(address_u=u, address_v=v, max_anisotropy=8)
        return self._samplers[wrap]

    def upload(self, model: ModelGeometry) -> _GpuModel:
        """Hold the queue scope: this copies to the GPU."""
        n = len(model.vertices)
        rows = np.ones((n, 12), np.float32)
        rows[:, :3], rows[:, 4:7] = model.vertices, model.normals
        rows[:, [3, 7]] = 0.0 if model.uv is None else model.uv
        if model.colors is not None:
            rows[:, 8:] = model.colors
        vertices = self._device.create_buffer(data=rows, struct_size=48, usage=spy.BufferUsage.shader_resource,
                                              label="placed_model_vertices")
        indices = self._device.create_buffer(data=np.ascontiguousarray(model.faces, np.uint32).ravel(),
                                             usage=spy.BufferUsage.index_buffer, label="placed_model_indices")
        textures = [self._white if m.texture is None else self._texture(m.texture) for m in model.materials]
        draws = [(3 * first, 3 * count, model.materials[k], textures[k])
                 for first, count, k in model.parts or [(0, len(model.faces), 0)]]
        return _GpuModel(vertices, indices, draws, any(d[2].mode == "BLEND" for d in draws))

    def _ensure(self, width: int, height: int, glass: bool) -> None:
        U = spy.TextureUsage
        both = U.shader_resource | U.unordered_access

        def texture(fmt, usage, label, w=width, h=height):
            return self._device.create_texture(format=fmt, width=w, height=h, usage=usage, label=label)

        if width > self._size[0] or height > self._size[1]:
            self._size = width, height = max(width, self._size[0]), max(height, self._size[1])
            self.solid = texture(spy.Format.rgba16_float, both, "models_solid", width, height)
            self.depth = texture(spy.Format.rg32_float, both, "models_depth", width, height)
            self._color = texture(spy.Format.rgba8_unorm, U.shader_resource | U.render_target, "models_color",
                                  width, height)
            self._z = texture(spy.Format.d32_float, U.shader_resource | U.depth_stencil, "models_z", width, height)
            self.glass = None
        want = self._size if glass else (1, 1)       # Without glass a pixel of nothing is read everywhere.
        if self.glass is None or (glass and self.glass.width < want[0]):
            self.glass = texture(spy.Format.rgba16_float, both, "models_glass", *want)

    def release(self) -> None:
        """Give the layers back; the next frame makes them again, at its size."""
        self._size = 0, 0
        self.solid = self.glass = self.depth = self._color = self._z = None

    @property
    def bytes(self) -> int:
        """Memory of the layers, without the models' own."""
        w, h = self._size
        return 0 if self.solid is None else w * h * 24 + self.glass.width * self.glass.height * 8

    def missing_bytes(self, width: int, height: int, models: list[ModelGeometry]) -> int:
        """At most what a frame of this size with these new models takes on top."""
        need = 0
        if width > self._size[0] or height > self._size[1]:
            need += 32 * max(width, self._size[0]) * max(height, self._size[1])
        for m in models:
            need += 48 * len(m.vertices) + 12 * len(m.faces)
            need += sum(6 * min(t.shape[0], MAX_TEXTURE) * min(t.shape[1], MAX_TEXTURE)
                        for t in (x.texture for x in m.materials) if t is not None)
        return need

    def _draw(self, commands, models, clip, eye, sun, size, glass: bool) -> None:
        z = {"view": self._z.create_view({}), "depth_load_op": spy.LoadOp.load if glass else spy.LoadOp.clear,
             "depth_store_op": spy.StoreOp.store, "depth_clear_value": 0.0}
        color = {"view": self._color.create_view({}), "load_op": spy.LoadOp.clear, "store_op": spy.StoreOp.store,
                 "clear_value": [0.0, 0.0, 0.0, 0.0]}
        with commands.render_pass("models_glass" if glass else "models_solid",
                                  {"color_attachments": [color], "depth_stencil_attachment": z}) as render:
            for model, matrix in models:
                for first, count, material, texture in model.draws:
                    if glass and material.mode != "BLEND":
                        continue
                    cursor = spy.ShaderCursor(render.bind_pipeline(self._pipeline))
                    cursor.vertices = model.vertices
                    cursor.base_texture, cursor.base_sampler = texture, self._sampler(material.wrap)
                    cursor.clip_from_model = spy.float4x4((clip @ matrix).astype(np.float32))
                    cursor.scene_from_model = spy.float4x4(matrix.astype(np.float32))
                    alpha = material.color[3] if material.mode != "OPAQUE" else 1.0
                    cursor.base_color = spy.float4(*map(float, material.color[:3]), float(alpha))
                    cursor.eye, cursor.sun = spy.float3(*map(float, eye)), spy.float3(*map(float, sun))
                    cursor.up = spy.float3(*map(float, self.up))
                    cursor.cutoff = {"MASK": material.cutoff, "BLEND": 0.99}.get(material.mode, 0.0)
                    cursor.glass = 1 if glass else 0
                    render.set_render_state({
                        "viewports": [spy.Viewport.from_size(*size)],
                        "scissor_rects": [spy.ScissorRect.from_size(*size)],
                        "index_buffer": model.indices, "index_format": spy.IndexFormat.uint32})
                    render.draw_indexed({"vertex_count": count, "start_index_location": first})

    def record(self, commands, camera, width: int, height: int) -> None:
        """Draw what is shown into the layers, for a pinhole ``camera`` (its lens is not followed)."""
        view = np.asarray(camera.view_matrix, np.float64)
        proj = np.asarray(camera.proj_matrix, np.float64)
        has_glass = any(m.glass for m, _ in self.shown)
        self._ensure(width, height, has_glass)
        # The project's pixels run down from the top, the graphics pipeline's clip space up; depth is near / z.
        clip = np.zeros((4, 4))
        clip[0], clip[1], clip[2, 3], clip[3] = proj[0], -proj[1], NEAR, proj[3]
        eye = -view[:3, :3].T @ view[:3, 3]
        side = np.cross(self.up, [0.0, 1.0, 0.0] if abs(self.up[1]) < 0.9 else [1.0, 0.0, 0.0])
        side /= np.linalg.norm(side)                                # West, where up is z.
        sun = 0.45 * side - 0.55 * np.cross(side, self.up) + 0.75 * self.up
        sun /= np.linalg.norm(sun)
        frame = dict(thread_count=[width, height, 1], layer_depth=self.depth, frame_dim=spy.uint2(width, height))
        with commands.marker_group("placed_models"):
            if not has_glass:
                commands.dispatch(self._clear, "models_no_glass", layer=self.glass, channel=0, **frame)
            for k, (dx, dy) in enumerate(SAMPLES):
                shift = np.eye(4)
                shift[0, 3], shift[1, 3] = dx / 8.0 / width, dy / 8.0 / height
                for channel, glass in ((1, False), (0, True))[:2 if has_glass else 1]:
                    self._draw(commands, self.shown, shift @ clip @ view, eye, sun, (width, height), glass)
                    commands.dispatch(self._gather, "models_gather", sample_color=self._color, sample_depth=self._z,
                                      layer=self.glass if glass else self.solid, near=NEAR, channel=channel,
                                      first=1 if k == 0 else 0, weight=1.0 / len(SAMPLES), **frame)
