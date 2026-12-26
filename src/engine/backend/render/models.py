"""Drawing placed 3D models among the splats (#160).

The models are drawn with the graphics pipeline, ``SAMPLES`` times at shifted places within the pixel, and gathered
into two layers: the opaque surfaces and the nearest pane of glass before them, each with its colour, its coverage
and its view depth. The forward (``forward_models.slang``) blends these layers with the splats by depth. Nothing
here is made or run until a model is shown.

All samples are drawn in one pass and one call for each material, side by side into one picture: what costs is the
number of passes and calls, not their pixels. Only the rectangle that the models cover on screen is drawn, in blocks
of at most ``BLOCK``, and only there does the forward read the layers, so nothing of an earlier frame can show.

The models throw shadows on themselves and on the splats, from a map of their depth seen from the sun. It is drawn
again only when the sun or a model moves, not with the camera."""
from __future__ import annotations

import weakref
from dataclasses import dataclass, field

import numpy as np
import slangpy as spy

from engine.backend.compute.device import SHADERS_DIR

SHADER = "viewer/models.slang"
# The usual places of 8 samples in a pixel, in sixteenths from its middle.
SAMPLES = ((1, -3), (-1, 3), (5, 1), (-3, -5), (-5, 5), (-7, -1), (3, 7), (7, -7))
ACROSS = 4                       # Samples side by side in the picture that the passes draw into; as in the shader.
BLOCK = 960, 540                 # Pixels of the frame that one pass draws.
NEAR = 1e-3
MAX_TEXTURE = 4096
SHADOW_MAP = 2048                # Texels along the longer side of what the sun sees of the models.
SHADOW_BELOW = 2.0               # A shadow reaches this many heights of the models below their lowest base.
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


@dataclass(frozen=True)
class Light:
    """The light on the models, from engine.frontend.viewer.light. Linear; 1 shows white as white."""
    sun: tuple[float, float, float]                  # towards it, in the scene
    color: tuple[float, float, float]                # on a surface that faces it
    ambient: tuple[tuple[float, float, float], ...]  # nine colours by the normal in the sky's frame, see the shader
    sky_from_scene: tuple[tuple[float, float, float], ...]
    shadow: float = 1.0                              # 0: none

    def shade(self) -> np.ndarray:
        """What is left of the colour (sRGB) of level ground in the sun when a model stands before the sun."""
        up = np.array([1.0, 0, 0, 1, 0, 0, 2, 0, 0]) @ np.array(self.ambient)
        height = float(np.array(self.sun) @ np.array(self.sky_from_scene[2]))
        lit = up + np.array(self.color) * max(height, 0.0)
        return (np.clip(1.0 - self.shadow * (1.0 - up / np.maximum(lit, 1e-6)), 0.0, 1.0)) ** (1 / 2.2)


@dataclass(eq=False)
class _GpuModel:
    vertices: spy.Buffer
    indices: spy.Buffer
    draws: list[tuple[int, int, Material, spy.Texture]]
    box: np.ndarray                      # The 8 corners around it, (8, 4) with a 1 last,
    glass_box: np.ndarray | None         # and around its glass; None: it has none.


def _corners(points: np.ndarray) -> np.ndarray:
    sides = np.stack([points.min(axis=0), points.max(axis=0)]).astype(np.float64)
    return np.array([[sides[i, 0], sides[j, 1], sides[k, 2], 1.0] for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def screen_rect(boxes: list[np.ndarray], size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """The pixels (left, top, right, bottom) that boxes cover in a frame, at most; None: none. A box is its corners as
    (8, 3) of x, y and depth, x and y in pixels times the depth."""
    found = []
    for x, y, w in (box.T for box in boxes):
        if max(w) <= NEAR or max(x) <= 0 or max(y) <= 0 or max(size[0] * w - x) <= 0 or max(size[1] * w - y) <= 0:
            continue                                 # All of it is on the far side of one edge of the view.
        if min(w) <= NEAR:
            return 0, 0, *size                       # It reaches behind the camera.
        found.append((min(x / w), min(y / w), max(x / w), max(y / w)))
    if not found:
        return None
    found = np.array(found)
    left, top = np.maximum(np.floor(found[:, :2].min(axis=0)) - 1, 0).astype(int)
    right, bottom = np.minimum(np.ceil(found[:, 2:].max(axis=0)) + 1, size).astype(int)
    return int(left), int(top), int(right), int(bottom)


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

        def pipeline(vertex, fragment, targets, label):
            return device.create_render_pipeline(
                program=kernels.session.load_program(str(SHADERS_DIR / SHADER), [vertex, fragment]),
                input_layout=None, targets=targets,
                depth_stencil={"format": spy.Format.d32_float, "depth_test_enable": True, "depth_write_enable": True,
                               "depth_func": spy.ComparisonFunc.greater},
                rasterizer={"cull_mode": spy.CullMode.none}, label=label)
        vulkan = device.info.type == spy.DeviceType.vulkan
        self._pipeline = pipeline("modelVertex" if vulkan else "modelVertexUncut", "modelFragment",
                                  [{"format": spy.Format.rgba8_unorm}], "placed_models")
        self._shadow_pipeline = pipeline("shadowVertex", "shadowFragment", [], "placed_models_shadow")
        self._gather = kernels.kernel(SHADER, "gatherSamples")
        self._samplers: dict[tuple[int, int], spy.Sampler] = {}
        self._white = self._texture(np.full((1, 1, 4), 255, np.uint8))
        self._size = (0, 0)
        self._block = (0, 0)
        self.rect = 0, 0, 0, 0               # The pixels that the last frame's layers hold.
        self.solid = self.glass = self.depth = self._color = self._z = None
        # What the next frames show: (model, 4 x 4 from the model's metres to the scene).
        self.shown: list[tuple[_GpuModel, np.ndarray]] = []
        self.up = np.array([0.0, 0.0, 1.0])
        self.light: Light | None = None      # Set before the first frame.
        self.shadow: dict | None = None      # The shadow in the last frame, as forward_models.slang takes it.
        self._shadow_map = None
        self._shadow_of = self._shadow = None        # What the shadow is of, and how its map lies in the scene.
        self._map_drawn = False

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
        glass = [model.faces[first // 3:(first + count) // 3] for first, count, m, _ in draws if m.mode == "BLEND"]
        glass = np.concatenate(glass).ravel() if glass else []
        return _GpuModel(vertices, indices, draws, _corners(model.vertices),
                         _corners(model.vertices[glass]) if len(glass) else None)

    def _ensure(self, width: int, height: int, glass: bool) -> None:
        U = spy.TextureUsage
        both = U.shader_resource | U.unordered_access

        def texture(fmt, usage, label, w=width, h=height):
            return self._device.create_texture(format=fmt, width=w, height=h, usage=usage, label=label)

        if width > self._size[0] or height > self._size[1]:
            self._size = width, height = max(width, self._size[0]), max(height, self._size[1])
            self.solid = texture(spy.Format.rgba16_float, both, "models_solid", width, height)
            self.depth = texture(spy.Format.rg32_float, both, "models_depth", width, height)
            self._block = min(width, BLOCK[0]), min(height, BLOCK[1])
            drawn = self._block[0] * ACROSS, self._block[1] * (len(SAMPLES) // ACROSS)
            self._color = texture(spy.Format.rgba8_unorm, U.shader_resource | U.render_target, "models_color", *drawn)
            self._z = texture(spy.Format.d32_float, U.shader_resource | U.depth_stencil, "models_z", *drawn)
            self.glass = None
        want = self._size if glass else (1, 1)       # Without glass a pixel of nothing is read everywhere.
        if self.glass is None or (glass and self.glass.width < want[0]):
            self.glass = texture(spy.Format.rgba16_float, both, "models_glass", *want)

    def release(self) -> None:
        """Give the layers back; the next frame makes them again, at its size."""
        self._size = 0, 0
        self.solid = self.glass = self.depth = self._color = self._z = self._shadow_map = None
        self._map_drawn = False

    @property
    def bytes(self) -> int:
        """Memory of the layers, without the models' own."""
        w, h = self._size
        drawn = 8 * len(SAMPLES) * self._block[0] * self._block[1]
        shadow = 0 if self._shadow_map is None else 4 * SHADOW_MAP ** 2
        return shadow + (0 if self.solid is None else w * h * 16 + self.glass.width * self.glass.height * 8 + drawn)

    def missing_bytes(self, width: int, height: int, models: list[ModelGeometry]) -> int:
        """At most what a frame of this size with these new models takes on top."""
        need = 4 * SHADOW_MAP ** 2 if self._shadow_map is None else 0
        if width > self._size[0] or height > self._size[1]:
            width, height = max(width, self._size[0]), max(height, self._size[1])
            need += 24 * width * height + 8 * len(SAMPLES) * min(width, BLOCK[0]) * min(height, BLOCK[1])
        for m in models:
            need += 48 * len(m.vertices) + 12 * len(m.faces)
            need += sum(6 * min(t.shape[0], MAX_TEXTURE) * min(t.shape[1], MAX_TEXTURE)
                        for t in (x.texture for x in m.materials) if t is not None)
        return need

    def _bind(self, render, pipeline, model, matrix, material, texture, clip):
        cursor = spy.ShaderCursor(render.bind_pipeline(pipeline))
        cursor.vertices = model.vertices
        cursor.base_texture, cursor.base_sampler = texture, self._sampler(material.wrap)
        cursor.clip_from_model = spy.float4x4((clip @ matrix).astype(np.float32))
        alpha = material.color[3] if material.mode != "OPAQUE" else 1.0
        cursor.base_color = spy.float4(*map(float, material.color[:3]), float(alpha))
        cursor.cutoff = {"MASK": material.cutoff, "BLEND": 0.99}.get(material.mode, 0.0)
        return cursor

    def _place_shadow(self) -> None:
        """How the shadow map lies in the scene, in ``_shadow``, when the sun or a model has moved."""
        key = self.light.sun, tuple((weakref.ref(m), matrix.tobytes()) for m, matrix in self.shown)
        if key == self._shadow_of:
            return
        sun = np.array(self.light.sun)
        across = np.cross(self.up if abs(sun @ self.up) < 0.99 else np.eye(3)[int(np.argmin(np.abs(self.up)))], sun)
        across /= np.linalg.norm(across)
        axes = np.stack([across, np.cross(sun, across), sun])
        corners = np.concatenate([m.box @ matrix[:3].T for m, matrix in self.shown])
        seen = corners @ axes.T
        low, high = seen.min(axis=0), seen.max(axis=0)
        texel = max(float((high - low)[:2].max()) / (SHADOW_MAP - 8), 1e-9)
        deep = max(float(high[2] - low[2]), 1e-9) * 1.02
        scale = np.array([1 / texel, 1 / texel, 1 / deep])
        middle = np.array([SHADOW_MAP / 2, SHADOW_MAP / 2, 0.5]) - scale * (low + high) / 2
        rows = np.eye(4)
        rows[:3, :3], rows[:3, 3] = axes * scale[:, None], middle
        heights = corners @ self.up
        floor = float(heights.min() - SHADOW_BELOW * max(heights.max() - heights.min(), texel))
        down = np.outer((heights - floor) / max(float(sun @ self.up), 1e-3), sun)
        self._shadow = {"rows": rows, "texel": texel, "bias": 1.5 * texel / deep, "floor": floor,
                        "box": np.c_[np.concatenate([corners, corners - down]), np.ones(2 * len(corners))]}
        self._shadow_of, self._map_drawn = key, False

    def _draw_shadow(self, commands) -> None:
        if self._map_drawn:
            return
        if self._shadow_map is None:
            self._shadow_map = self._device.create_texture(
                format=spy.Format.d32_float, width=SHADOW_MAP, height=SHADOW_MAP, label="models_shadow",
                usage=spy.TextureUsage.shader_resource | spy.TextureUsage.depth_stencil)
        clip = np.diag([2 / SHADOW_MAP, -2 / SHADOW_MAP, 1.0, 1.0])
        clip[:2, 3] = -1.0, 1.0
        clip = clip @ self._shadow["rows"]
        z = {"view": self._shadow_map.create_view({}), "depth_load_op": spy.LoadOp.clear,
             "depth_store_op": spy.StoreOp.store, "depth_clear_value": 0.0}
        with commands.render_pass("models_shadow", {"color_attachments": [], "depth_stencil_attachment": z}) as render:
            whole = {"viewports": [spy.Viewport({"x": 0.0, "y": 0.0, "width": float(SHADOW_MAP),
                                                 "height": float(SHADOW_MAP)})],
                     "scissor_rects": [spy.ScissorRect({"min_x": 0, "min_y": 0, "max_x": SHADOW_MAP,
                                                        "max_y": SHADOW_MAP})]}
            for model, matrix in self.shown:
                state = spy.RenderState({**whole, "index_buffer": model.indices,
                                         "index_format": spy.IndexFormat.uint32})
                for first, count, material, texture in model.draws:
                    if material.mode == "BLEND":
                        continue                     # The sun shines through glass.
                    self._bind(render, self._shadow_pipeline, model, matrix, material, texture, clip)
                    render.set_render_state(state)
                    render.draw_indexed({"vertex_count": count, "start_index_location": first})
        self._map_drawn = True

    def _draw(self, commands, clip, eye, frame, corner, glass: bool) -> None:
        """One pass over the block at ``corner`` of a ``frame`` (width, height)."""
        z = {"view": self._z.create_view({}), "depth_load_op": spy.LoadOp.load if glass else spy.LoadOp.clear,
             "depth_store_op": spy.StoreOp.store, "depth_clear_value": 0.0}
        color = {"view": self._color.create_view({}), "load_op": spy.LoadOp.clear, "store_op": spy.StoreOp.store,
                 "clear_value": [0.0, 0.0, 0.0, 0.0]}
        across, down = self._block
        drawn = self._color.width, self._color.height
        light, shadow = self.light, self._shadow
        rows = np.zeros((28, 4), np.float32)         # The shader's Pass.
        for k, (dx, dy) in enumerate(SAMPLES):       # The whole frame, moved so that the block is in its place.
            x, y = k % ACROSS * across - corner[0] + dx / 16.0, k // ACROSS * down - corner[1] - dy / 16.0
            rows[k, :2] = (frame[0] + 2 * x) / drawn[0] - 1, 1 - (frame[1] + 2 * y) / drawn[1]
        rows[8:17, :3], rows[17:20, :3], rows[20:23] = light.ambient, light.sky_from_scene, shadow["rows"][:3]
        rows[23, :3], rows[24], rows[25] = eye, (*light.sun, light.shadow), (*light.color, shadow["bias"])
        rows[26] = frame[0] / drawn[0], frame[1] / drawn[1], *drawn
        rows[27, :3] = across, down, 2.0 * shadow["texel"]
        with commands.render_pass("models_glass" if glass else "models_solid",
                                  {"color_attachments": [color], "depth_stencil_attachment": z}) as render:
            whole = {"viewports": [spy.Viewport({"x": 0.0, "y": 0.0, "width": float(drawn[0]),
                                                 "height": float(drawn[1])})],
                     "scissor_rects": [spy.ScissorRect({"min_x": 0, "min_y": 0, "max_x": drawn[0],
                                                        "max_y": drawn[1]})]}
            for model, matrix in self.shown:
                state = spy.RenderState({**whole, "index_buffer": model.indices,
                                         "index_format": spy.IndexFormat.uint32})
                for first, count, material, texture in model.draws:
                    if glass and material.mode != "BLEND":
                        continue
                    cursor = self._bind(render, self._pipeline, model, matrix, material, texture, clip)
                    cursor.scene_from_model = spy.float4x4(matrix.astype(np.float32))
                    cursor.frame.set_data(rows)
                    cursor.shadow_map = self._shadow_map
                    cursor.glass = 1 if glass else 0
                    render.set_render_state(state)
                    render.draw_indexed({"vertex_count": count, "start_index_location": first,
                                         "instance_count": len(SAMPLES)})

    def _shadow_on_splats(self, view, proj, eye, width: int, height: int, rect) -> dict:
        """What the forward needs to find the shadow at a depth of a pixel."""
        shadow, light = self._shadow, self.light
        shade = light.shade()
        reached = rect([(shadow["box"], np.eye(4))]) if shade.min() < 0.995 and light.shadow > 0 else None
        rows = np.concatenate([shadow["rows"][:3], [[*self.up, -shadow["floor"]]]])
        # A pixel (x, y) at view depth 1, from the eye.
        back = view[:3, :3].T
        right, down = back[:, 0] * 2 / (width * proj[0, 0]), back[:, 1] * 2 / (height * proj[1, 1])
        corner = back @ [-(1 + proj[0, 2]) / proj[0, 0], -(1 + proj[1, 2]) / proj[1, 1], 1.0]
        turn = lambda v: spy.float4(*map(float, rows[:, :3] @ v))       # noqa: E731
        return dict(shadow_rect=spy.uint4(*(reached or (0, 0, 0, 0))),
                    shadow_eye=spy.float4(*map(float, rows[:, :3] @ eye + rows[:, 3])), shadow_corner=turn(corner),
                    shadow_right=turn(right), shadow_down=turn(down), shadow_shade=spy.float3(*map(float, shade)),
                    shadow_bias=2.0 * shadow["bias"])

    def record(self, commands, camera, width: int, height: int) -> bool:
        """Draw what is shown into the layers, for a pinhole ``camera`` (its lens is not followed). False: neither a
        model nor its shadow is in the view, and nothing was drawn."""
        view = np.asarray(camera.view_matrix, np.float64)
        proj = np.asarray(camera.proj_matrix, np.float64)
        # The project's pixels run down from the top, the graphics pipeline's clip space up; depth is near / z.
        clip = np.zeros((4, 4))
        clip[0], clip[1], clip[2, 3], clip[3] = proj[0], -proj[1], NEAR, proj[3]
        clip = clip @ view

        def rect(boxes):
            x, y, w = clip[[0, 1, 3]]
            pixels = np.array([0.5 * width * (w + x), 0.5 * height * (w - y), w])
            return screen_rect([box @ (pixels @ matrix).T for box, matrix in boxes], (width, height))
        eye = -view[:3, :3].T @ view[:3, 3]
        with commands.marker_group("placed_models"):
            self._place_shadow()
            self.shadow = self._shadow_on_splats(view, proj, eye, width, height, rect)
            covered = rect([(m.box, matrix) for m, matrix in self.shown])
            if covered is None and self.shadow["shadow_rect"].z == 0:
                return False
            self._draw_shadow(commands)
            self.shadow["shadow_map"] = self._shadow_map
            self.rect = covered = covered or (0, 0, 0, 0)
            panes = [(m.glass_box, matrix) for m, matrix in self.shown if m.glass_box is not None]
            self._ensure(width, height, bool(panes))
            panes = rect(panes) or (0, 0, 0, 0)
            across, down = self._block
            for top in range(covered[1], covered[3], down):
                for left in range(covered[0], covered[2], across):
                    w, h = min(across, covered[2] - left), min(down, covered[3] - top)
                    seen = left < panes[2] and left + w > panes[0] and top < panes[3] and top + h > panes[1]
                    for glass in (False, True)[:2 if seen else 1]:
                        self._draw(commands, clip, eye, (width, height), (left, top), glass)
                        commands.dispatch(self._gather, "models_gather", thread_count=[w, h, 1],
                                          drawn_color=self._color, drawn_depth=self._z,
                                          layer=self.glass if glass else self.solid, layer_depth=self.depth,
                                          corner=spy.uint2(left, top), size=spy.uint2(w, h),
                                          drawn_block=spy.uint2(across, down), near=NEAR, is_glass=1 if glass else 0)
        return True
