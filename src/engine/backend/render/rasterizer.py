# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Tile-binned forward rasterization of the Gaussian primitives."""

from __future__ import annotations

import numpy as np
import slangpy as spy

from engine.backend.compute.algorithms import PrefixScan, RadixSort
from engine.backend.compute.execution import CLUSTER_SIZE, TILE_HEIGHT, TILE_WIDTH
from engine.backend.compute.gpu import CommandRecorder
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.passes import ComputePass
from engine.backend.memory.buffers import (
    PrimitiveStorage,
    RasterResources,
    SphericalHarmonicsResources,
)
from engine.common.lens import COS4_SRGB_EXPONENT
from engine.config.config import IterationContextualVariables, RasterConfig
from engine.backend.render.camera_data import CAMERA_BYTES, lens_kind, pack_camera
from engine.data.dataset import Camera


class Rasterizer(ComputePass):
    """Projects, bins, depth-sorts and blends the splats of one view.

    Splats are depth-sorted once and their tile pairs emitted front to back, so the pair sort
    only orders tile indices. Keeps the uploaded camera and per-tile splat ids for the backward.
    """

    KERNELS = {
        "clear_textures": ("rasterize/tile_binned/clear.slang", "clearTextures"),
        "clear_tile_ranges": ("rasterize/tile_binned/tile_ranges.slang", "clearTileRanges"),
        "bin_count": ("rasterize/tile_binned/bin_count.slang", "binCount"),
        "gather_tile_counts": ("rasterize/tile_binned/depth_order.slang",
                               "gatherTileCountsByDepth"),
        "bin_emit": ("rasterize/tile_binned/bin_emit.slang", "binEmit"),
        "prepare_pair_args": ("densify/copy_active.slang", "prepareActiveCopyArgs"),
        "identify_tile_ranges": ("rasterize/tile_binned/tile_ranges.slang", "identifyTileRanges"),
        "bucket_count": ("rasterize/tile_binned/bucket_count.slang", "bucketCount"),
        "forward": ("rasterize/tile_binned/forward.slang", "forwardRasterize"),
    }
    SH_KERNELS = {"sh_forward": ("rasterize/tile_binned/sh_forward.slang", "shForward")}
    SIZE_KERNELS = {"sample_splat_sizes": ("rasterize/splat_sizes.slang", "sampleSplatSizes")}
    DEPTH_KERNELS = {"forward_depth": ("rasterize/tile_binned/forward_depth.slang", "forwardRasterizeDepth")}
    MODEL_KERNELS = {"forward_models": ("rasterize/tile_binned/forward_models.slang", "forwardRasterizeModels")}
    NORMAL_KERNELS = {"splat_normals": ("rasterize/tile_binned/splat_normals.slang", "splatNormals")}
    LENS_KERNELS = frozenset({"bin_count", "cull_clusters_frustum"})
    CULL_KERNELS = {
        "build_cluster_aabb": ("rasterize/cluster_cull.slang", "buildClusterAABB"),
        "cull_clusters_frustum": ("rasterize/cluster_cull.slang", "cullClustersFrustum"),
    }

    def __init__(self, device: spy.Device, commands: CommandRecorder,
                 kernels: KernelLibrary, *, primitive: PrimitiveStorage,
                 raster: RasterResources, sh: SphericalHarmonicsResources | None,
                 scan: PrefixScan, sort: RadixSort, config: RasterConfig,
                 width: int, height: int, num_tiles_x: int, num_tiles_y: int,
                 capacity: int) -> None:
        extra = [self.SIZE_KERNELS]
        if sh is not None:
            extra.append(self.SH_KERNELS)
        if config.cluster_cull:
            extra.append(self.CULL_KERNELS)
        super().__init__(commands, kernels, extra_kernels=extra)
        # #50: with depth set, the next frames also render depth (forward_depth.slang) into depth_image:
        # (sum of w_i (d_i - depth_origin), median depth - depth_origin or NO_SURFACE). Off, the colour-only
        # kernel runs as before and nothing is allocated.
        self.depth = False
        self.depth_origin = 0.0
        self.depth_level = 0.5   # the transmittance at which the "median" depth is taken
        self.depth_image: spy.Texture | None = None
        # The median's splat per pixel (its place in the tile's list + 1), for the depth losses' backward.
        self.median_slot: spy.Texture | None = None
        # The depth distortion's sums (#52), set by the training pipeline when the loss is on.
        self.distortion_image: spy.Texture | None = None
        self.distortion_checkpoints = None
        # The normal consistency's (#52, NormalResources), set by the training pipeline when it is on.
        self.normals = None
        # Placed 3D models to blend among the splats (#160, engine.backend.render.models.ModelLayers); None: the
        # kernels run as before.
        self.models = None
        self._depth_kernels = None
        self._normal_kernels = None
        self._model_kernels = None
        self._primitive = primitive
        self.raster = raster
        self._sh = sh
        self._scan = scan
        self._sort = sort
        self._depth_sort = RadixSort(commands, kernels, raster.depth_sort)
        self.config = config
        self.lens = 0   # the uploaded camera's lens kind (camera_data.lens_kind; 0 the pinhole)
        self.natural_vignetting: float = 0.0  # Existing False/True map to flat/full strength.
        self.clip_box: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.max_log_scale: float | None = None  # The viewer hides splats larger than this.
        self.width = width
        self.height = height
        self.num_tiles_x = num_tiles_x
        self.num_tiles_y = num_tiles_y
        self.alloc_width = width
        self.alloc_height = height
        self._capacity = capacity
        self.camera_buffer = device.create_buffer(
            size=CAMERA_BYTES,
            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
            label="camera_data",
        )
        self.sorted_values = sort.resources.values
        self._size_samples: spy.Buffer | None = None

    def _clip_kwargs(self) -> dict:
        """bin_count's clip-box uniforms; a disabled box costs one branch per splat."""
        if self.clip_box is None:
            zero = spy.float3(0.0, 0.0, 0.0)
            return dict(clip_enabled=0, clip_center=zero, clip_ax=zero, clip_ay=zero,
                        clip_az=zero, clip_half=zero)
        center, axes, half = self.clip_box
        axes = np.asarray(axes, dtype=np.float64).reshape(3, 3)
        f3 = lambda v: spy.float3(*(float(c) for c in np.asarray(v).reshape(3)))  # noqa: E731
        return dict(clip_enabled=1, clip_center=f3(center), clip_ax=f3(axes[0]),
                    clip_ay=f3(axes[1]), clip_az=f3(axes[2]), clip_half=f3(half))

    def _size_limit(self) -> float:
        return 3.0e38 if self.max_log_scale is None else float(self.max_log_scale)

    def median_log_scale(self, samples: int = 65536) -> float | None:
        """Median of the largest log scale of evenly spaced live splats; None with no splats."""
        primitive = self._primitive
        capacity = int(self._capacity)
        if self._size_samples is None or self._size_samples.size < samples * 4:
            self._size_samples = self.camera_buffer.device.create_buffer(
                size=samples * 4, usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
                label="splat_size_samples")
        # Its own submission, apart from any frame being recorded, waited for at once.
        runtime = self._commands.runtime
        batch = runtime.command_batch("sample_splat_sizes")
        batch.dispatch(self._k.sample_splat_sizes, "sample_splat_sizes",
                       thread_count=[samples, 1, 1],
                       gaussians=primitive.values.storage,
                       num_gaussians_counter=primitive.active_count.storage,
                       sizes=self._size_samples, samples=samples, max_splats=capacity)
        runtime.wait_for_submit(runtime.submit(batch))
        sizes = self._size_samples.to_numpy().view(np.float32)[:samples]
        sizes = sizes[np.isfinite(sizes)]
        return float(np.median(sizes)) if sizes.size else None

    @property
    def num_tiles(self) -> int:
        return self.num_tiles_x * self.num_tiles_y

    def set_frame_size(self, width: int, height: int) -> None:
        """Render the next frames at ``width`` x ``height`` (at most the allocated size).

        Every shader derives its tile grid from the camera's image size, and the tile/bucket
        buffers only shrink with the frame, so no re-allocation is needed.
        """
        width = int(width)
        height = int(height)
        if not (0 < width <= self.alloc_width and 0 < height <= self.alloc_height):
            raise ValueError(
                f"frame {(width, height)} exceeds allocation "
                f"{(self.alloc_width, self.alloc_height)}")
        self.width, self.height = width, height
        self.num_tiles_x = (width + TILE_WIDTH - 1) // TILE_WIDTH
        self.num_tiles_y = (height + TILE_HEIGHT - 1) // TILE_HEIGHT

    def upload_camera(self, camera: Camera) -> None:
        if camera.image_size != (self.width, self.height):
            raise ValueError(
                f"camera resolution {camera.image_size} does not match pipeline "
                f"resolution {(self.width, self.height)}")
        data = pack_camera(camera, COS4_SRGB_EXPONENT * self.natural_vignetting)
        self.camera_buffer.copy_from_numpy(np.ascontiguousarray(data.view(np.uint8)))
        # A camera that keeps its lens runs the lens kernels (#54).
        self.lens = lens_kind(camera)

    def record(self, camera: Camera, contextual: IterationContextualVariables) -> None:
        self.upload_camera(camera)
        k, r = self._kernels(self.lens), self.raster
        primitive, config = self._primitive, self.config
        num_tiles, capacity = self.num_tiles, self._capacity

        with self._marker_group("clear"):
            self._dispatch(k.clear_textures, "clear_textures",
                thread_count=[self.width, self.height, 1],
                output_image=r.output_image,
                gaussian_count_per_pixel=r.gaussian_count_per_pixel,
                frame_dim=spy.uint2(self.width, self.height))
            self._dispatch(k.clear_tile_ranges, "clear_tile_ranges",
                thread_count=[num_tiles, 1, 1],
                tile_start=r.tile_start.storage,
                tile_end=r.tile_end.storage,
                num_tiles=num_tiles)

        if config.cluster_cull:
            num_clusters = (capacity + CLUSTER_SIZE - 1) // CLUSTER_SIZE
            with self._marker_group("cluster_cull"):
                self._dispatch(k.build_cluster_aabb, "build_cluster_aabb",
                    thread_count=[num_clusters * CLUSTER_SIZE, 1, 1],
                    gaussians=primitive.values.storage,
                    num_gaussians_counter=primitive.active_count.storage,
                    cluster_aabb_min=r.cluster_aabb_min.storage,
                    cluster_aabb_max=r.cluster_aabb_max.storage,
                    max_splats=capacity,
                    num_clusters=num_clusters)
                self._dispatch(k.cull_clusters_frustum, "cull_clusters_frustum",
                    thread_count=[num_clusters, 1, 1],
                    cluster_aabb_min=r.cluster_aabb_min.storage,
                    cluster_aabb_max=r.cluster_aabb_max.storage,
                    camera=self.camera_buffer,
                    cluster_visible=r.cluster_visible.storage,
                    num_clusters=num_clusters)

        with self._marker_group("bin_count"):
            self._dispatch(k.bin_count, "bin_count",
                thread_count=[capacity, 1, 1],
                gaussians=primitive.values.storage,
                num_gaussians_counter=primitive.active_count.storage,
                camera=self.camera_buffer,
                projected_2d=r.projected_2d.storage,
                blend_data=r.blend_data.storage,
                tile_count_per_gaussian=r.tile_count_per_gaussian.storage,
                depth_keys=r.depth_sort.keys_lo.storage,
                depth_ids=r.depth_sort.values.storage,
                depth_count=r.depth_count.storage,
                visible_stats=r.visible_stats.storage,
                cluster_visible=r.cluster_visible.storage,
                filter_3D=primitive.filter_3d.storage,
                mip_enabled=1 if config.mip_enabled else 0,
                kernel_size=config.kernel_size,
                z_near=config.z_near_cull,
                max_splats=capacity,
                max_log_scale=self._size_limit(),
                **self._clip_kwargs())

        if self._sh is not None:
            with self._marker_group("sh_forward"):
                self._dispatch(k.sh_forward, "sh_forward",
                    thread_count=[capacity, 1, 1],
                    gaussians=primitive.values.storage,
                    num_gaussians_counter=primitive.active_count.storage,
                    camera=self.camera_buffer,
                    features_rest=self._sh.features_rest.storage,
                    tile_count_per_gaussian=r.tile_count_per_gaussian.storage,
                    blend_data=r.blend_data.storage,
                    active_sh_degree=contextual.sh_degree,
                    rest_floats=self._sh.rest_floats,
                    max_splats=capacity)

        with self._marker_group("depth_sort"):
            _, _, depth_sorted_ids = self._depth_sort.sort(r.depth_count, key_bits=32)
            self._dispatch(k.gather_tile_counts, "gather_tile_counts",
                thread_count=[capacity, 1, 1],
                depth_sorted_ids=depth_sorted_ids.storage,
                depth_count=r.depth_count.storage,
                tile_count_per_gaussian=r.tile_count_per_gaussian.storage,
                tile_count_by_depth=r.tile_count_by_depth.storage,
                visible_stats=r.visible_stats.storage,
                max_splats=capacity)

        with self._marker_group("scan_tile_offsets"):
            self._scan.scan(n=capacity, in_buf=r.tile_count_by_depth,
                            out_buf=r.pair_offset_by_depth)

        pairs = self._sort.resources
        pair_count = self._scan.resources.total
        with self._marker_group("bin_emit"):
            args = r.depth_sort.dispatch_args  # depth sort is finished for this frame
            self._dispatch(k.prepare_pair_args, "pair_dispatch_args", thread_count=[1, 1, 1],
                count_buf=pair_count.storage, dispatch_args=args.storage,
                record_words=1, max_splats=pairs.capacity)
            self._dispatch_indirect(k.bin_emit, "bin_emit", args,
                blend_data=r.blend_data.storage,
                camera=self.camera_buffer,
                depth_sorted_ids=depth_sorted_ids.storage,
                depth_count=r.depth_count.storage,
                pair_offset_by_depth=r.pair_offset_by_depth.storage,
                pair_total=pair_count.storage,
                tile_keys=pairs.keys_lo.storage,
                values=pairs.values.storage,
                max_sort_pairs=pairs.capacity)

        with self._marker_group("radix_sort"):
            # Pairs arrive front to back, so the stable sort only needs the tile index's bits.
            tile_bits = max(1, (num_tiles - 1).bit_length())
            sorted_tiles, _, sorted_values = self._sort.sort(pair_count, key_bits=tile_bits)

        with self._marker_group("identify_tile_ranges"):
            self._dispatch_indirect(k.identify_tile_ranges, "identify_tile_ranges", args,
                tile_keys=sorted_tiles.storage,
                tile_start=r.tile_start.storage,
                tile_end=r.tile_end.storage,
                n_buf=pair_count.storage,
                num_tiles=num_tiles)
        self.sorted_values = sorted_values

        with self._marker_group("bucket_scan"):
            self._dispatch(k.bucket_count, "bucket_count",
                thread_count=[num_tiles, 1, 1],
                tile_start=r.tile_start.storage,
                tile_end=r.tile_end.storage,
                bucket_count=r.bucket_count.storage,
                num_tiles=num_tiles)
            self._scan.scan(n=num_tiles, in_buf=r.bucket_count,
                            out_buf=r.bucket_offsets, total_buf=r.bucket_offset_total)

        if self.depth:
            self._record_depth(contextual)
            return
        if self.models is not None and self.models.record(self._commands, camera, self.width, self.height):
            self._record_models(contextual)
            return
        with self._marker_group("rasterize"):
            # One warp per tile, two pixels per lane, two vertically adjacent tiles per workgroup.
            self._dispatch(k.forward, "forward",
                thread_count=[self.num_tiles_x * TILE_WIDTH,
                              (self.num_tiles_y + 1) // 2 * TILE_HEIGHT, 1],
                blend_data=r.blend_data.storage,
                tile_start=r.tile_start.storage,
                tile_end=r.tile_end.storage,
                sorted_gaussian_ids=sorted_values.storage,
                camera=self.camera_buffer,
                bucket_offsets=r.bucket_offsets.storage,
                raster_checkpoints=r.raster_checkpoints.storage,
                output_image=r.output_image,
                gaussian_count_per_pixel=r.gaussian_count_per_pixel,
                extinction_hardness=contextual.hardness_value)

    def _record_models(self, contextual: IterationContextualVariables) -> None:
        """The forward with placed 3D models: forward_models.slang in place of forward.slang (#160)."""
        if self._model_kernels is None:
            self._model_kernels = self._library.load(self.MODEL_KERNELS)
        r = self.raster
        with self._marker_group("rasterize_models"):
            self._dispatch(self._model_kernels.forward_models, "forward_models",
                thread_count=[self.num_tiles_x * TILE_WIDTH, (self.num_tiles_y + 1) // 2 * 2 * TILE_HEIGHT, 1],
                blend_data=r.blend_data.storage,
                projected_2d=r.projected_2d.storage,
                tile_start=r.tile_start.storage,
                tile_end=r.tile_end.storage,
                sorted_gaussian_ids=self.sorted_values.storage,
                camera=self.camera_buffer,
                model_glass=self.models.glass, model_solid=self.models.solid, model_depth=self.models.depth,
                model_rect=spy.uint4(*self.models.rect),
                **self.models.shadow,
                output_image=r.output_image,
                gaussian_count_per_pixel=r.gaussian_count_per_pixel,
                extinction_hardness=contextual.hardness_value)

    def _record_depth(self, contextual: IterationContextualVariables) -> None:
        """The forward with depth: forward_depth.slang in place of forward.slang (#50)."""
        if self._depth_kernels is None:
            self._depth_kernels = self._library.load(self.DEPTH_KERNELS)
        if self.depth_image is None:
            self.depth_image = self.camera_buffer.device.create_texture(
                format=spy.Format.rg32_float, width=self.alloc_width, height=self.alloc_height,
                usage=spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access,
                label="depth_image")
        if self.median_slot is None:
            self.median_slot = self.camera_buffer.device.create_texture(
                format=spy.Format.r32_uint, width=self.alloc_width, height=self.alloc_height,
                usage=spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access,
                label="median_slot")
        r = self.raster
        normals = {}
        if self.normals is not None:
            if self._normal_kernels is None:
                self._normal_kernels = self._library.load(self.NORMAL_KERNELS)
            self._dispatch(self._normal_kernels.splat_normals, "splat_normals",
                thread_count=[int(self.normals.splat_normals.shape[0]), 1, 1],
                gaussians=self._primitive.values.storage,
                num_gaussians_counter=self._primitive.active_count.storage,
                camera=self.camera_buffer, splat_normals=self.normals.splat_normals.storage)
            normals = dict(splat_normals=self.normals.splat_normals.storage, normal_image=self.normals.image,
                           normal_checkpoints=self.normals.checkpoints.storage)
        with self._marker_group("rasterize_depth"):
            self._dispatch(self._depth_kernels.forward_depth, "forward_depth",
                thread_count=[self.num_tiles_x * TILE_WIDTH,
                              (self.num_tiles_y + 1) // 2 * TILE_HEIGHT, 1],
                blend_data=r.blend_data.storage,
                projected_2d=r.projected_2d.storage,
                tile_start=r.tile_start.storage,
                tile_end=r.tile_end.storage,
                sorted_gaussian_ids=self.sorted_values.storage,
                camera=self.camera_buffer,
                bucket_offsets=r.bucket_offsets.storage,
                raster_checkpoints=r.raster_checkpoints.storage,
                output_image=r.output_image,
                gaussian_count_per_pixel=r.gaussian_count_per_pixel,
                depth_image=self.depth_image,
                median_slot=self.median_slot,
                **({} if self.distortion_image is None else dict(
                    distortion_image=self.distortion_image,
                    distortion_checkpoints=self.distortion_checkpoints.storage)),
                **normals,
                extinction_hardness=contextual.hardness_value,
                depth_origin=float(self.depth_origin), depth_level=float(self.depth_level))

    def read_depth(self, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(expected, median) view depth of the last depth frame, float64, NaN where nothing was drawn
        (expected: alpha under 1e-6) or nothing hid half the light (median). ``alpha`` is the frame's
        coverage (the output image's .a)."""
        if self.depth_image is None:
            raise RuntimeError("no depth frame was rendered")
        raw = self.depth_image.to_numpy().reshape(self.alloc_height, self.alloc_width, 2)
        raw = raw[:self.height, :self.width].astype(np.float64)
        alpha = np.asarray(alpha, np.float64)[:self.height, :self.width]
        drawn = alpha > 1e-6
        expected = np.full(alpha.shape, np.nan)
        expected[drawn] = raw[..., 0][drawn] / alpha[drawn] + self.depth_origin
        median = np.where(raw[..., 1] > -1.0e38, raw[..., 1] + self.depth_origin, np.nan)
        return expected, median
