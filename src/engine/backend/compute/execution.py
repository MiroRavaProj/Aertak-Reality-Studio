# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Execution constants shared with ``shaders/common/execution.slang``."""

TILE_WIDTH = 8
TILE_HEIGHT = 8
TILE_AREA = 64
CLUSTER_SIZE = 128
RADIX_DIGITS = 256
RADIX_KEYS_PER_THREAD = 8
RADIX_PASSES = 8
RADIX_PART_SIZE = 2048
# Groups one dispatch dimension takes: D3D12's limit and Vulkan's guaranteed minimum. The radix sort launches one
# group per RADIX_PART_SIZE keys along x, so it sorts at most MAX_SORT_PAIRS keys.
MAX_DISPATCH_GROUPS = 65_535
MAX_SORT_PAIRS = MAX_DISPATCH_GROUPS * RADIX_PART_SIZE
RADIX_GLOBAL_HIST_SIZE = 2048
SCAN_BLOCK_SIZE = 1024
RASTER_BUCKET_SIZE = 32
