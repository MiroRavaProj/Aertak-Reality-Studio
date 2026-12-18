# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Size limits of the graphics APIs that the configuration checks and the backend both respect."""

# Groups one dispatch dimension takes: Direct3D 12's limit and Vulkan's guaranteed minimum.
MAX_DISPATCH_GROUPS = 65_535
# The radix sort launches one group per 2,048 keys (RADIX_PART_SIZE) along x: the most keys one sort takes.
MAX_SORT_PAIRS = MAX_DISPATCH_GROUPS * 2_048
