"""Conversions shared by the live ROS path (no ROS runtime required)."""

import numpy as np


# Optical coordinates: x right, y down, z forward.
# ROS map coordinates: x forward, y left, z up.
OPTICAL_TO_ROS = np.array(
    [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]],
    dtype=np.float64,
)


def depth_to_metres(depth, scale):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Depth scale must be positive metres per depth unit")
    result = np.asarray(depth, dtype=np.float32) * scale
    result[~np.isfinite(result) | (result <= 0)] = 0
    return result


def pack_xyz_rgb(points, colors):
    """Return the little-endian XYZ float32 / packed RGB uint32 ROS payload."""
    colors = np.clip(colors * 255, 0, 255).astype(np.uint32)
    payload = np.empty(len(points), dtype=[("xyz", "<f4", (3,)), ("rgb", "<u4")])
    payload["xyz"] = points
    payload["rgb"] = (colors[:, 0] << 16) | (colors[:, 1] << 8) | colors[:, 2]
    return payload.tobytes()
