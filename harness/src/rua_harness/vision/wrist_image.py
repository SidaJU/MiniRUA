"""Rotate a calibrated pinhole RGB-D observation by 180 degrees."""

import numpy as np


def rotate_rgbd_180(rgb, depth, k, camera_pose):
    """Rotate pixels and express their rays in the rotated optical frame."""
    height, width = depth.shape
    k = k.copy()
    k[0, 2] = width - 1 - k[0, 2]
    k[1, 2] = height - 1 - k[1, 2]
    camera_pose = camera_pose.copy()
    # Rolling about the optical axis negates both transverse axes and
    # preserves the viewing direction and camera centre in CV and GL frames.
    camera_pose[:3, :2] *= -1
    return (np.ascontiguousarray(rgb[::-1, ::-1]),
            np.ascontiguousarray(depth[::-1, ::-1]), k, camera_pose)
