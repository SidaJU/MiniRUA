"""Coordinate contracts. RuaHarness: x approach/y fingers; Fast-RUA: z approach/y fingers."""
import numpy as np

HEXA_TO_PEAR = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])


def pose(value):
    value = np.asarray(value, dtype=float)
    if (value.shape != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[3], [0, 0, 0, 1])
            or not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(value[:3, :3]), 1., atol=1e-5)):
        raise ValueError('pose must be a finite rigid 4x4 transform')
    return value.copy()


def hexa_pose(tool_position, fast_rua_rotation):
    out = np.eye(4)
    out[:3, :3] = np.asarray(fast_rua_rotation) @ HEXA_TO_PEAR.T
    out[:3, 3] = tool_position
    return pose(out)


def fast_rua_rotation(tool_pose):
    return pose(tool_pose)[:3, :3] @ HEXA_TO_PEAR


def camera_in_robot(camera_position, camera_rotation, root_position, root_rotation):
    """OpenGL camera pose in robot-root frame; native camera position is env-local."""
    root_rotation = np.asarray(root_rotation)
    out = np.eye(4)
    out[:3, :3] = root_rotation.T @ np.asarray(camera_rotation)
    out[:3, 3] = root_rotation.T @ (np.asarray(camera_position) - root_position)
    return pose(out)
