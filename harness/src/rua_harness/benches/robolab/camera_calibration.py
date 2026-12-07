"""FR3 rectified camera calibration for the RoboLab DROID asset."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import pose

CALIBRATION_FILE = 'fr3_cameras.json'
CAMERA_FRAMES = {'over_shoulder': ('external', 'T_base_camera'), 'wrist': ('wrist', 'T_flange_camera')}


def freeze_fr3_cameras(path):
    """Keep only the camera geometry from the FR3 machine configuration."""
    models = json.loads(Path(path).read_text())['cameras']
    out = {}
    for name, (role, frame) in CAMERA_FRAMES.items():
        matches = [model for model in models if model['role'] == role]
        if len(matches) != 1:
            raise ValueError(f'Expected one FR3 {role} camera')
        model = matches[0]
        if (model['view'] != 'LEFT rectified' or model['translation_units'] != 'meters'
                or model['transform_name'] != frame or model['image_size'] != [1280, 720]):
            raise ValueError(f'Unexpected frame or calibration mode for {name}')
        k = np.asarray(model['K'], dtype=float)
        if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0
                or not np.allclose(k[[0, 1], [0, 1]], k[0, 0], atol=1e-6, rtol=0)
                or not np.allclose(k[[0, 1], [1, 0]], 0)
                or not np.allclose(k[2], [0, 0, 1])
                or not (0 <= k[0, 2] < 1280 and 0 <= k[1, 2] < 720)):
            raise ValueError(f'{name} needs a rectified square-pixel pinhole matrix')
        out[name] = {'image_size': model['image_size'], 'K': k.tolist(),
                     'frame': frame, 'transform_cv': pose(model['transform']).tolist()}
    return out


def camera_pose_gl(transform_cv):
    """Re-express a calibrated OpenCV optical frame as an OpenGL optical frame."""
    return pose(transform_cv) @ np.diag([1., -1., -1., 1.])


def padded_size(model):
    """Render a centered larger image so a crop can restore the measured principal point."""
    size = np.asarray(model['image_size'])
    center = np.asarray(model['K'])[:2, 2]
    margin = np.ceil(np.abs(center - size / 2) + 1).astype(int)
    return tuple(int(v) for v in ((size + 2 * margin + 15) // 16 * 16))


def configure_fr3_cameras(scene, names, models):
    init = scene.robot.init_state
    root = np.eye(4)
    root[:3, :3] = Rotation.from_quat(init.rot, scalar_first=True).as_matrix()
    root[:3, 3] = init.pos
    for name, model in models.items():
        camera = getattr(scene, names[name])
        target = camera_pose_gl(model['transform_cv'])
        if name == 'over_shoulder':
            target = root @ target
            camera.update_latest_camera_pose = True
        else:
            camera.prim_path = '{ENV_REGEX_NS}/robot/panda_link8/wrist_cam'
        quat = tuple(Rotation.from_matrix(target[:3, :3]).as_quat(scalar_first=True).tolist())
        camera.offset = camera.offset.replace(pos=tuple(target[:3, 3].tolist()), rot=quat, convention='opengl')
        camera.width, camera.height = padded_size(model)
        pixel_size = camera.spawn.focal_length / model['K'][0][0]
        camera.spawn = camera.spawn.replace(horizontal_aperture=camera.width * pixel_size,
            vertical_aperture=camera.height * pixel_size, horizontal_aperture_offset=0., vertical_aperture_offset=0.)


def crop_to_calibration(rgb, depth, measured_k, model):
    """Apply the same crop to RGB and depth and express the measured K in crop pixels."""
    w, h = model['image_size']
    expected = np.asarray(model['K'])
    k = measured_k.copy()
    x, y = np.rint(k[:2, 2] - expected[:2, 2]).astype(int)
    if x < 0 or y < 0 or x + w > rgb.shape[1] or y + h > rgb.shape[0]:
        raise RuntimeError('FR3 camera crop is outside the rendered view')
    k[:2, 2] -= [x, y]
    if not np.allclose(k, expected, rtol=0, atol=.51) or not np.allclose(
            k[[0, 1], [0, 1]], expected[[0, 1], [0, 1]], rtol=0, atol=.02):
        raise RuntimeError('Rendered FR3 camera intrinsics differ from calibration')
    return rgb[y:y+h, x:x+w], depth[y:y+h, x:x+w], k
