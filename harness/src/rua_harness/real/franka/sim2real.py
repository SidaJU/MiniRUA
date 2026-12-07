"""Read-only RoboLab observation and grasp-point motion previews on the FR3."""
import numpy as np
from scipy.spatial.transform import Rotation

from ...benches.pose import rotation_of
from ...errors import Refused
from ..urai.host import point_of
from .controller import MotionDisabled, transform
from .host import FrankaHost


def grasp_to_ee(target_grasp, flange_grasp, flange_ee):
    """Convert a base-frame grasp target to a controller EE target."""
    return transform(target_grasp) @ np.linalg.inv(transform(flange_grasp)) @ transform(flange_ee)


def validate_grasp_calibration(calibration):
    if calibration is None:
        return None
    if not isinstance(calibration, dict) or set(calibration) != {'T_flange_grasp', 'gripper_opening'}:
        raise ValueError('Provide T_flange_grasp and its measured gripper_opening')
    flange_grasp = transform(calibration['T_flange_grasp'])
    opening = float(calibration['gripper_opening'])
    if not 0 <= opening <= 1:
        raise ValueError('Calibration gripper_opening must be in [0, 1]')
    return flange_grasp, opening


class TransferHost(FrankaHost):
    def __init__(self, *args, grasp_calibration=None, **kwargs):
        self.grasp_calibration = validate_grasp_calibration(grasp_calibration)
        super().__init__(*args, **kwargs)

    def goto(self, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, dry_run=False):
        if not dry_run:
            raise MotionDisabled('FR3 sim-to-real profile supports read-only goto previews only')
        if self.grasp_calibration is None:
            raise Refused('A measured T_flange_grasp is required for a grasp-point preview')
        if xyz is not None and by is not None:
            raise Refused('Use xyz or by, not both')
        flange_grasp, calibrated_opening = self.grasp_calibration
        snapshot = self.controller.snapshot(idle=True)
        if abs(1 - float(snapshot['gripper']['position']) - calibrated_opening) > .02:
            raise Refused('Current gripper opening differs from the grasp calibration opening')
        target = snapshot['base_T_flange'] @ flange_grasp
        if xyz is not None:
            target[:3, 3] = point_of(xyz)
        if by is not None:
            target[:3, 3] += point_of(by)
        angles = (pitch, yaw, roll)
        if all(a is not None for a in angles):
            target[:3, :3] = rotation_of(*map(float, angles))
        elif any(a is not None for a in angles):
            raise Refused('Preview requires all three orientation angles or none')
        ee = grasp_to_ee(target, flange_grasp, snapshot['F_T_EE'])
        rpy = Rotation.from_matrix(ee[:3, :3]).as_euler('xyz')
        plan = self.controller.plan(np.r_[ee[:3, 3], rpy])
        return self._run_plan(plan, dry_run=True)
