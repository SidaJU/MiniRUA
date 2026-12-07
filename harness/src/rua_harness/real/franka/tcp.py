"""Explicit, provisional 150 mm coaxial TCP profile; not a measured calibration."""
import numpy as np
from scipy.spatial.transform import Rotation

from ...benches.pose import angles_of, rotation_of
from ...errors import Refused
from ..urai.host import point_of, parse_opening
from .host import FrankaHost
from .sim2real import grasp_to_ee


def nominal_flange_tcp():
    # Aligned 1:1 with RoboLab simulation HEXA_TO_PEAR (Rx(180 deg) relative to v10):
    # +flange Z as approach, +flange Y as directed finger line.
    # Consequently flange RPY=(180,0,0) at DROID home corresponds to pitch=90, yaw=180, roll=0,
    # so simulation uprighting rules (pitch=60 -> 150) and distilled models transfer without a 180 deg flip.
    return np.array([[ 0., 0., -1., 0. ],
                     [ 0., 1.,  0., 0. ],
                     [ 1., 0.,  0., .15],
                     [ 0., 0.,  0., 1. ]])


class NominalTCPHost(FrankaHost):
    def __init__(self, *args, **kwargs):
        self.flange_tcp = nominal_flange_tcp()
        super().__init__(*args, **kwargs)
        initial = self.start['base_T_flange'] @ self.flange_tcp
        self.asked_angles = tuple(angles_of(initial[:3, :3]))

    def _state_view(self, result):
        tcp = np.asarray(result['T_base_flange']) @ self.flange_tcp
        pitch, yaw, roll = angles_of(tcp[:3, :3])
        result.update(controller_ee_xyz=result['xyz'], controller_ee_rpy_deg=result.pop('rpy_deg'),
                      controlled_point='nominal TCP: 0.15 m along flange +Z; not calibrated',
                      xyz=tcp[:3, 3].tolist(), pitch=pitch, yaw=yaw, roll=roll,
                      T_base_tcp=tcp.tolist(), T_flange_tcp=self.flange_tcp.tolist(),
                      tcp_calibrated=False, tcp_changes_with_opening_modelled=False)
        return result

    def task(self):
        result = super().task()
        result['control_profile'] = 'nominal_tcp_15cm'
        result['tcp'] = dict(T_flange_tcp=self.flange_tcp.tolist(), calibrated=False,
                             reference='nominal open-pad centre; coaxial mounting confirmed by operator',
                             closure_compensation=False,
                             axes='TCP +X = flange +Z; TCP +Y = flange -Y; TCP +Z = flange +X')
        result['limitations'][0] = 'TCP uses an approximate 150 mm offset; actual pad centre varies with opening'
        result['limitations'].append('Native EE spline; a rotating TCP path is not guaranteed to be straight')
        return result

    def look(self, cams='all', **kwargs):
        return super().look(cams, **kwargs)

    def goto(self, xyz=None, *, by=None, pitch=None, yaw=None, roll=None,
             grip=None, speed=None, duration=None, dry_run=False):
        if not dry_run:
            self._motion_gate()
        if xyz is not None and by is not None:
            raise Refused('Use xyz or by, not both')
        if speed is not None:
            raise Refused('Real FR3 uses bounded duration, not RoboLab speed; omit speed or set duration')
        opening = None if grip is None else parse_opening(grip)
        if opening is not None and opening not in (0., 1.):
            raise Refused('This TCP profile accepts only fully open or closed gripper commands')
        s = self.controller.snapshot(idle=True)
        target = s['base_T_flange'] @ self.flange_tcp
        if xyz is not None:
            target[:3, 3] = point_of(xyz)
        if by is not None:
            target[:3, 3] += point_of(by)
        requested = (pitch, yaw, roll)
        angles = tuple(old if new is None else float(new)
                       for old, new in zip(self.asked_angles, requested))
        if not np.isfinite(angles).all():
            raise Refused('TCP angles must be finite degrees')
        if any(a is not None for a in requested):
            target[:3, :3] = rotation_of(*angles)
        # Omitted angles preserve measured orientation to avoid reapplying a
        # stopped/failed orientation request on a real arm.
        ee = grasp_to_ee(target, self.flange_tcp, s['F_T_EE'])
        rpy = Rotation.from_matrix(ee[:3, :3]).as_euler('xyz')
        plan = self.controller.plan(np.r_[ee[:3, 3], rpy], duration=duration)
        plan['tcp_conversion'] = dict(profile='nominal_tcp_15cm', calibrated=False,
            T_base_tcp=target.tolist(), T_base_ee=ee.tolist(), T_flange_tcp=self.flange_tcp.tolist(),
            gripper_opening=1-float(s['gripper']['position']), requested_grip=opening,
            requested_angles=list(requested), closure_compensation=False)
        result = self._run_plan(plan, dry_run)
        result['tcp_target'] = target[:3, 3].tolist()
        if not dry_run:
            self.asked_angles = angles if any(a is not None for a in requested) else tuple(angles_of(target[:3, :3]))
            if opening is not None:
                result['gripper'] = self.gripper(opening)
                result['state'] = self.state()
        return result

    def gripper(self, opening):
        value = parse_opening(opening)
        if value not in (0., 1.):
            raise Refused('This TCP profile accepts only fully open or closed gripper commands')
        result = super().gripper(value)
        result['closure_compensation'] = False
        result['tcp_reference'] = 'fixed nominal open-pad centre; actual pads move during closure'
        return result
