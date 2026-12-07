"""Native single-arm host, independent of URAI's dual-arm frames and HTTP routes."""
from __future__ import annotations

import math
import time
import numpy as np
from scipy.spatial.transform import Rotation

from ...errors import Refused
from ...kernel.host import CallFailed, Stop
from ...vision import overlay
from ...vision.rgbd import DepthScene, spot
from ..urai.host import parse_opening, point_of, UraiHost
from .controller import MotionDisabled, vector

PUBLIC = ('goto', 'gripper', 'home', 'wait', 'look', 'image', 'depth', 'camera',
          'to_world', 'to_pixel', 'state', 'task', 'find', 'measure', 'things')


class FrankaHost:
    def __init__(self, controller, cameras, instruction, *, step_limit=2000,
                 attach=lambda *a: None, log=lambda e: None, record_state=lambda e: None, sam3_url=''):
        self.controller, self.cameras, self.instruction = controller, cameras, instruction
        self.step, self.step_limit = 0, step_limit
        self.attach, self.log, self.record_state = attach, log, record_state
        self.start = controller.snapshot(idle=True)
        self.scene = None
        self.camera_names = [cameras.external, 'wrist']
        self.cameras.refresh(self.camera_names)
        if sam3_url:
            self.scene = DepthScene(sam3_url, cams=self.camera_names, check_cam=cameras.name, log=log)
            self.scene.bind(self.views)

    @property
    def over(self):
        return self.step_limit is not None and self.step >= self.step_limit

    def dispatch(self, name, args, kwargs):
        if name not in PUBLIC:
            raise CallFailed('RobotError', f'No FR3 tool {name!r}')
        if self.over:
            raise Stop('Action budget exhausted')
        try:
            return getattr(self, name)(*args, **kwargs)
        except MotionDisabled as exc:
            raise CallFailed('NotExecuted', str(exc)) from exc
        except (Refused, ValueError) as exc:
            raise CallFailed('ValueError', str(exc)) from exc
        except (RuntimeError, TimeoutError) as exc:
            raise CallFailed('RobotError', str(exc)) from exc

    def state(self):
        s = self.controller.snapshot()
        g = s['gripper']
        result = {'arm': 'panda', 'robot_model': 'Franka Research 3', 'frame': 'base',
                  'controlled_point': 'controller EE; NOT a calibrated fingertip TCP',
                  'xyz': s['pose'][:3].tolist(), 'rpy_deg': np.degrees(s['pose'][3:]).tolist(),
                  'joints_rad': s['q'].tolist(), 'joint_velocities_rad_s': s['dq'].tolist(),
                  'T_base_ee': s['base_T_ee'].tolist(), 'T_base_flange': s['base_T_flange'].tolist(),
                  'F_T_EE': s['F_T_EE'].tolist(), 'gripper_opening': 1-float(g['position']),
                  'gripper_width_m': None, 'gripper_object_detected': g.get('object_detected'),
                  'gripper_fault': g.get('raw', {}).get('fault_code'),
                  'service': s['service'], 'read_only': not self.controller.allow_motion,
                  'step': self.step, 'step_limit': self.step_limit}
        result = self._state_view(result)
        self.record_state(result)
        return result

    def _state_view(self, result):
        return result

    def task(self):
        return {'instruction': self.instruction, 'arm': 'panda', 'frame': 'base',
                'read_only': not self.controller.allow_motion, 'step': self.step, 'step_limit': self.step_limit,
                'home_joints_rad': self.start['q'].tolist(),
                'sam3_available': self.scene is not None,
                'table_guard': self.controller.table_guard.describe(),
                'limitations': ['Controller EE is not a calibrated fingertip TCP',
                               'No scene collision model or full-path IK check',
                               'No robot-pixel mask; geometry may include the robot',
                               'Depth accuracy and absolute calibration accuracy not independently verified']}

    def _motion_gate(self):
        if not self.controller.allow_motion:
            raise MotionDisabled('Read-only session: no arm or gripper motion is allowed')

    def _run_plan(self, plan, dry_run):
        self.log({'kind': 'franka_preview', 'plan': plan, 'dry_run': dry_run})
        if dry_run:
            return dict(plan, dry_run=True, motion_executed=False)
        if self.step_limit is not None and self.step + math.ceil(plan['duration_seconds']/.04) > self.step_limit:
            raise MotionDisabled('Requested trajectory exceeds the remaining action budget')
        try:
            report = self.controller.execute(plan)
        finally:
            self.cameras.invalidate()
        self.step += math.ceil(float(report['job'].get('elapsed_seconds', plan['duration_seconds']))/.04)
        s = self.controller.snapshot()
        if plan['action_space'] == 'joint_position':
            reached = np.max(np.abs(s['q'] - plan['target'])) < .01
        else:
            target = np.asarray(plan['target'])
            angular = (Rotation.from_euler('xyz', s['pose'][3:]) * Rotation.from_euler('xyz', target[3:]).inv()).magnitude()
            reached = np.linalg.norm(s['pose'][:3]-target[:3]) < .002 and angular < np.radians(1)
        result = {'motion_executed': True, 'reached': bool(reached), 'job': report['job'],
                  'state': self.state(), 'accuracy': report.get('accuracy')}
        if not reached:
            raise RuntimeError('Controller completed but final feedback is outside tolerance; no retry')
        return result

    def goto(self, xyz=None, *, by=None, rpy_deg=None, duration=None, dry_run=False):
        if not dry_run:
            self._motion_gate()
        if xyz is not None and by is not None:
            raise ValueError('Use xyz or by, not both')
        s = self.controller.snapshot(idle=True)
        target = s['pose'].copy()
        if xyz is not None:
            target[:3] = point_of(xyz)
        if by is not None:
            target[:3] += point_of(by)
        if rpy_deg is not None:
            target[3:] = np.radians(vector(rpy_deg, 3))
        return self._run_plan(self.controller.plan(target, duration=duration), dry_run)

    def home(self, *, duration=None, dry_run=False):
        if not dry_run:
            self._motion_gate()
        return self._run_plan(self.controller.plan(self.start['q'], joint=True, duration=duration), dry_run)

    def gripper(self, opening):
        self._motion_gate()
        started = time.monotonic()
        try:
            g = self.controller.gripper(parse_opening(opening))
        finally:
            self.cameras.invalidate()
        self.step += math.ceil((time.monotonic()-started)/.04)
        return {'opening': 1-float(g['position']), 'width_m': None, 'holding': g.get('object_detected'),
                'raw': g['raw'], 'motion_executed': True, 'step': self.step}

    def wait(self, n):
        if isinstance(n, bool) or not isinstance(n, (int, float)) or not 1 <= n <= 200 or int(n) != n:
            raise ValueError('wait requires an integer 1..200')
        time.sleep(n*.04)
        self.step += int(n)
        return {'seconds': n*.04, 'active_hold_command_sent': False, 'state': self.state()}

    def views(self, names):
        return self.cameras.refresh(names, step=self.step)

    def image(self, cam='head'):
        cam = self.cameras.name(cam)
        return self.views([cam])[cam].image.copy()

    def depth(self, cam='head'):
        cam = self.cameras.name(cam)
        return self.cameras.cached([cam])[cam].depth.copy()

    def camera(self, cam='head'):
        cam = self.cameras.name(cam)
        self.cameras.cached([cam])
        return dict(self.cameras.meta[cam], width=self.cameras.cache[cam].camera.width,
                    height=self.cameras.cache[cam].camera.height, frame='base',
                    optical_axes='x right, y down, z forward', translation_units='meters')

    def to_world(self, cam, xy, *, z=None, pair=None):
        cam = self.cameras.name(cam)
        if pair is not None:
            pair = (self.cameras.name(pair[0]), pair[1])
        names = [cam] if pair is None else [cam, pair[0]]
        return spot(self.cameras.cached(names), cam, xy, z=z, pair=pair, check_cam=self.cameras.name)

    def to_pixel(self, xyz, cam='head'):
        cam = self.cameras.name(cam)
        return self.cameras.cached([cam])[cam].camera.pixel(point_of(xyz))

    def look(self, cams='head', *, grid=False, marks=None, masks=None, crop=None, zoom=None, tile=False, note=None):
        names = self.camera_names if cams is None or cams == 'all' else [cams] if isinstance(cams, str) else list(cams)
        names = [self.cameras.name(n) for n in names]
        if not names or (crop is not None and len(names) != 1):
            raise ValueError('Use at least one camera; crop applies to one camera')
        views = self.views(names)
        images = []
        for name, view in views.items():
            im, _ = overlay.render(view.image, cam=name, grid=bool(grid), marks=marks,
                                   outlines=UraiHost._outlines(self, masks, name), crop=crop, zoom=zoom,
                                   project=lambda p, c=view.camera: c.pixel(point_of(p)))
            images.append((name, im))
        if tile and len(images) > 1:
            self.attach('look', overlay.side_by_side([im for _, im in images]), f'FR3 {names}: {note or ""}')
        else:
            for name, im in images:
                self.attach('look', im, f'FR3 {name}: {note or ""}')
        return {'cameras': names, 'frames': {n: self.cameras.meta[n]['frame_id'] for n in names}}

    def _perception(self):
        if self.scene is None:
            raise ValueError('SAM3 is not configured. Use look, depth, to_world and to_pixel; no segmentation result is fabricated.')
        return self.scene

    def find(self, cam='head', text=None, **kwargs):
        return self._perception().find(self.cameras.name(cam), text, **kwargs)

    def measure(self, target, *, cams='auto'):
        return self._perception().measure(target, cams=cams)

    def things(self):
        return self._perception().things()
