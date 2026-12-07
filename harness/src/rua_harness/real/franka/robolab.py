"""RoboLab's ArmHost/results over physical FR3 observations and native TCP IK.

The 85 mm gap is a nominal Robotiq 2F-85 parameter; open->close retracts 13.6 mm along -approach.
Raw-register gap is an estimate, not an independent physical measurement.
"""
from dataclasses import asdict
import math
import numpy as np
from scipy.spatial.transform import Rotation

from ...benches.armhost import ArmHost, HOLD_MIN_M, PRESSING, opening_of, point_of, speed_of, vector_of, brief
from ...benches import results as R
from ...benches.pose import turn_deg
from ...errors import Refused
from ...kernel.host import CallFailed
from ...vision.rgbd import DepthScene
from .controller import MotionDisabled
from .tcp import nominal_flange_tcp
from .ik_preflight import IKPreflight
from .robolab_controller import MAX_SPEED_M_S, MIN_SPEED_M_S
from .tcp_path import TCPPath, TCPPathRejected, rigid, TRANSLATION_SPEED_CAP, reduced_waypoint_count

CALLS = ('goto', 'arc', 'gripper', 'home', 'wait', 'find', 'measure', 'to_world',
         'to_pixel', 'task', 'state', 'image', 'depth', 'look', 'camera', 'things')
MOTIONS = ('goto', 'arc', 'gripper', 'home')
GAP_M = .085
PAD_ADVANCE_M = .0136


class RealBackend:
    def __init__(self, controller, cameras, instruction, step_limit, log, *, pad_advance_m=PAD_ADVANCE_M):
        self.controller, self.cameras, self.log = controller, cameras, log
        self.step, self.step_limit, self.failure = 0, step_limit, None
        self.flange_tcp = nominal_flange_tcp()
        is_impedance = getattr(controller, 'control_profile', 'official_cartesian') in ('cartesian_impedance', 'cartesian_impedance_stiff')
        self.ik_preflight = (
            IKPreflight(self.flange_tcp, min_sigma=.020, max_joint_step_rad=.60, joint_margin_rad=.010)
            if is_impedance else IKPreflight(self.flange_tcp)
        )
        self.pad_advance_m = float(pad_advance_m)
        self.refresh()
        self.home = self.proprio['tcp'].copy()
        self.asked_rotation = self.home[:3, :3].copy()
        self.facts = dict(instruction=instruction, robot='FR3 / Robotiq 2F-85',
            frame='robot_root', table_height_m=controller.table_guard.table_z,
            control_profile='robolab', tcp_calibrated=False, pad_advance_m=self.pad_advance_m,
            closure_compensation=bool(self.pad_advance_m > 0.),
            motion_speed_source='operator configuration', motion_speed_m_s=controller.motion_speed_m_s,
            width_source='nominal 85 mm linear raw-register estimate',
            step_s=1/15, physical_success_judge='operator',
            limits='Franka internal IK; joint timing estimate 0.90 rad/s, speed watchdog 1.4 rad/s; max 0.30 m/s safety cap')

    @property
    def over(self):
        return self.failure is not None or self.step >= self.step_limit

    def over_reason(self):
        return self.failure or 'Action budget exhausted; success is judged by the operator'

    def fail(self, reason):
        self.failure = reason

    def refresh(self):
        self.snapshot = self.controller.snapshot(idle=True)
        g = self.snapshot['gripper']
        self.controller.check_gripper(g)
        raw = g['raw']
        position = float(raw['position'])
        requested = float(raw['requested_position'])
        if not 0 <= position <= 255 or not 0 <= requested <= 255:
            raise RuntimeError('Invalid Robotiq register feedback')
        self.proprio = dict(tcp=self.snapshot['base_T_flange'] @ self.flange_tcp,
                            width=GAP_M*(1-position/255))
        self.command = 1-requested/255
        return self.proprio

    def reply(self, result=None):
        self.refresh()
        return dict(result=result, proprio=self.proprio, level=1-2*self.command,
                    grip_goal=self.command, log=[])

    @staticmethod
    def binary(value):
        if value is not None and (not np.isfinite(float(value)) or float(value) not in (0., 1.)):
            raise Refused('Robotiq accepts only fully open/closed commands')
        return None if value is None else float(value)

    def _segments(self, target, speed, closure):
        """Preflight every segment before any arm/gripper side effect."""
        start = self.proprio['tcp'].copy()
        r = Rotation.from_matrix(target[:3, :3]) * Rotation.from_matrix(start[:3, :3]).inv()
        floor = self.controller.table_guard.minimum_ee_z if self.controller.table_guard.enabled else None
        f_ee = self.snapshot['F_T_EE']
        initial = self.snapshot['base_T_ee']
        state = self.snapshot['packet']['robot']['state']
        jacobian = state.get('jacobian')
        timing = {} if jacobian is None else dict(
            jacobian=np.asarray(jacobian).reshape((6, 7), order='F'), joints=self.snapshot['q'])
        try:
            reference = self.controller.table_guard.reference_f_t_ee if floor is not None else f_ee
            whole = TCPPath(initial, target, self.flange_tcp, f_ee, speed, closure, floor, reference, **timing)
            return [(target, whole)]
        except ValueError as exc:
            if '15 seconds' not in str(exc):
                raise
        n = reduced_waypoint_count(np.linalg.norm(target[:3, 3]-start[:3, 3]), r.magnitude())
        if n > 200:
            raise Refused('Requested TCP path has too many segments')
        result = []
        for i in range(1, n+1):
            pose = np.eye(4)
            pose[:3, 3] = start[:3, 3] + (target[:3, 3]-start[:3, 3])*i/n
            pose[:3, :3] = Rotation.from_rotvec(r.as_rotvec()*i/n).as_matrix() @ start[:3, :3]
            path = TCPPath(initial, pose, self.flange_tcp, f_ee, speed, closure if i == 1 else None, floor, reference, **timing)
            result.append((pose, path))
            initial = pose @ np.linalg.inv(self.flange_tcp) @ f_ee
        return result

    def _dry_reply(self, *, ok, why, effective=None, compensation=0., end=None):
        res = dict(moved=False, reached=bool(ok), blocked=False, steps=0, err_m=0., err_deg=0.,
                   reach={'ok': bool(ok), 'why': why})
        if effective is not None:
            res['effective_target'] = effective[:3, 3].tolist()
            res['compensation_m'] = compensation
        if end is not None:
            res['end'] = end
        return dict(result=res, proprio=self.proprio, level=1-2*self.command,
                    grip_goal=self.command, log=[])

    def _safe_speed(self, speed):
        cap = min(self.controller.motion_speed_m_s, MAX_SPEED_M_S)
        if speed is None:
            return cap
        return min(max(float(speed), MIN_SPEED_M_S), cap)

    def goto(self, pose, grip=None, dry_run=False, speed=None):
        speed = self._safe_speed(speed)  # defaults to configured max speed (0.30 m/s); honors explicit slow speed
        if not dry_run:
            if not self.controller.allow_motion:
                raise MotionDisabled('Read-only session: arm and gripper commands are disabled')
            if self.failure:
                raise MotionDisabled('Previous motion failed; no further motion in this session')
        target = rigid(pose).copy()
        grip = self.binary(grip)
        self.refresh()
        # On open -> close transitions, retract TCP along -approach by pad_advance_m
        # (13.6 mm, matching RoboLab sim) so Robotiq 2F-85 finger pads close in place.
        closure = None if grip is None or abs(grip-self.command) <= .02 else 1-grip
        compensation = self.pad_advance_m if (closure is not None and closure >= .5 and self.pad_advance_m > 0.) else 0.
        effective = target.copy()
        if compensation > 0.:
            effective[:3, 3] = effective[:3, 3] - compensation * effective[:3, 0]
        if dry_run:
            try:
                self._segments(effective, speed, closure)
                ik_report = self.ik_preflight.check(self.snapshot['q'], self.proprio['tcp'], [effective])
            except (TCPPathRejected, Refused) as exc:
                self.log({'kind': 'franka_ik_preflight', 'op': 'goto', 'dry_run': True, 'ok': False, 'reason': str(exc)})
                return self._dry_reply(ok=False, why=str(exc), effective=effective, compensation=compensation)
            self.log({'kind': 'franka_ik_preflight', 'op': 'goto', 'dry_run': True, 'ok': True, **ik_report})
            why = (f"IK preflight OK (min_sigma={ik_report.get('min_sigma')}, "
                   f"min_joint_margin={ik_report.get('min_joint_margin_deg')} deg)")
            return self._dry_reply(ok=True, why=why, effective=effective, compensation=compensation)
        segments = self._segments(effective, speed, closure)
        cost = sum(math.ceil(path.duration*15) for _, path in segments)
        if self.step + cost > self.step_limit:
            raise MotionDisabled('TCP path exceeds remaining action budget')
        try:
            ik_report = self.ik_preflight.check(self.snapshot['q'], self.proprio['tcp'], [effective])
            self.log({'kind': 'franka_ik_preflight', 'op': 'goto', 'ok': True, **ik_report})
        except TCPPathRejected as exc:
            self.log({'kind': 'franka_ik_preflight', 'op': 'goto', 'ok': False, 'reason': str(exc)})
            raise
        before = self.step
        execution_attempted = False
        blocked = False
        is_impedance = getattr(self.controller, 'control_profile', 'official_cartesian') in ('cartesian_impedance', 'cartesian_impedance_stiff')
        try:
            for i, (waypoint, _) in enumerate(segments):
                plan = self.controller.plan_tcp(waypoint, self.flange_tcp, speed=speed,
                                               closure=closure if i == 0 else None)
                self.log({'kind': 'franka_preview', 'plan': plan, 'dry_run': False,
                          'pad_advance_compensation_m': compensation if i == 0 else 0.,
                          'segment': i, 'segments': len(segments)})
                if self.step + math.ceil(plan['duration_seconds']*15) > self.step_limit:
                    raise MotionDisabled('Remaining action budget exhausted before next segment')
                # Latch before entry: an arm/submission error can leave motion
                # uncertain even if no successful acknowledgement was received.
                execution_attempted = True
                report = self.controller.execute_tcp(plan)
                self.step += max(1, math.ceil(report['job'].get('elapsed_seconds', plan['duration_seconds'])*15))
                self.refresh()
                pos_err = float(np.linalg.norm(self.proprio['tcp'][:3, 3]-waypoint[:3, 3]))
                rot_err_deg = turn_deg(self.proprio['tcp'][:3, :3], waypoint[:3, :3])
                if is_impedance:
                    is_stiff = getattr(self.controller, 'control_profile', None) == 'cartesian_impedance_stiff'
                    if report['job'].get('blocked') or pos_err > (.010 if is_stiff else .015) or rot_err_deg > 5.8:
                        blocked = True
                        break
                elif pos_err > .005 or rot_err_deg > math.degrees(.02):
                    raise RuntimeError('TCP feedback outside tolerance; remaining segments cancelled')
        except TCPPathRejected:
            if execution_attempted:
                self.failure = 'Physical motion preceded a later path rejection; remaining motion cancelled'
            raise
        except BaseException:
            self.failure = 'Physical motion interrupted or failed; no automatic retry/recovery'
            raise
        finally:
            self.cameras.invalidate()
        actual = self.proprio['tcp']
        if not blocked:
            self.asked_rotation = effective[:3, :3].copy()
        why_txt = ('Compliant Cartesian impedance stopped on contact' if blocked else
                   '1 kHz torque-level Cartesian impedance control' if is_impedance else
                   '1 kHz TCP poses executed by Franka Control internal IK')
        return self.reply(dict(moved=True, reached=not blocked, blocked=blocked, steps=self.step-before,
            err_m=float(np.linalg.norm(actual[:3, 3]-effective[:3, 3])),
            err_deg=turn_deg(actual[:3, :3], effective[:3, :3]),
            reach={'ok': True, 'why': why_txt},
            effective_target=effective[:3, 3].tolist(), compensation_m=compensation))

    def open_gripper(self):
        """Open Robotiq directly without starting libfranka CartesianPose (safe even near arm singularity)."""
        if not self.controller.allow_motion:
            raise MotionDisabled('Read-only session: arm and gripper commands are disabled')
        if self.failure:
            raise MotionDisabled('Previous motion failed; no further motion in this session')
        if self.step + 1 > self.step_limit:
            raise MotionDisabled('Gripper open exceeds remaining action budget')
        t0 = self.controller.clock()
        self.controller.gripper(1.0)
        elapsed = max(0., self.controller.clock() - t0)
        steps = min(max(1, math.ceil(elapsed * 15)), self.step_limit - self.step)
        self.step += steps
        self.refresh()
        self.cameras.invalidate()
        return self.reply(dict(moved=True, reached=True, blocked=False, steps=steps,
                               width=self.proprio['width'], level=-1., goal=-1.))

    def call(self, op, **args):
        if op == 'state':
            return self.reply()
        if op == 'goto':
            return self.goto(**args)
        if op == 'gripper':
            opening = self.binary(args['opening'])
            if opening == 1.:
                return self.open_gripper()
            out = self.goto(self.proprio['tcp'], grip=opening)
            goal = 1-2*opening
            out['result'].update(width=self.proprio['width'], level=goal, goal=goal)
            return out
        if op == 'home':
            out = self.goto(self.home)
            out['result'].update(goal=self.home, home_m=out['result']['err_m'], home_deg=out['result']['err_deg'])
            return out
        if op == 'wait':
            n = args['n']
            if type(n) is not int or not 1 <= n <= 400 or self.step+n > self.step_limit:
                raise Refused('wait requires 1..400 steps within the remaining budget')
            for _ in range(n):
                if self.controller.stop_request is not None:
                    self.controller.stop_request.check()
                self.controller.sleep(1/15)
                self.step += 1
            self.cameras.invalidate()
            return self.reply({'steps': n})
        if op == 'arc':
            dry_run = bool(args.get('dry_run'))
            arc_speed = self._safe_speed(args.get('speed'))
            arc_grip = self.binary(args.get('grip'))
            start = self.proprio['tcp'].copy()
            center, axis = np.asarray(args['center']), np.asarray(args['axis'])
            axis = axis/np.linalg.norm(axis)
            angle = args['angle']
            n = reduced_waypoint_count(np.linalg.norm(start[:3, 3]-center)*abs(angle), angle, arc=True)
            if n > 200:
                raise Refused('Arc requires too many waypoints')
            before = self.step
            targets = []
            for i in range(1, n+1):
                rot = Rotation.from_rotvec(axis*angle*i/n).as_matrix()
                target = start.copy()
                target[:3, :3] = rot @ start[:3, :3]
                target[:3, 3] = center + rot @ (start[:3, 3]-center)
                targets.append(target)
            arc_closure = None if arc_grip is None or abs(arc_grip-self.command) <= .02 else 1-arc_grip
            arc_targets = [t.copy() for t in targets]
            if arc_closure is not None and arc_closure >= .5 and self.pad_advance_m > 0. and arc_targets:
                arc_targets[0][:3, 3] = arc_targets[0][:3, 3] - self.pad_advance_m * arc_targets[0][:3, 0]
            # Validate the entire arc before starting its first segment/grip.
            def _validate_arc():
                initial = self.snapshot['base_T_ee']
                floor = self.controller.table_guard.minimum_ee_z if self.controller.table_guard.enabled else None
                seg_cost = 0
                for target in targets:
                    checked = target.copy()
                    path = TCPPath(initial, checked, self.flange_tcp, self.snapshot['F_T_EE'], arc_speed,
                                   minimum_ee_z=floor,
                                   guard_flange_ee=self.controller.table_guard.reference_f_t_ee if floor is not None else self.snapshot['F_T_EE'])
                    seg_cost += math.ceil(path.duration*15)
                    initial = checked @ np.linalg.inv(self.flange_tcp) @ self.snapshot['F_T_EE']
                rep = self.ik_preflight.check(self.snapshot['q'], self.proprio['tcp'], arc_targets)
                return seg_cost, rep
            if dry_run:
                try:
                    _, ik_report = _validate_arc()
                except TCPPathRejected as exc:
                    self.log({'kind': 'franka_ik_preflight', 'op': 'arc', 'dry_run': True, 'ok': False, 'reason': str(exc)})
                    return self._dry_reply(ok=False, why=str(exc), end=targets[-1])
                self.log({'kind': 'franka_ik_preflight', 'op': 'arc', 'dry_run': True, 'ok': True, **ik_report})
                why = (f"IK preflight OK (min_sigma={ik_report.get('min_sigma')}, "
                       f"min_joint_margin={ik_report.get('min_joint_margin_deg')} deg)")
                return self._dry_reply(ok=True, why=why, end=targets[-1])
            try:
                cost, ik_report = _validate_arc()
                self.log({'kind': 'franka_ik_preflight', 'op': 'arc', 'ok': True, **ik_report})
            except TCPPathRejected as exc:
                self.log({'kind': 'franka_ik_preflight', 'op': 'arc', 'ok': False, 'reason': str(exc)})
                raise
            if self.step+cost > self.step_limit:
                raise MotionDisabled('Arc exceeds remaining action budget')
            for i, target in enumerate(targets):
                try:
                    out = self.goto(target, grip=args.get('grip') if i == 0 else None, speed=arc_speed)
                except BaseException:
                    if i > 0:
                        self.failure = 'Physical motion preceded an interrupted arc; remaining motion cancelled'
                    raise
            out['result'].update(end=target, steps=self.step-before)
            return out
        raise Refused(f'Unknown native operation {op}')


class RoboLabRealHost(ArmHost):
    backend_type = RealBackend
    public = CALLS
    cams = ('over_shoulder', 'wrist')
    aliases = {'head': 'over_shoulder', 'front': 'over_shoulder', 'agentview': 'over_shoulder', 'hand': 'wrist'}
    finger_stroke_m, step_s = GAP_M, 1/15

    def __init__(self, controller, cameras, instruction, *, step_limit=2000, attach=lambda *a: None,
                 log=lambda e: None, record_state=lambda e: None, sam3_url=''):
        self.controller, self.cameras, self.record_state = controller, cameras, record_state
        self.backend = self.backend_type(controller, cameras, instruction, step_limit, log)
        cameras.refresh(self.cams)
        scene = DepthScene(sam3_url, cams=list(self.cams), check_cam=cameras.name, log=log) if sam3_url else None
        opened = dict(facts=self.backend.facts, start=self.backend.proprio, level=1-2*self.backend.command)
        super().__init__(self.backend, opened, scene=scene, attach=attach, log=log)
        self.camera_names = list(self.cams)
        if self.backend.command <= .02:
            self.holding = self._width() > HOLD_MIN_M
            self.held_width = self.grasp_width = self._width() if self.holding else None

    @property
    def step(self):
        return self.backend.step

    @property
    def over(self):
        return self.backend.over

    def dispatch(self, name, args, kwargs):
        try:
            if name in MOTIONS or name == 'state':
                self._call('state')
            result = super().dispatch(name, args, kwargs)
            if (name in MOTIONS and not kwargs.get('dry_run')) or name in ('state', 'wait'):
                self._record()
            return result
        except TCPPathRejected as exc:
            if self.backend.failure:
                raise CallFailed('RobotError', self.backend.failure+'; '+str(exc)) from exc
            raise CallFailed('NotExecuted', 'Move NOT executed: '+str(exc)+
                             '; no arm/gripper command sent for this call. Revise the proposed path.') from exc
        except MotionDisabled as exc:
            raise CallFailed('NotExecuted', str(exc)) from exc
        except (RuntimeError, TimeoutError) as exc:
            raise CallFailed('RobotError', str(exc)) from exc
        except ValueError as exc:
            raise CallFailed('ValueError', str(exc)) from exc

    def _goto(self, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None, speed=None, dry_run=False):
        v = speed_of(speed)
        if any(a is not None for a in (pitch, yaw, roll)):
            return super()._goto(xyz, by=by, pitch=pitch, yaw=yaw, roll=roll, grip=grip, speed=speed, dry_run=dry_run)
        # Keep the exact last requested matrix (initially the measured matrix).
        # Display angles fold yaw/roll near vertical and are not lossless commands.
        tcp = self._tcp().copy()
        p = tcp[:3, 3].copy() if xyz is None else point_of(xyz)
        if by is not None:
            p = p + vector_of(by, 'by')
        pose = tcp.copy()
        pose[:3, 3] = p
        pose[:3, :3] = self.backend.asked_rotation.copy()
        opening = None if grip is None else opening_of(grip)
        res = self._call('goto', pose=pose, grip=opening, dry_run=bool(dry_run), speed=v)['result']
        move = self._move(res, p, self.asked, bool(dry_run), rot=pose[:3, :3])
        eff_speed = self.backend._safe_speed(v)
        self.log({'kind':'goto', 'target':p, 'target_rotation':pose[:3, :3],
                  'speed_source':'requested capped by 0.30 m/s controller safety limit' if v is not None else 'operator configuration',
                  'speed':eff_speed, 'grip':opening, 'dry_run':bool(dry_run), 'result':brief(res)})
        if res.get('moved') and opening is not None:
            self._grip_asked(opening, tcp)
        if not res.get('moved') and not dry_run:
            raise CallFailed('NotExecuted', str(move))
        return move

    def _record(self):
        s = self.backend.snapshot
        self.record_state(dict(profile=self.backend.facts['control_profile'], **asdict(super()._state()),
            T_base_tcp=self.proprio['tcp'].tolist(), T_base_ee=s['base_T_ee'].tolist(),
            T_base_flange=s['base_T_flange'].tolist(), F_T_EE=s['F_T_EE'].tolist(),
            T_flange_tcp=self.backend.flange_tcp.tolist(), service=s['service'],
            joints_rad=s['q'].tolist(), joint_velocities_rad_s=s['dq'].tolist(),
            robot_timestamps=s['packet']['robot'].get('timestamps', {}),
            gripper_object_detected=s['gripper'].get('object_detected'),
            gripper_raw=s['gripper']['raw'], read_only=not self.controller.allow_motion,
            tcp_calibrated=False, width_calibrated=False, pad_advance_calibrated=False,
            closure_compensation=bool(self.backend.pad_advance_m > 0.)))

    def state(self):
        self._call('state')
        self._slipped(False)
        self._record()
        return super()._state()

    def _state(self):
        self._slipped(False)
        return super()._state()

    def task(self):
        return dict(self.facts, read_only=not self.controller.allow_motion, table_guard=self.controller.table_guard.describe())

    def views(self, cams=None):
        return self.cameras.cached(list(self.cams) if cams is None else cams)

    def _look(self, cams='all', **kwargs):
        names = list(self.cams) if cams in ('all', None) else [cams] if isinstance(cams, str) else list(cams)
        self.cameras.refresh(names, step=self.step)
        return super()._look(cams, **kwargs)

    def _image(self, cam):
        self.cameras.refresh([self.check_cam(cam)], step=self.step)
        return super()._image(cam)

    def _move(self, res, target, angles, dry_run, rot=None):
        effective = res.get('effective_target', target)
        result = super()._move(res, effective, angles, dry_run, rot)
        # For compliant impedance contact stops, surface a clear recoverable note;
        # otherwise do not fabricate an obstacle diagnosis.
        result.notes = [n for n in result.notes if n != PRESSING]
        if res.get('blocked') and getattr(self.controller, 'control_profile', None) in ('cartesian_impedance', 'cartesian_impedance_stiff'):
            result.notes.append('Compliant Cartesian impedance stopped on physical contact; lift or adjust before continuing.')
        return result

    def _grip_asked(self, opening, start):
        if opening == self.grip_goal and opening == 0. and self.holding:
            return  # repeated close must preserve existing hold/slip history
        super()._grip_asked(opening, start)
        if opening == 0.:
            self.holding = self._width() > HOLD_MIN_M
            self.held_width = self.grasp_width = self._width() if self.holding else None
            if self.scene is not None and self.holding:
                self.scene.grasped(self._tcp())

    def _gripper(self, opening):
        if opening_of(opening) == 0. and self.grip_goal == 0. and self.holding:
            res = self._call('gripper', opening=0.)['result']
            notes = self._slipped()
            result = R.Grip(opening=0., width_m=round(self._width(), 4), holding=self.holding,
                            goal=0., steps=res['steps'], steps_left=self._left(), notes=notes)
        else:
            result = super()._gripper(opening)
        result.notes.append('width_m uses the nominal 85 mm raw-register model; not physically calibrated')
        return result
