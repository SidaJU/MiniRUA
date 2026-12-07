"""VLM-facing v10 adapter. All request checks precede the execution boundary."""
import math
import numpy as np
from scipy.spatial.transform import Rotation

from ..robolab import RealBackend, RoboLabRealHost
from ..robolab_controller import RoboLabController
from ..controller import MotionDisabled
from ..tcp_path import rigid, reduced_waypoint_count
from . import VERSION
from .planner import Planner, PathRejected, pose_error


class CheckedJointController(RoboLabController):
    def __init__(self, endpoint, *, planner_factory=Planner, **kwargs):
        # Server revalidates geometry; allow a bounded CPU planning request to
        # finish without changing the existing controller's RPC timeout.
        if kwargs.get('rpc') is None:
            import zerorpc
            rpc = zerorpc.Client(heartbeat=20, timeout=45)
            rpc.connect(endpoint)
            kwargs['rpc'] = rpc
        super().__init__(endpoint, **kwargs)
        self.planner_factory = planner_factory
        self.guard_config = dict(kwargs.get('table_guard') or {})
        if self.allow_motion and (not self.table_guard.enabled or self.table_guard.reference_f_t_ee is None):
            raise MotionDisabled('v10 requires the configured table plane and explicit reference frame')

    def plan_action(self, targets, flange_tcp, *, closure=None):
        s = self.snapshot(idle=True)
        if s['service'].get('checked_joint_path_version') != VERSION:
            raise RuntimeError('NUC does not support v10 checked JointPositions; no Cartesian fallback')
        state = s['packet']['robot']['state']
        if not all(k in state for k in ('desired_joint_positions', 'desired_joint_velocities', 'desired_joint_accelerations')):
            raise RuntimeError('v10 requires desired joint state feedback')
        q0 = np.asarray(state['desired_joint_positions'], dtype=float)
        if (q0.shape != (7,) or not np.isfinite(q0).all() or np.max(np.abs(q0-s['q'])) > .003
                or np.max(np.abs(state['desired_joint_velocities'])) >= 1e-4
                or np.max(np.abs(state['desired_joint_accelerations'])) >= 1e-3):
            raise RuntimeError('Robot desired joint state is not stationary for planning')
        if closure is not None:
            self.check_gripper(s['gripper'])
            if not s['service'].get('gripper_motion_allowed'): raise MotionDisabled('Gripper motion disabled')
        planner = self.planner_factory(flange_tcp, guard=self.table_guard,
            check_cancel=lambda: self.stop_request.check() if self.stop_request is not None else None)
        dp, dr = pose_error(planner.model.fk(s['q']), s['base_T_ee'])
        if dp > .0005 or dr > .003: raise RuntimeError('Offline FR3 model disagrees with the live TCP frame')
        packet = planner.plan(q0, targets, speed=self.motion_speed_m_s, closure=closure)
        try:
            preview = self.call('preview_checked_joint_path', packet, self.guard_config)
        except Exception as exc:
            if type(exc).__module__.startswith('zerorpc.') and getattr(exc, 'name', None) == 'PathRejected':
                raise PathRejected('NativePreflight', str(exc.msg)) from exc
            raise
        if preview.get('version') != VERSION or not isinstance(preview.get('token'), str):
            raise RuntimeError('Invalid checked trajectory acknowledgement')
        return dict(packet=packet, token=preview['token'], duration_seconds=packet['duration_seconds'],
                    start_q=s['q'].tolist(), start_pose=s['pose'].tolist(), closure=closure,
                    preview=preview, control_backend='libfranka.JointPositions', version=VERSION)

    def execute_action(self, plan):
        if not self.allow_motion: raise MotionDisabled('Read-only session: no execution')
        if plan['packet']['speed'] != self.motion_speed_m_s: raise RuntimeError('Operator speed changed after planning')
        # Any error after entering this method is terminal: submission may be
        # uncertain, even if a remote acknowledgement was never received.
        s = self.snapshot(idle=True)
        if np.max(np.abs(s['q']-plan['start_q'])) > .003: raise RuntimeError('Robot moved since checked preview')
        if not s['service'].get('motion_allowed'): raise RuntimeError('Controller motion permission lost')
        try:
            job = self.call('execute_checked_joint_path', plan['token'])
            if plan['closure'] is not None: self.gripper_in_flight = True
            deadline = self.clock()+max(plan['duration_seconds']+2., 12.)+5.
            while job['status'] == 'running':
                if self.clock() > deadline: raise TimeoutError('Checked trajectory execution timed out; no retry')
                self.sleep(.05)
                job = self.call('get_action_chunk_status', self.owned_job_id)
            report = self.call('get_action_chunk_report', self.owned_job_id)
            self.log({'kind': 'franka_execution', 'profile': VERSION, 'report': report})
            self.owned_arm = False
            self.owned_job_id = None
            if job['status'] != 'completed' or job.get('stop_confirmed') is not True:
                raise RuntimeError(f"Checked motion {job['status']}: {job.get('error')}; no retry/recovery")
            self.gripper_in_flight = False
            return report
        finally:
            if self.owned_arm or self.arming_uncertain: self.stop_owned_execution()


class CheckedBackend(RealBackend):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.facts.update(control_profile=VERSION,
            limits='Whole-action external IK, joint bounds/continuity, spline velocity/acceleration/jerk and modeled collision checks; official runtime protection retained',
            preflight_feedback='NotExecuted means this call sent no arm/gripper command; modify the path in the next reply.',
            collision_scope='Published arm capsules and existing table guard; a tool sphere is checked only if configured. Scene obstacles and held objects are not modeled')

    def move_targets(self, targets, grip=None):
        if not self.controller.allow_motion: raise MotionDisabled('Read-only session: arm and gripper commands disabled')
        if self.failure: raise MotionDisabled('Previous physical failure; no automatic retry/recovery')
        grip = self.binary(grip)
        before, attempted = self.step, False
        try:
            self.refresh()
            closure = None if grip is None or abs(grip-self.command) <= .02 else 1-grip
            plan = self.controller.plan_action(targets, self.flange_tcp, closure=closure)
            if self.step+math.ceil(plan['duration_seconds']*15) > self.step_limit:
                raise PathRejected('ActionBudget', 'Checked trajectory exceeds the remaining action budget; choose a shorter move.')
            self.log({'kind': 'franka_preview', 'plan': plan, 'dry_run': False, 'profile': VERSION})
            attempted = True
            report = self.controller.execute_action(plan)
            self.step += max(1, math.ceil(report['job'].get('elapsed_seconds', plan['duration_seconds'])*15))
            self.refresh()
            dp, dr = pose_error(self.proprio['tcp'], targets[-1])
            if dp > .003 or dr > .02: raise RuntimeError('Actual TCP outside checked target tolerance')
        except PathRejected:
            if attempted: self.failure = 'Physical submission preceded a failure; no automatic retry/recovery'
            raise
        except BaseException:
            self.failure = 'Physical state, planning infrastructure or execution failed; operator inspection required'
            raise
        finally:
            self.cameras.invalidate()
        self.asked_rotation = targets[-1][:3, :3].copy()
        return self.reply(dict(moved=True, reached=True, blocked=False, steps=self.step-before,
            err_m=dp, err_deg=math.degrees(dr), reach={'ok': True, 'why': 'Prechecked JointPositions trajectory completed'},
            effective_target=targets[-1][:3, 3].tolist(), compensation_m=0., speed_cap_m_s=self.controller.motion_speed_m_s))

    def goto(self, pose, grip=None, dry_run=False, speed=None):
        if dry_run: raise PathRejected('Unsupported', 'Use the operator offline checker; model dry_run is not exposed.')
        return self.move_targets([rigid(pose).copy()], grip)

    def call(self, op, **args):
        if op != 'arc': return super().call(op, **args)
        if args.get('dry_run'): raise PathRejected('Unsupported', 'Model dry_run is not exposed.')
        self.refresh()
        start = self.proprio['tcp'].copy()
        center, axis = np.asarray(args['center']), np.asarray(args['axis'])
        if not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-12: raise ValueError('Invalid arc axis')
        axis = axis/np.linalg.norm(axis)
        angle = float(args['angle'])
        n = reduced_waypoint_count(np.linalg.norm(start[:3, 3]-center)*abs(angle), angle, arc=True)
        if n > 200: raise PathRejected('PathSize', 'Arc requires too many waypoints.')
        targets = []
        for i in range(1, n+1):
            rot = Rotation.from_rotvec(axis*angle*i/n).as_matrix()
            target = start.copy()
            target[:3, :3] = rot@start[:3, :3]
            target[:3, 3] = center+rot@(start[:3, 3]-center)
            targets.append(target)
        out = self.move_targets(targets, args.get('grip'))
        out['result']['end'] = targets[-1]
        return out


class CheckedJointHost(RoboLabRealHost):
    backend_type = CheckedBackend
