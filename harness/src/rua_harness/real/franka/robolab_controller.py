"""Client for NUC TCP paths; retains native ownership, limits and stop handling."""
import numpy as np
from scipy.spatial.transform import Rotation

from .controller import DroidController, MotionDisabled
from .tcp_path import TCPPath, TCPPathRejected, VERSION
from .tcp import nominal_flange_tcp
from ...runtime.timing import timed_method


MIN_SPEED_M_S = .01
MAX_SPEED_M_S = .30  # Hard physical FR3 translation safety ceiling (30 cm/s)


class RoboLabController(DroidController):
    def __init__(self, *args, motion_speed_m_s=.05, control_profile='official_cartesian', **kwargs):
        super().__init__(*args, **kwargs)
        if control_profile not in ('official_cartesian', 'cartesian_impedance', 'cartesian_impedance_stiff'):
            raise ValueError(f'Unknown RoboLab FR3 control profile: {control_profile}')
        self.control_profile = control_profile
        if (isinstance(motion_speed_m_s, bool) or not np.isfinite(float(motion_speed_m_s))
                or not MIN_SPEED_M_S <= float(motion_speed_m_s) <= MAX_SPEED_M_S):
            raise ValueError(f'Operator motion_speed_m_s must be within {MIN_SPEED_M_S}.. {MAX_SPEED_M_S} m/s')
        self.motion_speed_m_s = float(motion_speed_m_s)
        self.table_guard.control_f_t_ee = nominal_flange_tcp()
        if self.table_guard.enabled and self.table_guard.reference_f_t_ee is None:
            raise ValueError('Official TCP requires an explicit table_guard.reference_F_T_EE')

    def snapshot(self, *, idle=False):
        s = super().snapshot(idle=idle)
        if self.allow_motion and not np.allclose(s['F_T_EE'], nominal_flange_tcp(), atol=1e-7, rtol=0):
            raise MotionDisabled('Official TCP is not configured. Run bash scripts/franka_tcp_frame.sh --apply before motion.')
        return s

    def clamp_speed(self, speed):
        """Enforce physical FR3 speed protection: always within [0.01, min(operator_cap, 0.30)] m/s."""
        cap = min(self.motion_speed_m_s, MAX_SPEED_M_S)
        if speed is None:
            return cap
        if isinstance(speed, bool) or not np.isfinite(float(speed)) or float(speed) <= 0.:
            raise ValueError('Motion speed must be a finite positive number (m/s)')
        return min(max(float(speed), MIN_SPEED_M_S), cap)

    @timed_method('control_preview')
    def plan_tcp(self, target, flange_tcp, *, speed=None, closure=None):
        speed = self.clamp_speed(speed)
        s = self.snapshot(idle=True)
        if not np.allclose(s['F_T_EE'], flange_tcp, atol=1e-7, rtol=0):
            raise MotionDisabled('Official TCP frame must match F_T_EE; no external compensation fallback')
        guard = self.table_guard
        # Also enforce the configured reference tool transform.
        guard.check(s['pose'], s['pose'], f_t_ee=s['F_T_EE'])
        if closure is not None:
            self.check_gripper(s['gripper'])
            if not s['service'].get('gripper_motion_allowed'):
                raise MotionDisabled('Controller deployment does not allow gripper motion')
        floor = guard.minimum_ee_z if guard.enabled else None
        reference = guard.reference_f_t_ee if guard.enabled else s['F_T_EE']
        path = TCPPath(s['base_T_ee'], target, flange_tcp, s['F_T_EE'], speed, closure, floor, reference)
        args = [np.asarray(target).tolist(), np.asarray(flange_tcp).tolist(),
                s['F_T_EE'].tolist(), speed, closure, floor, reference.tolist()]
        try:
            preview = self.call('preview_tcp_path', *args)
        except Exception as exc:
            # Only this read-only RPC and these request-specific rejections are
            # recoverable. Never classify transport, stale-state, tool, current
            # joint-bound or execution errors from their traceback text.
            remote_value_error = (type(exc).__module__.startswith('zerorpc.') and
                                  getattr(exc, 'name', None) in ('ValueError', 'TCPPathRejected'))
            reason = getattr(exc, 'msg', None) if remote_value_error else str(exc)
            if ((isinstance(exc, ValueError) or remote_value_error)
                    and reason in TCPPathRejected.REASONS):
                raise TCPPathRejected(reason) from exc
            raise
        if preview.get('tcp_path_version') != VERSION:
            raise RuntimeError('NUC TCP path version is incompatible')
        # Native preview includes joint-aware timing using the live Jacobian.
        # Use that duration for budgets/timeouts, not the Cartesian-only estimate.
        return dict(preview, preview=preview, rpc_args=args,
                    start_pose=s['pose'].tolist(), start_q=s['q'].tolist(),
                    table_guard=guard.describe(), closure=closure)

    @timed_method('arm_execution')
    def execute_tcp(self, plan):
        if not self.allow_motion:
            raise MotionDisabled('Read-only session: arm and gripper commands are disabled')
        cap = min(self.motion_speed_m_s, MAX_SPEED_M_S)
        if not MIN_SPEED_M_S <= float(plan['rpc_args'][3]) <= cap + 1e-9:
            raise ValueError(f'Plan speed exceeds physical FR3 safety cap ({cap:.2f} m/s)')
        s = self.snapshot(idle=True)
        turn = (Rotation.from_euler('xyz', s['pose'][3:]) *
                Rotation.from_euler('xyz', plan['start_pose'][3:]).inv()).magnitude()
        is_imp = self.control_profile in ('cartesian_impedance', 'cartesian_impedance_stiff')
        pos_tol = (.002 if self.control_profile == 'cartesian_impedance_stiff' else .003) if is_imp else .0005
        rot_tol = .02 if is_imp else .003
        q_tol = .01 if is_imp else .003
        if (np.max(np.abs(s['q']-plan['start_q'])) > q_tol
                or np.linalg.norm(s['pose'][:3]-np.asarray(plan['start_pose'])[:3]) > pos_tol
                or turn > rot_tol or not np.allclose(s['F_T_EE'], plan['F_T_EE'], atol=1e-7)):
            raise RuntimeError('Robot pose/tool changed after preview; no motion submitted')
        if not s['service'].get('motion_allowed'):
            raise MotionDisabled('Controller deployment does not allow arm motion')
        if plan['closure'] is not None:
            self.check_gripper(s['gripper'])
            if not s['service'].get('gripper_motion_allowed'):
                raise MotionDisabled('Controller deployment does not allow gripper motion')
        try:
            self.call('arm_control', self.control_profile)
            if plan['closure'] is not None:
                self.gripper_in_flight = True
            job = self.call('execute_tcp_path', *plan['rpc_args'])
            job_id = self.owned_job_id
            deadline = self.clock() + plan['completion_deadline_seconds'] + 5
            while job['status'] == 'running':
                if self.clock() > deadline:
                    raise TimeoutError('TCP execution timed out; no retry')
                self.sleep(.05)
                job = self.call('get_action_chunk_status', job_id)
            self.owned_arm = False
            self.owned_job_id = None
            report = self.call('get_action_chunk_report', job_id)
            self.log({'kind': 'franka_execution', 'profile': VERSION, 'report': report})
            if job['status'] != 'completed':
                raise RuntimeError(f"TCP motion {job['status']}: {job.get('error')}; no retry")
            if plan['closure'] is not None:
                self.gripper_in_flight = False
            return report
        finally:
            if self.owned_arm or self.arming_uncertain:
                self.stop_owned_execution()
