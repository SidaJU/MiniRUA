"""Hardware-free TCP interpolation, also installed on the NUC beside FR3Robot.

Interpolate in TCP space. The official v9 execution path requires EE=TCP and
commands TCP directly. Generic conversion remains here for legacy geometry
diagnostics; the v9 client/server/native arming refuse that execution fallback.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation

VERSION = 'robolab_tcp_v9_official_tcp_frame'
TRANSLATION_SPEED_CAP = .300
ROTATION_SPEED_CAP = 1.200
TRANSLATION_ACCEL_CAP = .500
ROTATION_ACCEL_CAP = 1.400
TCP_JOINT_PLANNING_SPEED_CAP = .900
TCP_JOINT_SPEED_CAP = 1.400
WAYPOINT_REDUCTION = 3


class TCPPathRejected(ValueError):
    """A proposed path fails geometric/timing validation; no execution implied.

    The caller must still track whether an earlier leg has already moved.
    These messages also identify the older NUC's plain ValueError responses.
    """
    REASONS = (
        'TCP path exceeds 15 seconds; split into shorter TCP segments',
        'TCP path may cross the configured EE height floor; no motion submitted',
    )


def reduced_waypoint_count(distance, angle, *, arc=False):
    """One third of the former planning segments; servo rates are unchanged."""
    previous = max(1, math.ceil(distance/(.01 if arc else .02)),
                   math.ceil(abs(angle)/math.radians(5 if arc else 10)))
    return max(1, math.ceil(previous/WAYPOINT_REDUCTION))


def gripper_target_complete(grip, target):
    """Trust acknowledged Robotiq terminal status, not exact raw endpoint counts.

    The real fully-open stop reports rPR=0, rPO=3, gOBJ=3. Motor quantisation
    must not turn a successfully reached endpoint into an execution timeout.
    Moving, unacknowledged and opening-contact states are not success.
    """
    raw = grip.get('raw', {})
    if not grip.get('available') or not grip.get('ready') or raw.get('fault_code') != 0:
        raise RuntimeError('Gripper feedback unavailable or faulted')
    if raw.get('requested_position') != round(float(target)*255):
        return False
    state = raw.get('object_state')
    if state == 1:
        raise RuntimeError('Gripper opening stopped on contact; no retry')
    if state == 2:
        return float(target) == 1.  # closing contact is a valid completed close
    return state == 3


def rigid(value):
    a = np.asarray(value, dtype=float)
    if (a.shape != (4, 4) or not np.isfinite(a).all()
            or not np.allclose(a[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(a[:3, :3]), 1., atol=1e-6)):
        raise ValueError('Expected a finite rigid 4x4 transform')
    return a


class TCPPath:
    """One straight TCP translation + shortest rotation, smooth at both ends.

    Default motion timing is twice as fast as v4: velocity caps double and
    acceleration caps quadruple. Explicit lower model speed requests still apply.
    Native servo rates, manufacturer limits and fault checks remain active.
    """
    space = 'cartesian_position'
    count = 1
    arm_settle_timeout_seconds = 2.
    gripper_timeout_seconds = 12.

    def __init__(self, initial_ee, target_tcp, flange_tcp, flange_ee, speed=None,
                 closure=None, minimum_ee_z=None, guard_flange_ee=None, *, jacobian=None, joints=None):
        initial_ee, flange_tcp, flange_ee = map(rigid, (initial_ee, flange_tcp, flange_ee))
        self.start = initial_ee @ np.linalg.inv(flange_ee) @ flange_tcp
        self.goal = rigid(target_tcp)
        self.tcp_ee = np.linalg.inv(flange_tcp) @ flange_ee
        self.flange_tcp, self.flange_ee = flange_tcp, flange_ee
        self.direct_tcp = np.allclose(flange_tcp, flange_ee, atol=1e-7, rtol=0)
        if self.direct_tcp:
            self.start = initial_ee.copy()
            self.tcp_ee = np.eye(4)
        # The protection point remains in its original physical tool frame.
        self.guard_flange_ee = flange_ee if guard_flange_ee is None else rigid(guard_flange_ee)
        self.tcp_guard = np.linalg.inv(flange_tcp) @ self.guard_flange_ee
        self.delta = self.goal[:3, 3] - self.start[:3, 3]
        self.rotvec = (Rotation.from_matrix(self.goal[:3, :3]) *
                       Rotation.from_matrix(self.start[:3, :3]).inv()).as_rotvec()
        self.theta = float(np.linalg.norm(self.rotvec))
        self.requested_speed = TRANSLATION_SPEED_CAP if speed is None else float(speed)
        if (not math.isfinite(self.requested_speed)
                or (speed is not None and not .01 <= self.requested_speed <= TRANSLATION_SPEED_CAP)):
            raise ValueError(f'speed must be .01.. {TRANSLATION_SPEED_CAP:.2f} m/s')
        self.speed_cap = min(TRANSLATION_SPEED_CAP, self.requested_speed)
        self.joint_speed_limit = TCP_JOINT_SPEED_CAP
        self.planning_joint_speed_limit = TCP_JOINT_PLANNING_SPEED_CAP
        self.gripper = None
        if closure is not None:
            if isinstance(closure, bool) or float(closure) not in (0., 1.):
                raise ValueError('Only fully open/closed gripper targets are supported')
            self.gripper = [float(closure)]
        self.gripper_times = [0.]  # same native job, concurrently with its first arm reference
        # Preserve the old flange speed/acceleration envelope when the commanded
        # point changes to TCP. This is duration planning, not pose compensation.
        lever = float(np.linalg.norm((np.linalg.inv(flange_tcp) if self.direct_tcp else self.tcp_ee)[:3, 3]))
        length = float(np.linalg.norm(self.delta)) + lever * self.theta
        # Quintic time law: max du=1.875, max |ddu|=10/sqrt(3).
        accel = 10 / math.sqrt(3)
        self.duration = 1.01 * max(.25, 1.875*length/self.speed_cap,
            math.sqrt((accel*length + (1.875*self.theta)**2*lever)/TRANSLATION_ACCEL_CAP),
            1.875*self.theta/ROTATION_SPEED_CAP, math.sqrt(accel*self.theta/ROTATION_ACCEL_CAP))
        self.cartesian_duration = self.duration
        self.initial_jacobian_time_scale = 1.
        # Estimate joint demand before arming, still using v5's .24 planning cap.
        # Increasing the execution guard must not accelerate this estimate.
        # Native checks still cover the actual moving state along a segment.
        # This is a local estimate, not a full-path IK/collision certificate.
        if jacobian is not None:
            jac = np.asarray(jacobian, dtype=float)
            q = np.asarray(joints, dtype=float)
            if jac.shape != (6, 7) or q.shape != (7,) or not np.isfinite(jac).all() or not np.isfinite(q).all():
                raise ValueError('Expected finite 6x7 Jacobian and seven joints')
            damping = .05 if q[3] > -1. else .01
            inverse = jac.T @ np.linalg.solve(jac @ jac.T + damping**2*np.eye(6), np.eye(6))
            lim = self.planning_joint_speed_limit
            # Wrist joints J5-J7 have much smaller inertia; allow brisker wrist rotation than J1-J4.
            joint_caps = np.array([lim, lim, lim, lim, 1.5*lim, 1.5*lim, 1.5*lim])
            peak_ratio = max(np.max(np.abs(inverse @ self.sample(t)[1]) / (.90 * joint_caps))
                             for t in np.linspace(0., self.duration, 65))
            self.initial_jacobian_time_scale = max(1., float(peak_ratio))
            self.duration *= self.initial_jacobian_time_scale
        if self.duration > 15:
            raise TCPPathRejected(TCPPathRejected.REASONS[0])
        self.times = np.array([0., self.duration])
        self.minimum_ee_z = None if minimum_ee_z is None else float(minimum_ee_z)
        if self.minimum_ee_z is not None and not math.isfinite(self.minimum_ee_z):
            raise ValueError('minimum EE height must be finite')
        # A Lipschitz bound covers BETWEEN samples as well as the sampled path.
        grid = np.linspace(0., self.duration, 257)
        heights = [(self.tcp_at(10*(t/self.duration)**3-15*(t/self.duration)**4+6*(t/self.duration)**5)
                    @ self.tcp_guard)[2, 3] for t in grid]
        z_velocity_bound = 1.875/self.duration * (abs(self.delta[2]) +
            np.linalg.norm(self.rotvec[:2])*np.linalg.norm(self.tcp_guard[:3, 3]))
        self.height_lower_bound = float(min(heights) - z_velocity_bound*self.duration/512)
        if self.minimum_ee_z is not None and self.height_lower_bound < self.minimum_ee_z:
            raise TCPPathRejected(TCPPathRejected.REASONS[1])

    def tcp_at(self, fraction):
        u = float(np.clip(fraction, 0., 1.))
        out = np.eye(4)
        out[:3, 3] = self.start[:3, 3] + self.delta*u
        out[:3, :3] = Rotation.from_rotvec(self.rotvec*u).as_matrix() @ self.start[:3, :3]
        return out

    def sample(self, elapsed):
        t = float(np.clip(elapsed/self.duration, 0., 1.))
        u, du = 10*t**3-15*t**4+6*t**5, 30*t*t*(1-t)**2/self.duration
        tcp = self.tcp_at(u)
        ee = tcp @ self.tcp_ee
        omega = self.rotvec*du
        velocity = self.delta*du + np.cross(omega, tcp[:3, :3] @ self.tcp_ee[:3, 3])
        return (np.r_[ee[:3, 3], Rotation.from_matrix(ee[:3, :3]).as_euler('xyz')],
                np.r_[velocity, omega])

    def check_completion_timeout(self, elapsed, arm_reached, gripper_done):
        """Independent deadlines; a slow gripper never extends arm settling."""
        if elapsed > self.duration + self.arm_settle_timeout_seconds and not arm_reached:
            raise RuntimeError('Final arm target not reached within two seconds of path end')
        if (self.gripper is not None and not gripper_done
                and elapsed > self.gripper_times[-1] + self.gripper_timeout_seconds):
            raise RuntimeError('Gripper target not confirmed within 12 seconds of scheduled command; no retry')

    def describe(self):
        return dict(action_space=self.space, count=self.count, duration_seconds=self.duration,
            control_backend='libfranka.CartesianPose', ik_backend='Franka Control internal IK',
            stop_backend='libfranka.Robot.stop', native_sample_rate_hz=1000,
            joint_limit_mode='measured/desired joint speed watchdog; not a pre-IK clamp',
            arm_settle_timeout_seconds=self.arm_settle_timeout_seconds,
            gripper_timeout_seconds=self.gripper_timeout_seconds if self.gripper is not None else None,
            completion_deadline_seconds=self.completion_deadline_seconds,
            joint_speed_limit_rad_s=self.joint_speed_limit, gripper_scheduled=self.gripper is not None,
            planning_joint_speed_limit_rad_s=self.planning_joint_speed_limit,
            gripper_at_start=self.gripper is not None, motion_executed=False,
            tcp_path_version=VERSION,
            command_frame='configured TCP (= official EE)' if self.direct_tcp else 'legacy EE',
            tcp_mapping_backend='Franka setEE' if self.direct_tcp else 'external conversion',
            interpolation='TCP linear + shortest rotation',
            requested_speed_m_s=self.requested_speed, effective_ee_speed_cap_m_s=self.speed_cap,
            angular_speed_cap_rad_s=ROTATION_SPEED_CAP,
            ee_acceleration_cap_m_s2=TRANSLATION_ACCEL_CAP,
            angular_acceleration_cap_rad_s2=ROTATION_ACCEL_CAP,
            cartesian_duration_seconds=self.cartesian_duration,
            initial_jacobian_time_scale=self.initial_jacobian_time_scale,
            minimum_ee_z_lower_bound=self.height_lower_bound,
            T_base_tcp_start=self.start.tolist(), T_base_tcp_target=self.goal.tolist(),
            T_flange_tcp=self.flange_tcp.tolist(), F_T_EE=self.flange_ee.tolist(),
            height_guard_F_T_reference=self.guard_flange_ee.tolist())

    @property
    def completion_deadline_seconds(self):
        # Include confirmed standstill after the native trajectory finishes.
        return max(self.duration+self.arm_settle_timeout_seconds,
                   self.gripper_timeout_seconds if self.gripper is not None else 0.) + 2.
