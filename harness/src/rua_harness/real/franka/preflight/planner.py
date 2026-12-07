"""Plan a whole action before any arm/gripper command; reject conservatively."""
import math
import time
import numpy as np
from scipy.spatial.transform import Rotation

from ..tcp_path import TCPPathRejected, rigid
from . import VERSION
from .model import FR3Model, KDLContinuousIK
from .spline import JointSpline, bernstein_bounds, VELOCITY, ACCELERATION, JERK, MAX_DURATION


class PathRejected(TCPPathRejected):
    """Request-specific preflight refusal. Never raised by physical execution."""
    def __init__(self, code, reason, *, leg=None, fraction=None):
        self.code, self.leg, self.fraction = code, leg, fraction
        location = '' if leg is None else f' at leg {leg+1}'
        if fraction is not None: location += f', path {fraction:.0%}'
        super().__init__(f'{code}{location}: {reason}')


def pose_error(a, b):
    return (float(np.linalg.norm(a[:3, 3]-b[:3, 3])),
            float((Rotation.from_matrix(a[:3, :3])*Rotation.from_matrix(b[:3, :3]).inv()).magnitude()))


class Planner:
    def __init__(self, tool, *, guard=None, check_cancel=lambda: None, solver=None):
        self.model = FR3Model(rigid(tool), guard=guard)
        self.ik = solver or KDLContinuousIK(self.model)
        self.check_cancel = check_cancel
        self.started = None

    def tick(self):
        self.check_cancel()
        if self.started is not None and time.monotonic()-self.started > 30.:
            raise PathRejected('PlanningBudget', 'Could not finish checking within 30 s; use a shorter move.')

    def check_start(self, q):
        if np.any(q < self.model.low) or np.any(q > self.model.high):
            raise RuntimeError('Current joints outside planning bounds; operator inspection required')
        gap, label = self.model.minimum_clearance(q)
        if gap <= 0:
            raise RuntimeError(f'Current configuration violates offline geometry ({label}, clearance={gap:.4f} m); inspect model/start state')

    def cartesian_speed_bound(self, curve):
        """Bound TCP and configured reference-point speed, including sample gaps.

        Serial-chain acceleration norm <= sum(L_i*|qdd_i|) +
        2*sum(L_i*|qd_i|)*sum(|qd_i|). This bounds speed variation between
        evaluations. Sampling tolerance scales with total duration, so server
        revalidation of the time-scaled curve uses the same relative grid.
        """
        largest = 0.
        offset = np.zeros(3)
        g = self.model.guard
        if g is not None and g.enabled:
            offset = (np.linalg.inv(self.model.tool) @ g.reference_f_t_ee)[:3, 3]
        for i, (a, b) in enumerate(zip(curve.times[:-1], curve.times[1:])):
            lo, hi = bernstein_bounds(curve.coefficients[i], 1)
            velocity = np.maximum(np.abs(lo), np.abs(hi))/(b-a)
            lo, hi = bernstein_bounds(curve.coefficients[i], 2)
            acceleration = np.maximum(np.abs(lo), np.abs(hi))/(b-a)**2
            bound = float(self.model.speed_levers@acceleration +
                          2*(self.model.speed_levers@velocity)*np.sum(velocity))
            n = max(1, math.ceil((b-a)/(.005*curve.duration)),
                    math.ceil(bound*(b-a)/(2*(.02/curve.duration))))
            if n > 20000: raise PathRejected('PlanningBudget', 'Cannot bound Cartesian speed efficiently; shorten the move.')
            peak = 0.
            for t in np.linspace(a, b, n+1):
                self.tick()
                q, dq = curve.sample(t), curve.sample(t, 1)
                twist = self.model.jacobian(q)@dq
                v_reference = twist[:3]+np.cross(twist[3:], self.model.fk(q)[:3, :3]@offset)
                peak = max(peak, float(np.linalg.norm(twist[:3])), float(np.linalg.norm(v_reference)))
            largest = max(largest, peak+bound*(b-a)/(2*n))
        return largest

    def check_curve(self, curve):
        """Lipschitz capsule-distance/height bounds cover between sample points.

        At a midpoint, each capsule endpoint travels <= L*sum|dq|*dt/2.
        A pair distance changes by at most twice that amount. If this cannot
        certify positive clearance, subdivide; never accept on samples alone.
        """
        minimum = math.inf
        evaluations = 0
        # Find definite violations before attempting to certify tiny positive
        # clearances in an earlier interval.
        for t in np.r_[curve.times, (curve.times[:-1]+curve.times[1:])/2]:
            self.tick()
            gap, label = self.model.minimum_clearance(curve.sample(t))
            minimum = min(minimum, gap)
            evaluations += 1
            if gap <= 0:
                raise PathRejected('Collision' if label not in ('height_floor', 'tcp_table') else 'HeightFloor',
                                   label+'; change the path.', fraction=t/curve.duration)
        for i, (a, b) in enumerate(zip(curve.times[:-1], curve.times[1:])):
            lo, hi = bernstein_bounds(curve.coefficients[i], 1)
            slope = float(np.sum(np.maximum(np.abs(lo), np.abs(hi)))/(b-a))
            stack = [(a, b, 0)]
            while stack:
                self.tick()
                left, right, depth = stack.pop()
                q = curve.sample((left+right)/2)
                gap, label = self.model.minimum_clearance(q)
                evaluations += 1
                minimum = min(minimum, gap)
                if gap <= 0:
                    raise PathRejected('Collision' if label not in ('height_floor', 'tcp_table') else 'HeightFloor',
                                       f'{label}; change approach/height/orientation.', fraction=(left+right)/(2*curve.duration))
                movement = self.model.point_lever_bound*slope*(right-left)
                if gap > movement+1e-9:
                    continue
                if depth >= 16 or evaluations > 50000:
                    raise PathRejected('ClearanceUncertain', 'Cannot certify clearance between trajectory points; choose a wider-clearance path.')
                mid = (left+right)/2
                stack.extend([(left, mid, depth+1), (mid, right, depth+1)])
        for t in (0., curve.duration):
            gap, label = self.model.minimum_clearance(curve.sample(t))
            if gap <= 0: raise PathRejected('Collision', label)
        return dict(minimum_sampled_clearance_m=minimum, clearance_evaluations=evaluations,
                    between_samples='Lipschitz capsule-distance / height bound with adaptive subdivision')

    def plan(self, q0, targets, *, speed=.05, closure=None):
        self.started = time.monotonic()
        q = np.asarray(q0, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all(): raise ValueError('Expected seven finite start joints')
        if isinstance(speed, bool) or not .01 <= float(speed) <= .25: raise ValueError('Invalid operator speed')
        if closure is not None and (isinstance(closure, bool) or float(closure) not in (0., 1.)):
            raise ValueError('Only binary gripper targets are supported')
        if not 1 <= len(targets) <= 200: raise PathRejected('PathSize', 'Use 1..200 path legs.')
        targets = [rigid(t).copy() for t in targets]
        self.check_start(q)
        all_times, all_coefficients, legs, diagnostics = [0.], [], [], []
        start_q = q.copy()
        for leg, target in enumerate(targets):
            self.tick()
            origin = self.model.fk(q)
            delta = target[:3, 3]-origin[:3, 3]
            rotvec = (Rotation.from_matrix(target[:3, :3])*Rotation.from_matrix(origin[:3, :3]).inv()).as_rotvec()
            reach_bound = sum(np.linalg.norm(t[:3, 3]) for t in self.model.origins)+np.linalg.norm(self.model.tool[:3, 3])
            if np.linalg.norm(target[:3, 3]) > reach_bound+1e-8:
                raise PathRejected('OutOfReach', 'Target exceeds the arm geometric reach bound; move it closer.', leg=leg)
            n = max(8, math.ceil(1.875*np.linalg.norm(delta)/.004), math.ceil(1.875*np.linalg.norm(rotvec)/.015))
            if n > 600: raise PathRejected('PathSize', 'Move is too large; choose a closer waypoint.', leg=leg)
            samples = [q.copy()]
            for k in range(1, n+1):
                self.tick()
                u = k/n
                fraction = 10*u**3-15*u**4+6*u**5
                goal = origin.copy()
                goal[:3, 3] += delta*fraction
                goal[:3, :3] = Rotation.from_rotvec(rotvec*fraction).as_matrix() @ origin[:3, :3]
                candidate, code = self.ik.solve(goal, q)
                pos, angle = pose_error(self.model.fk(candidate), goal) if np.isfinite(candidate).all() else (math.inf, math.inf)
                if code != 0 or pos > 1e-5 or angle > 1e-4:
                    raise PathRejected('IKNoContinuousSolution',
                        'No sufficiently accurate solution found from the previous configuration; try an intermediate pose or change orientation.', leg=leg, fraction=fraction)
                if np.any(candidate < self.model.low) or np.any(candidate > self.model.high):
                    raise PathRejected('JointLimit', 'IK solution exceeds joint bounds; change orientation or approach.', leg=leg, fraction=fraction)
                if np.max(np.abs(candidate-q)) > .08:
                    raise PathRejected('JointJump', 'IK changes configuration too quickly; use another approach.', leg=leg, fraction=fraction)
                jac = self.model.jacobian(candidate).copy()
                jac[3:] *= .1
                if np.linalg.svd(jac, compute_uv=False)[-1] < 1e-4:
                    raise PathRejected('NearSingularity', 'Path approaches a singular configuration; change orientation or use a different waypoint.', leg=leg, fraction=fraction)
                gap, label = self.model.minimum_clearance(candidate)
                if gap <= 0:
                    raise PathRejected('Collision' if label not in ('height_floor', 'tcp_table') else 'HeightFloor', label+'; change the path.', leg=leg, fraction=fraction)
                q = candidate
                samples.append(q.copy())
            curve = JointSpline.through(samples, 1.)
            peaks = curve.peaks()
            cartesian_speed_bound = self.cartesian_speed_bound(curve)
            # Conservative geometric upper bound on TCP/old EE speed; this may
            # slow the path, never speed it up beyond the operator maximum.
            duration = 1.02*max(.25, float(np.max(peaks[0])/VELOCITY),
                math.sqrt(float(np.max(peaks[1])/ACCELERATION)),
                float(np.max(peaks[2])/JERK)**(1/3),
                cartesian_speed_bound/speed,
                float(np.sum(peaks[0]))/.9)
            if all_times[-1]+duration > MAX_DURATION:
                raise PathRejected('Duration', 'Checked path would exceed 120 s; use a shorter move.', leg=leg)
            curve = JointSpline(curve.times*duration, curve.coefficients)
            try: curve.validate(self.model.low, self.model.high)
            except ValueError as exc: raise PathRejected('JointTrajectory', str(exc), leg=leg) from exc
            diagnostics.append(dict(self.check_curve(curve), cartesian_speed_bound_m_s=cartesian_speed_bound/duration))
            # Dense FK check that joint interpolation remains near the requested
            # Cartesian segment; collision certification above is independent.
            for t in np.linspace(0., curve.duration, n*4+1):
                self.tick()
                pose = self.model.fk(curve.sample(t))
                rv = (Rotation.from_matrix(pose[:3, :3])*Rotation.from_matrix(origin[:3, :3]).inv()).as_rotvec()
                denominator = delta@delta+.01*(rotvec@rotvec)
                fraction = float(np.clip(((pose[:3, 3]-origin[:3, 3])@delta+.01*(rv@rotvec))/denominator, 0., 1.)) if denominator > 1e-18 else 0.
                desired = origin.copy()
                desired[:3, 3] += delta*fraction
                desired[:3, :3] = Rotation.from_rotvec(rotvec*fraction).as_matrix() @ origin[:3, :3]
                dp, dr = pose_error(pose, desired)
                if dp > .002 or dr > .01:
                    raise PathRejected('PathDeviation', 'Interpolated joints deviate from the requested TCP segment; shorten the move.', leg=leg)
            offset = all_times[-1]
            all_times.extend((curve.times[1:]+offset).tolist())
            all_coefficients.extend(curve.coefficients.tolist())
            legs.append(dict(end_time_seconds=all_times[-1], target=target.tolist(), ik_waypoints=n+1))
        full = JointSpline(all_times, all_coefficients)
        full.validate(self.model.low, self.model.high)
        return dict(version=VERSION, **full.packet(), start_q=start_q.tolist(),
                    final_tcp=targets[-1].tolist(), flange_tcp=self.model.tool.tolist(),
                    closure=closure, speed=float(speed), legs=legs,
                    diagnostics=diagnostics, duration_seconds=full.duration,
                    planning_seconds=time.monotonic()-self.started,
                    bounds=dict(velocity_rad_s=VELOCITY, acceleration_rad_s2=ACCELERATION, jerk_rad_s3=JERK),
                    collision_scope='published arm capsules/SRDF; configured height and tool sphere; no scene/held-object model')
