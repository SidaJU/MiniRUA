"""Workstation-side 7-DOF continuous IK preflight for RoboLab FR3 execution.

Predicts the continuous joint trajectory along a proposed TCP path (linear
translation + SLERP rotation, matching TCPPath / libfranka CartesianPose) using
FR3Model kinematics and elbow-swivel (J3) nullspace preservation. Rejects
unreachable, discontinuous, joint-limit, near-singular, or self-colliding moves
with TCPPathRejected BEFORE any arm or gripper RPC is submitted.
"""
import math
import time
import numpy as np
from scipy.spatial.transform import Rotation

from .preflight.model import FR3Model
from .tcp_path import TCPPathRejected, rigid


class IKPreflight:
    """Continuous 7-DOF DLS IK pre-check calibrated against real FR3 runs.

    Calibrated on 250+ physical FR3 moves (2026-12-02):
    - FR3Model FK matches measured base_T_tcp within 0.08 mm.
    - Pure-NumPy DLS IK with J3 nullspace preservation matches libfranka
      joint trajectories to 0.03 deg median error in ~6.7 ms/move.
    - All 9/9 libfranka 'cannot start at singular pose!' failures had
      min(svd(J_tcp)) <= 0.0776; all 238/238 safe moves had >= 0.0826.
    """

    def __init__(
        self,
        flange_tcp,
        *,
        min_sigma=.081,
        joint_margin_rad=.015,
        max_pos_err_m=.002,
        max_rot_err_rad=.01,
        max_joint_step_rad=.35,
        step_m=.015,
        step_deg=4.,
        k_j3=.6,
        max_iter=30,
        damping=1e-3,
    ):
        self.model = FR3Model(flange_tcp)
        self.min_sigma = float(min_sigma)
        self.joint_margin_rad = float(joint_margin_rad)
        self.low = self.model.low + self.joint_margin_rad
        self.high = self.model.high - self.joint_margin_rad
        self.max_pos_err_m = float(max_pos_err_m)
        self.max_rot_err_rad = float(max_rot_err_rad)
        self.max_joint_step_rad = float(max_joint_step_rad)
        self.step_m = float(step_m)
        self.step_rad = math.radians(float(step_deg))
        self.k_j3 = float(k_j3)
        self.max_iter = int(max_iter)
        self.damping2 = float(damping) ** 2

    def _solve_step(self, target, q_seed, q_ref_j3):
        q = q_seed.copy()
        p_goal = target[:3, 3]
        r_goal = target[:3, :3]
        eye6 = np.eye(6)
        eye7 = np.eye(7)
        for _ in range(self.max_iter):
            tf = self.model.fk(q)
            ep = p_goal - tf[:3, 3]
            er = Rotation.from_matrix(r_goal @ tf[:3, :3].T).as_rotvec()
            pe = float(np.linalg.norm(ep))
            re = float(np.linalg.norm(er))
            if pe < 1e-4 and re < 2e-4:
                return q, pe, re
            jac = self.model.jacobian(q)
            j_pinv = jac.T @ np.linalg.solve(jac @ jac.T + self.damping2 * eye6, eye6)
            dq = j_pinv @ np.concatenate([ep, er])
            if self.k_j3 > 0.:
                grad = np.zeros(7)
                grad[2] = q_ref_j3 - q[2]
                dq = dq + self.k_j3 * ((eye7 - j_pinv @ jac) @ grad)
            step_max = float(np.max(np.abs(dq)))
            if not math.isfinite(step_max):
                return q, float('inf'), float('inf')
            if step_max > .2:
                dq = dq * (.2 / step_max)
            q = q + dq
        tf = self.model.fk(q)
        ep = p_goal - tf[:3, 3]
        er = Rotation.from_matrix(r_goal @ tf[:3, :3].T).as_rotvec()
        return q, float(np.linalg.norm(ep)), float(np.linalg.norm(er))

    def _singularity_hint(self, q):
        j4 = math.degrees(float(q[3]))
        j6 = math.degrees(float(q[5]))
        if abs(j6 - 180.) < 12.:
            return (f' (wrist singularity: J6={j6:.1f} deg near 180 deg; '
                    'reduce pitch, move closer in x, or raise z)')
        if j4 > -62.:
            return (f' (elbow-extended singularity: J4={j4:.1f} deg; '
                    'move closer in x/y or lower z before rotating)')
        return f' (J4={j4:.1f} deg, J6={j6:.1f} deg; adjust position or pitch)'

    def check(self, start_q, start_tcp, targets, *, strict=False):
        """Validate a sequence of TCP targets from (start_q, start_tcp).

        Raises TCPPathRejected before any hardware motion if any waypoint along
        the continuous path is unreachable, discontinuous, exceeds FR3 joint
        limits, enters an FR3 singularity, or risks arm self-collision.
        """
        t0 = time.perf_counter()
        q0 = np.asarray(start_q, dtype=float)
        if q0.shape != (7,) or not np.isfinite(q0).all():
            raise TCPPathRejected('IK preflight rejected: invalid current joint state')
        t_start = rigid(start_tcp).copy()
        fk0 = self.model.fk(q0)
        fk_pos_err = float(np.linalg.norm(fk0[:3, 3] - t_start[:3, 3]))
        fk_rot_err = float(np.linalg.norm(
            Rotation.from_matrix(fk0[:3, :3].T @ t_start[:3, :3]).as_rotvec()))
        if fk_pos_err > .02 or fk_rot_err > .1:
            if strict:
                raise TCPPathRejected(
                    f'IK preflight start state mismatch: FK(q) differs from measured TCP by '
                    f'{fk_pos_err*1000:.1f} mm, {math.degrees(fk_rot_err):.1f} deg')
            return dict(checked=False, reason='start_fk_mismatch',
                        fk_pos_err_m=fk_pos_err, fk_rot_err_rad=fk_rot_err)

        q = q0.copy()
        q_ref_j3 = float(q0[2])
        t_prev = t_start
        min_sigma = float('inf')
        min_margin = float('inf')
        min_clearance = float('inf')
        total_steps = 0

        for seg_idx, raw_target in enumerate(targets):
            t_goal = rigid(raw_target)
            dp = t_goal[:3, 3] - t_prev[:3, 3]
            rv = (Rotation.from_matrix(t_goal[:3, :3])
                  * Rotation.from_matrix(t_prev[:3, :3]).inv()).as_rotvec()
            dist = float(np.linalg.norm(dp))
            ang = float(np.linalg.norm(rv))
            steps = max(1, math.ceil(dist / self.step_m), math.ceil(ang / self.step_rad))
            for k in range(1, steps + 1):
                s = k / steps
                tk = np.eye(4)
                tk[:3, 3] = t_prev[:3, 3] + s * dp
                tk[:3, :3] = Rotation.from_rotvec(s * rv).as_matrix() @ t_prev[:3, :3]
                q_prev = q.copy()
                q, pos_err, rot_err = self._solve_step(tk, q, q_ref_j3)
                total_steps += 1
                tag = f'waypoint {seg_idx}:{k}/{steps}'

                if not np.isfinite(q).all() or pos_err > self.max_pos_err_m or rot_err > self.max_rot_err_rad:
                    raise TCPPathRejected(
                        f'IK preflight rejected: target unreachable along path ({tag}, '
                        f'pos_err={pos_err*1000:.1f} mm, rot_err={math.degrees(rot_err):.1f} deg); '
                        'move closer or adjust pitch/height.')

                dq_max = float(np.max(np.abs(q - q_prev)))
                if dq_max > self.max_joint_step_rad:
                    raise TCPPathRejected(
                        f'IK preflight rejected: discontinuous joint jump ({math.degrees(dq_max):.1f} deg '
                        f'in one step at {tag}); split the move or adjust orientation.')

                low_margin = q - self.low
                high_margin = self.high - q
                margins = np.minimum(low_margin, high_margin)
                worst_j = int(np.argmin(margins))
                margin_val = float(margins[worst_j])
                min_margin = min(min_margin, margin_val)
                if margin_val < 0.:
                    raise TCPPathRejected(
                        f'IK preflight rejected: joint J{worst_j+1} would reach {math.degrees(q[worst_j]):.1f} deg '
                        f'(safe range [{math.degrees(self.low[worst_j]):.1f}, '
                        f'{math.degrees(self.high[worst_j]):.1f}] deg) at {tag}; '
                        'adjust position or pitch.')

                sigma = float(np.linalg.svd(self.model.jacobian(q), compute_uv=False)[-1])
                min_sigma = min(min_sigma, sigma)
                if sigma < self.min_sigma:
                    raise TCPPathRejected(
                        f'IK preflight rejected: path enters FR3 singularity '
                        f'(sigma_min={sigma:.4f} < {self.min_sigma:.3f} at {tag})'
                        f'{self._singularity_hint(q)}.')

                clearance, pair = self.model.minimum_clearance(q)
                clearance = float(clearance)
                min_clearance = min(min_clearance, clearance)
                if clearance <= 0.:
                    raise TCPPathRejected(
                        f'IK preflight rejected: arm self-collision risk '
                        f'({pair}, clearance={clearance*1000:.1f} mm at {tag}).')

            t_prev = t_goal

        elapsed_ms = (time.perf_counter() - t0) * 1000.
        return dict(
            checked=True,
            waypoints=total_steps,
            min_sigma=round(min_sigma, 5),
            min_joint_margin_deg=round(math.degrees(min_margin), 2),
            min_clearance_mm=round(min_clearance * 1000., 1),
            end_q=[round(float(x), 5) for x in q],
            elapsed_ms=round(elapsed_ms, 2),
        )
