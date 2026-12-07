"""Motion previews using RoboLab’s Cartesian sampler and joint limits."""
import math
from pathlib import Path
import sys
import sysconfig

import numpy as np
from scipy.spatial.transform import Rotation

from .backend import ARM_JOINTS, JOINT_LIMIT_TOL_RAD, Refused
from .geometry import hexa_pose, fast_rua_rotation


class ReachabilityPreview:
    """Franka joint-limit IK using Isaac Sim's Lula model and live flange pose."""

    frame = 'panda_link8'
    waypoint_iterations = 40

    def __init__(self, controller):
        extensions = Path(sysconfig.get_path('purelib')) / 'isaacsim/exts'
        bundle = str(extensions / 'isaacsim.robot_motion.lula/pip_prebundle')
        sys.path.insert(0, bundle)
        try:
            import lula
        finally:
            sys.path.remove(bundle)
        franka = extensions / 'isaacsim.robot_motion.motion_generation/motion_policy_configs/franka'
        self.lula = lula
        self.description = lula.load_robot(str(franka / 'rmpflow/robot_descriptor.yaml'),
                                           str(franka / 'lula_franka_gen.urdf'))
        self.kinematics = self.description.kinematics()
        self.robot = controller.robot
        self.joint_names = [self.kinematics.c_space_coord_name(i)
                            for i in range(self.kinematics.num_c_space_coords())]
        self.indices = [self.robot.joint_names.index(name) for name in self.joint_names]
        self.elbow_index = self.joint_names.index(controller.ELBOW_JOINT)
        body_ids, _ = self.robot.find_bodies(self.frame)
        if len(body_ids) != 1:
            raise RuntimeError('expected exactly one Franka flange in RoboLab')
        self.body = int(body_ids[0])
        self.quat_to_matrix = controller.quat_to_matrix

    def snapshot(self):
        data = self.robot.data
        root_rot = self.quat_to_matrix(data.root_quat_w[0].tolist())
        flange = np.eye(4)
        flange[:3, 3] = root_rot.T @ np.asarray((data.body_link_pos_w[0, self.body]
                                                - data.root_pos_w[0]).tolist())
        flange[:3, :3] = root_rot.T @ self.quat_to_matrix(data.body_link_quat_w[0, self.body].tolist())
        joints = np.asarray(data.joint_pos[0, self.indices].tolist())
        measured = self.kinematics.pose(joints, self.frame)
        position_error = np.linalg.norm(measured.translation - flange[:3, 3])
        rotation_error = Rotation.from_matrix(measured.rotation.matrix().T @ flange[:3, :3]).magnitude()
        if position_error > .005 or rotation_error > .05:
            raise Refused('IK preview unavailable: Lula flange pose disagrees with the RoboLab articulation')
        return joints, flange

    def check_path(self, controller, current, now, action, step_m):
        joints, flange = self.snapshot()
        limits = np.asarray(self.robot.data.joint_pos_limits[0, self.indices].tolist())
        tcp_to_flange = np.linalg.solve(current, flange)
        start = controller._measured_tool_pose()
        goal = self.goal(controller, start, now, action, controller.grip_command,
                         controller.turn_target)
        return self.solve(controller, joints, limits, tcp_to_flange,
                          np.linalg.inv(tcp_to_flange), start, goal, step_m)

    def check_arc(self, controller, current, targets, grip, step_m, motion_action):
        """Warm-start each arc chord from the solved state of the preceding chord."""
        joints, flange = self.snapshot()
        limits = np.asarray(self.robot.data.joint_pos_limits[0, self.indices].tolist())
        tcp_to_flange = np.linalg.solve(current, flange)
        flange_to_tcp = np.linalg.inv(tcp_to_flange)
        start = controller._measured_tool_pose()
        grip_command, turn = controller.grip_command, controller.turn_target
        waypoints = 0
        count = len(targets)
        for i, target in enumerate(targets, 1):
            now = controller.quantities(controller.link_pose_of_tool(start), 0.)
            action = motion_action(target, grip if i == 1 else None, now, grip_command)
            goal = self.goal(controller, start, now, action, grip_command, turn)
            result = self.solve(controller, joints, limits, tcp_to_flange,
                                flange_to_tcp, start, goal, step_m)
            waypoints += result['planned_waypoints']
            if not result['ok']:
                return dict(result, arc_segment=i, arc_segments=count,
                            why=f'arc segment {i}/{count}: {result["why"]}')
            fk = self.kinematics.pose(joints, self.frame)
            flange_pose = np.eye(4)
            flange_pose[:3, :3] = fk.rotation.matrix()
            flange_pose[:3, 3] = fk.translation
            tcp = flange_pose @ flange_to_tcp
            start = [*tcp[:3, 3], *controller.quat_normalize(
                controller.matrix_to_quat(fast_rua_rotation(tcp)))]
            turn = goal[3:]

        return dict(ok=True, planned_waypoints=waypoints, arc_segments=count,
                    why=f'kinematic preview passed all {count} arc segments; '
                        'scene collisions and physical tracking are unchecked')

    @staticmethod
    def goal(controller, start, now, action, grip_command, turn_target):
        width = action['gripper']['width']
        if any(action['arm'].values()):
            goal = controller.tool_pose_of_quantities({
                k: now['arm'][k] + delta for k, delta in action['arm'].items()})
            if not any(action['arm'][angle] for angle in ('roll', 'pitch', 'yaw')):
                goal[3:] = turn_target
        elif width > 0:
            goal = list(start)  # Opening alone does not ask the arm to move.
        else:
            goal = [*start[:3], *turn_target]
        if width < 0 and grip_command == 0:
            approach = controller.quat_to_matrix(goal[3:])[:, 2]
            goal[:3] = (np.asarray(goal[:3]) - controller.PAD_ADVANCE_M * approach).tolist()
        return goal

    def solve(self, controller, joints, limits, tcp_to_flange, flange_to_tcp, start, goal, step_m):
        distance, angle = controller._distance(start, goal)
        count = max(1, math.ceil(max(distance / step_m, angle / controller.STEP_RAD)
                                 - controller.STEP_ROUNDING))
        if count > controller.MAX_ACTION_STEP_N:
            return dict(ok=False, reason='action_step_limit', planned_waypoints=count,
                why=f'kinematic path needs at least {count} waypoints, above the '
                    f'{controller.MAX_ACTION_STEP_N}-step action limit; split the move or increase speed')
        identity = np.eye(6)
        prev_waypoint = start
        for index in range(1, count + 1):
            waypoint = controller.interpolate(start, goal, index / count)
            prev_joints = joints.copy()
            target = hexa_pose(waypoint[:3], controller.quat_to_matrix(waypoint[3:])) @ tcp_to_flange
            for iteration in range(self.waypoint_iterations + 1):
                fk = self.kinematics.pose(joints, self.frame)
                rotation = fk.rotation.matrix()
                dp = target[:3, 3] - fk.translation
                dr = Rotation.from_matrix(target[:3, :3] @ rotation.T).as_rotvec()
                actual_tcp = fk.translation + rotation @ flange_to_tcp[:3, 3]
                err_m, err_rad = np.linalg.norm(waypoint[:3] - actual_tcp), np.linalg.norm(dr)
                if err_m <= controller.POS_TOL_M and err_rad <= controller.ROT_TOL_RAD:
                    break
                if iteration == self.waypoint_iterations:
                    at_limit = []
                    for joint, (low, high), name in zip(joints, limits, self.joint_names):
                        if joint - low <= JOINT_LIMIT_TOL_RAD:
                            at_limit.append([ARM_JOINTS[name], 'low'])
                        elif high - joint <= JOINT_LIMIT_TOL_RAD:
                            at_limit.append([ARM_JOINTS[name], 'high'])
                    cause = ', '.join(f'joint {n} near its {side} limit' for n, side in at_limit)
                    reason = 'joint_limit' if at_limit else 'ik_residual'
                    why = (f'waypoint {index}/{count} did not converge '
                           f'({1000 * err_m:.1f} mm, {math.degrees(err_rad):.1f} deg)')
                    return dict(ok=False, reason=reason, first_bad_waypoint=index, planned_waypoints=count,
                                at_limit=at_limit, residual_m=float(err_m), residual_rad=float(err_rad),
                                why=f'{why}; {cause}' if cause else why)
                jacobian = self.kinematics.jacobian(joints, self.frame)
                damping = (controller.IK_DAMPING_STRAIGHT if joints[self.elbow_index] > controller.ELBOW_STRAIGHT_RAD
                           else controller.IK_DAMPING)
                delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping**2 * identity, np.r_[dp, dr])
                joints[:] = np.clip(joints + delta, limits[:, 0], limits[:, 1])
            # Match v5's scaled-Jacobian and step-scaled joint-jump checks.
            jac_scaled = self.kinematics.jacobian(joints, self.frame).copy()
            jac_scaled[3:] *= 0.1
            min_svd = float(np.linalg.svd(jac_scaled, compute_uv=False)[-1])
            if min_svd < 1e-4:
                return dict(ok=False, reason='near_singularity', first_bad_waypoint=index,
                            planned_waypoints=count, at_limit=[], min_svd=min_svd,
                            residual_m=float(err_m), residual_rad=float(err_rad),
                            why=f'waypoint {index}/{count} approaches a singular configuration '
                                f'(scaled min_svd={min_svd:.2e} < 1e-4); change orientation or waypoint')
            step_dp, step_dr = controller._distance(prev_waypoint, waypoint)
            max_jump = min(0.45, max(0.08, 16.0 * step_dp + 4.0 * step_dr))
            jump_rad = float(np.max(np.abs(joints - prev_joints)))
            if jump_rad > max_jump:
                return dict(ok=False, reason='joint_jump', first_bad_waypoint=index,
                            planned_waypoints=count, at_limit=[], jump_rad=jump_rad,
                            max_jump_rad=max_jump, residual_m=float(err_m), residual_rad=float(err_rad),
                            why=f'waypoint {index}/{count} changes joint configuration too quickly '
                                f'({math.degrees(jump_rad):.1f} deg > {math.degrees(max_jump):.1f} deg); '
                                'use another approach or orientation')
            prev_waypoint = waypoint
        return dict(ok=True, planned_waypoints=count, why=f'kinematic preview passed all {count} waypoints; '
                    'scene collisions and physical tracking are unchecked')
