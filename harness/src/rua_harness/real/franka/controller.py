"""Bounded FR3 controller access. Construction and close never connect/arm/stop FCI.

The write allowlist is enforced below the host API. No automatic fault recovery,
retries, controller takeover, or changes to deployment safety limits are supported.
"""
from __future__ import annotations

from contextlib import nullcontext
import math
import time
import numpy as np
from scipy.spatial.transform import Rotation
from .table_guard import TableHeightGuard
from ...runtime.timing import timed_method

READS = frozenset({"get_service_status", "get_observation_state", "get_gripper_state",
                  "preview_action_chunk", "preview_tcp_path", "preview_checked_joint_path", "get_action_chunk_status", "get_action_chunk_report"})
WRITES = frozenset({"arm_control", "execute_action_chunk", "execute_tcp_path", "execute_checked_joint_path", "stop_control", "update_gripper"})


class MotionDisabled(RuntimeError):
    pass


def vector(value, size):
    a = np.asarray(value, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f"Expected {size} finite numbers")
    return a


def transform(value):
    a = np.asarray(value, dtype=float)
    if (a.shape != (4, 4) or not np.isfinite(a).all()
            or not np.allclose(a[3], [0, 0, 0, 1], atol=1e-7)
            or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(a[:3, :3]), 1, atol=1e-5)):
        raise ValueError("Expected a rigid 4x4 transform in metres")
    return a


def pose_matrix(pose):
    p = vector(pose, 6)
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler("xyz", p[3:]).as_matrix()
    t[:3, 3] = p[:3]
    return t


class DroidController:
    def __init__(self, endpoint, *, allow_motion=False, rpc=None, log=lambda e: None, table_guard=None):
        self.table_guard = TableHeightGuard(table_guard)
        if rpc is None:
            import zerorpc
            rpc = zerorpc.Client(heartbeat=20, timeout=5)
            rpc.connect(endpoint)  # ZeroMQ only; never launch_robot / FCI connect.
        self.rpc, self.allow_motion, self.log = rpc, bool(allow_motion), log
        self.write_calls = 0
        self.stop_request = None
        self.owned_arm = False
        self.arming_uncertain = False
        self.owned_job_id = None
        self.submission_uncertain = False
        self.arm_stop_result = None
        self.gripper_in_flight = False
        self.clock, self.sleep = time.monotonic, time.sleep

    @timed_method("control_rpc", argument_operation=True)
    def call(self, name, *args):
        if name not in READS | WRITES:
            raise ValueError(f"Controller method not allowed: {name}")
        if self.stop_request is not None:
            self.stop_request.check()
        with self.stop_request.defer() if self.stop_request is not None else nullcontext():
            if name in WRITES:
                if not self.allow_motion:
                    raise MotionDisabled("Read-only session: arm and gripper commands are disabled")
                self.write_calls += 1
            self.log({"kind": "franka_rpc", "method": name, "write": name in WRITES})
            if name == 'arm_control':
                self.arming_uncertain = True
                self.arm_stop_result = None
                self.owned_job_id = None
                self.submission_uncertain = False
            elif name in ('execute_action_chunk', 'execute_tcp_path', 'execute_checked_joint_path'):
                self.submission_uncertain = True
                if name == 'execute_checked_joint_path':
                    self.arming_uncertain = True
                    self.arm_stop_result = None
                    self.owned_job_id = None
            if name == 'update_gripper':
                self.gripper_in_flight = True
            result = getattr(self.rpc, name)(*args)
            if name == 'arm_control':
                self.owned_arm = True
                self.arming_uncertain = False
            elif name in ('execute_action_chunk', 'execute_tcp_path', 'execute_checked_joint_path'):
                self.owned_job_id = result['id']
                self.submission_uncertain = False
                if name == 'execute_checked_joint_path':
                    self.owned_arm = True
                    self.arming_uncertain = False
            return result

    def stop_owned_execution(self):
        """Cancel only this client's acknowledged job; never take over another job.

        A missing submission acknowledgement is explicitly unconfirmed. The
        current RPC API has no client-token cancellation to resolve that case.
        """
        if self.arm_stop_result is not None:
            return self.arm_stop_result
        result = {'status': 'no_owned_arm_motion', 'confirmed': True, 'stop_sent': False,
                  'job_id': self.owned_job_id}
        if not self.owned_arm and not self.arming_uncertain:
            return result
        guard = self.stop_request.defer(check=False) if self.stop_request is not None else nullcontext()
        with guard:
            try:
                status = self.call('get_action_chunk_status')
                if self.arming_uncertain:
                    result.update(status='arming_unconfirmed', confirmed=False)
                elif self.submission_uncertain:
                    result.update(status='submission_unconfirmed', confirmed=False)
                elif self.owned_job_id is not None and status.get('id') != self.owned_job_id:
                    result.update(status='job_ownership_changed', confirmed=False)
                elif status.get('status') == 'running' and self.owned_job_id is None:
                    result.update(status='unknown_running_job', confirmed=False)
                elif self.owned_job_id is not None and status.get('status') in ('completed', 'failed', 'stopped', 'cancelled'):
                    confirmed = status.get('stop_confirmed') is not False
                    result.update(status='owned_job_already_terminal' if confirmed else 'owned_job_stop_unconfirmed',
                                  confirmed=confirmed)
                else:
                    result['stop_sent'] = True
                    self.call('stop_control')
                    after = self.call('get_action_chunk_status')
                    if status.get('control_backend') in ('libfranka.CartesianPose', 'libfranka.JointPositions'):
                        deadline = self.clock() + 2.5
                        while (after.get('status') == 'running' and after.get('id') == self.owned_job_id
                               and self.clock() < deadline):
                            self.sleep(.02)
                            after = self.call('get_action_chunk_status')
                    service = self.call('get_service_status')
                    confirmed = (after.get('status') != 'running' and service.get('controlling') is False
                                 and after.get('stop_confirmed') is not False
                                 and (self.owned_job_id is None or after.get('id') == self.owned_job_id))
                    if status.get('control_backend') in ('libfranka.CartesianPose', 'libfranka.JointPositions'):
                        confirmed = confirmed and after.get('stop_confirmed') is True and not service.get('error')
                    result.update(status='stopped' if confirmed else 'stop_unconfirmed', confirmed=confirmed,
                                  controller_job_status=after.get('status'))
            except Exception as exc:
                result.update(status='stop_rpc_error', confirmed=False, error=f'{type(exc).__name__}: {exc}')
            self.arm_stop_result = result
            self.owned_arm = False
            self.log({'kind': 'franka_owned_stop', **result})
        return result

    def snapshot(self, *, idle=False):
        status = self.call("get_service_status")
        age = status.get("state_age_seconds", float("inf"))
        if not status.get("connected") or status.get("error") or not 0 <= age < .2:
            raise RuntimeError(f"No healthy fresh FR3 state: {status}")
        packet = self.call("get_observation_state")
        robot = packet["robot"]
        if not robot.get("available") or robot.get("error") or not robot.get("state"):
            raise RuntimeError("FR3 observation unavailable")
        state = robot["state"]
        pose = vector(state["cartesian_position"], 6)
        q = vector(state["joint_positions"], 7)
        dq = vector(state["joint_velocities"], 7)
        tool = robot.get("tool_configuration", {})
        if tool.get("matrix_layout") != "column-major" or "F_T_EE" not in tool:
            raise RuntimeError("F_T_EE is required to register the wrist camera")
        f_ee = transform(np.asarray(tool["F_T_EE"]).reshape(4, 4, order="F"))
        base_ee = pose_matrix(pose)
        if idle and (status.get("controlling") or np.max(np.abs(dq)) >= .01):
            raise RuntimeError("Another controller or a moving arm is active; no takeover")
        return {"service": status, "packet": packet, "pose": pose, "q": q, "dq": dq,
                "base_T_ee": base_ee, "base_T_flange": base_ee @ np.linalg.inv(f_ee),
                "F_T_EE": f_ee, "gripper": packet["gripper"]}

    @timed_method("control_preview")
    def plan(self, target, *, joint=False, duration=None):
        before = self.snapshot(idle=True)
        target = vector(target, 7 if joint else 6)
        self.table_guard.check(before['pose'], target, joint=joint, f_t_ee=before['F_T_EE'])
        if joint:
            distance = float(np.max(np.abs(target - before["q"])))
            required = max(.5, 1.5 * distance / .12, math.sqrt(6 * distance / .25))
        else:
            distance = float(np.linalg.norm(target[:3] - before["pose"][:3]))
            angle = float((Rotation.from_euler("xyz", target[3:]) *
                           Rotation.from_euler("xyz", before["pose"][3:]).inv()).magnitude())
            # Cubic translation: peak 1.5*d/T, 6*d/T²; quintic rotation: 1.875*a/T.
            required = max(.5, 1.5 * distance / .025, math.sqrt(6 * distance / .08),
                           1.875 * angle / .075, math.sqrt(6 * angle / .25))
        seconds = required * 1.01 if duration is None else float(duration)
        if not np.isfinite(seconds) or seconds < required or seconds > 15:
            raise ValueError(f"Duration must be >= {required:.3f} and <= 15 s; use a closer waypoint")
        space = "joint_position" if joint else "cartesian_position"
        args = [target[None, :].tolist(), space, seconds, None, .12]
        preview = self.call("preview_action_chunk", *args)
        return {"target": target.tolist(), "action_space": space, "duration_seconds": seconds,
                "preview": preview, "start_pose": before["pose"].tolist(), "start_q": before["q"].tolist(),
                "F_T_EE": before["F_T_EE"].tolist(), "table_guard": self.table_guard.describe(),
                "validation": "Controller spline limits only; no scene collision or full-path IK guarantee"}

    @timed_method("arm_execution")
    def execute(self, plan):
        if not self.allow_motion:
            raise MotionDisabled("Read-only session: trajectory execution is disabled")
        current = self.snapshot(idle=True)
        self.table_guard.check(current['pose'], plan['target'], joint=plan['action_space'] == 'joint_position',
                               f_t_ee=current['F_T_EE'])
        angle = (Rotation.from_euler("xyz", current["pose"][3:]) *
                 Rotation.from_euler("xyz", plan["start_pose"][3:]).inv()).magnitude()
        if (np.max(np.abs(current["q"] - plan["start_q"])) > .003
                or np.linalg.norm(current["pose"][:3] - np.asarray(plan["start_pose"])[:3]) > .0005
                or angle > .003 or not np.allclose(current["F_T_EE"], plan["F_T_EE"], atol=1e-7)):
            raise RuntimeError("Robot pose/tool changed after preview; request a new plan")
        if not current["service"].get("motion_allowed"):
            raise MotionDisabled("Controller deployment does not allow arm motion")
        try:
            self.call("arm_control")
            job = self.call("execute_action_chunk", [plan["target"]], plan["action_space"],
                            plan["duration_seconds"], None, False, .12)
            job_id = self.owned_job_id
            deadline = self.clock() + plan["duration_seconds"] + 10
            while job["status"] == "running":
                if self.clock() > deadline:
                    raise TimeoutError("Controller execution timed out; command will not be retried")
                self.sleep(.05)
                job = self.call("get_action_chunk_status", job_id)
            self.owned_arm = False  # The existing server disarms all terminal jobs.
            self.owned_job_id = None
            report = self.call("get_action_chunk_report", job_id)
            self.log({"kind": "franka_execution", "report": report})
            if job["status"] != "completed":
                raise RuntimeError(f"Motion {job['status']}: {job.get('error')}; no retry")
            return report
        finally:
            if self.owned_arm or self.arming_uncertain:
                self.stop_owned_execution()

    @timed_method("gripper_execution")
    def gripper(self, opening):
        if not self.allow_motion:
            raise MotionDisabled("Read-only session: gripper commands are disabled")
        value = float(opening)
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Gripper opening must be between 0 (closed) and 1 (open)")
        snap = self.snapshot(idle=True)
        # Opening/closing changes finger geometry even when the EE is stationary.
        # The configured sphere must cover the entire gripper opening range.
        self.table_guard.check(snap['pose'], snap['pose'], f_t_ee=snap['F_T_EE'])
        self.check_gripper(snap["gripper"])
        if not snap["service"].get("gripper_motion_allowed"):
            raise MotionDisabled("Controller deployment does not allow gripper motion")
        closure = 1.0 - value  # DROID uses 1=closed; RuaHarness uses 1=open.
        self.call("update_gripper", closure, False, False)
        deadline = self.clock() + 12
        while self.clock() < deadline:
            self.sleep(.1)
            g = self.call("get_gripper_state")
            self.check_gripper(g)
            raw = g["raw"]
            if abs(raw["requested_position"] / 255 - closure) <= 1 / 255 + 1e-6:
                if raw["object_state"] in (1, 2, 3):
                    self.gripper_in_flight = False
                    if raw["object_state"] == 1:
                        raise RuntimeError("Gripper opening stopped on contact; no retry")
                    return g
        raise TimeoutError("Gripper completion unconfirmed; command will not be retried")

    @staticmethod
    def check_gripper(g):
        if (not all(g.get(k) for k in ("ready", "available", "motion_enabled")) or g.get("error")
                or g.get("raw", {}).get("fault_code") != 0 or not 0 <= g.get("age_seconds", 99) < .2):
            raise RuntimeError("Gripper unavailable, stale, or faulted")

    def close(self):
        self.rpc.close()
