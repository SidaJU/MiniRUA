"""RuaHarness ArmHost protocol backed by RoboLab's DROID absolute IK controller.

Only proprioception and rendered RGB-D cross the harness boundary. Object names,
poses and task predicates never enter the model's Python namespace.
"""
from __future__ import annotations

import math
import time
import numpy as np

from fast_rua.envs.robolab.controller import MotionController as MC
from fast_rua.envs.robolab.env import RoboLabEnv

# MC tool axes: z approach, y across fingers. RuaHarness: x approach, y across.
MC_TO_HEXA = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
CAMERAS = {"agentview": "over_shoulder_left_camera", "wrist": "wrist_cam"}


def transform(position, quaternion):
    out = np.eye(4)
    out[:3, 3] = position
    out[:3, :3] = MC.quat_to_matrix(quaternion)
    return out


def as_numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


class DepthRoboLabEnv(RoboLabEnv):
    def scene_spec(self):
        from robolab.core.environments.config import parse_env_cfg

        cfg = parse_env_cfg(self.task, device="cuda:0", num_envs=1, seed=self.seed)
        for key in CAMERAS.values():
            sensor = getattr(cfg.scene, key)
            sensor.data_types = ["rgb", "distance_to_image_plane"]
            sensor.width, sensor.height = 640, 360
        return cfg


class Backend:
    """Runs inside the Isaac App, on its main thread, under the sandbox's host."""
    def __init__(self, task, instruction_type, seed, output_dir):
        self.native = DepthRoboLabEnv(task, instruction_type)
        self.native.seed = int(seed)
        self.native.output_dir = output_dir
        self.steps = 0
        self.failed = False
        self.seconds = 0.
        self.rows = []

    @property
    def controller(self):
        return self.native.controller

    def status(self):
        env = self.native.env
        over = self.failed or bool(env.all_terminated)
        success = over and not self.failed and bool(env.get_env_results()[0].get("success"))
        return {"step": self.steps, "horizon": int(env.max_episode_length),
                "success": bool(success), "over": over,
                "failure": "physics_diverged" if self.failed else None}

    def proprio(self):
        c = self.controller
        tool = c._measured_tool_pose()
        pose = transform(tool[:3], tool[3:])
        pose[:3, :3] = pose[:3, :3] @ MC_TO_HEXA
        names = list(c.robot.data.joint_names)
        indices = [names.index(f"panda_joint{i}") for i in range(1, 8)]
        return {"tcp": pose, "width": c._pad_gap(),
                "joints": as_numpy(c.robot.data.joint_pos[0, indices]).copy()}

    def _step(self):
        c = self.controller
        alive = self.original_step()
        self.steps += 1
        if not alive or not c._is_finite():
            self.failed = True
            return False
        p = self.proprio()
        from scipy.spatial.transform import Rotation
        self.rows.append([self.steps, *p["tcp"][:3, 3],
                          *Rotation.from_matrix(p["tcp"][:3, :3]).as_rotvec(), p["width"]])
        return True

    def observe(self, cams=None, robot_mask=True):
        env = self.native.env
        robot = self.controller.robot.data
        base = transform(as_numpy(robot.root_pos_w[0]), as_numpy(robot.root_quat_w[0]))
        obs = {"step": self.steps, "images": {}, "depth": {}, "robot": {}, "cameras": {},
               "proprio": self.proprio()}
        for name in cams or CAMERAS:
            sensor = env.scene[CAMERAS[name]]
            data = sensor.data
            rgb = as_numpy(data.output["rgb"][0])[..., :3].astype(np.uint8)
            depth = as_numpy(data.output["distance_to_image_plane"][0]).squeeze(-1)
            depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)
            if not np.any(depth > 0):
                raise RuntimeError(f"No valid RGB-D depth from RoboLab camera {name}")
            pose = np.linalg.inv(base) @ transform(as_numpy(data.pos_w[0]), as_numpy(data.quat_w_opengl[0]))
            k = as_numpy(data.intrinsic_matrices[0]).copy()
            h, w = rgb.shape[:2]
            obs["images"][name], obs["depth"][name] = rgb, depth
            # No ground-truth semantic labels are supplied to the model or SAM.
            obs["robot"][name] = np.zeros((h, w), bool)
            obs["cameras"][name] = {"pose": pose, "k": k, "focal": float(k[0, 0]), "width": w, "height": h}
        return obs

    def move(self, pose, grip=None, speed=.25):
        c = self.controller
        pose = np.asarray(pose, float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("Expected a finite 4x4 pose")
        goal = pose[:3, 3].tolist() + MC.matrix_to_quat(pose[:3, :3] @ MC_TO_HEXA.T).tolist()
        quantities = c._measured_quantities()["arm"]
        target = dict(zip(MC.SCHEMA["arm"], [*(100 * pose[:3, 3]), *MC.matrix_to_rpy(MC.quat_to_matrix(goal[3:]))]))
        action = {"arm": {k: float(target[k] - quantities[k]) for k in quantities}, "gripper": {"width": 0.}}
        # The published controller supports binary gripper commands. Do not silently
        # turn a fractional request into fully open / fully closed.
        if grip is not None:
            if float(grip) not in (0., 1.):
                from rua_harness.benches.session import SimRefused
                raise SimRefused("RoboLab currently supports gripper 'open' or 'close' only")
            action["gripper"]["width"] = 100. if grip else -100.
        old_step = c.STEP_M
        c.STEP_M = min(old_step, max(.001, float(speed or .25) * float(self.native.env.step_dt)))
        try:
            outcome = c.move(action)
        finally:
            c.STEP_M = old_step
        if outcome == "diverged":
            self.failed = True
            raise RuntimeError("RoboLab physics diverged")
        actual = self.proprio()["tcp"]
        angle = MC.quat_angle(MC.matrix_to_quat(actual[:3, :3]), MC.matrix_to_quat(pose[:3, :3]))
        return {"moved": True, "reached": outcome == "reached", "blocked": outcome == "stopped",
                "reach": {"ok": True}, "err_m": float(np.linalg.norm(actual[:3, 3] - pose[:3, 3])),
                "err_deg": math.degrees(angle), "end": pose}

    def call(self, op, **args):
        from rua_harness.benches.session import SimError, SimRefused

        try:
            return self._call(op, **args)
        except SimError:
            raise
        except ValueError as exc:
            raise SimRefused(str(exc)) from exc
        except Exception as exc:
            self.failed = True
            raise SimError(f"RoboLab {op}: {exc}") from exc

    def _call(self, op, **args):
        start = time.monotonic()
        before = self.steps
        self.rows = []
        if op == "open":
            self.native.open()
            self.original_step = self.controller._step
            self.controller._step = self._step
            self.home = self.proprio()["tcp"].copy()
            reply = {"facts": {"instruction": str(self.native.env_cfg.instruction), "task": self.native.task,
                               "horizon": int(self.native.env.max_episode_length), "step_s": float(self.native.env.step_dt)},
                     "start": self.proprio(), "level": -1.}
        elif op == "observe":
            reply = {"obs": self.observe(**args)}
        elif op == "state":
            reply = {"proprio": self.proprio(), "level": 2*self.controller.grip_command-1,
                     "grip_goal": 2*self.controller.grip_command-1}
        else:
            if self.status()["over"]:
                raise RuntimeError("RoboLab episode already ended")
            if op == "goto":
                if args.get("dry_run"):
                    from rua_harness.benches.session import SimRefused
                    raise SimRefused("RoboLab has no non-mutating IK reachability query; dry_run is unavailable")
                result = self.move(args["pose"], args.get("grip"), args.get("speed", .25))
            elif op == "home":
                result = self.move(self.home)
                result.update(goal=self.home, home_m=result["err_m"], home_deg=result["err_deg"])
            elif op == "gripper":
                opening = float(args["opening"])
                result = self.move(self.proprio()["tcp"], opening)
                result.update(width=self.proprio()["width"], level=2*self.controller.grip_command-1,
                              goal=1-2*opening)
            elif op == "wait":
                for _ in range(int(args.get("n", 1))):
                    if not self._step() or self.status()["over"]:
                        break
                result = {}
            elif op == "arc":
                if args.get("dry_run"):
                    from rua_harness.benches.session import SimRefused
                    raise SimRefused("RoboLab dry_run is unavailable")
                from scipy.spatial.transform import Rotation
                initial = self.proprio()["tcp"]
                center, axis = np.asarray(args["center"]), np.asarray(args["axis"])
                axis = axis / np.linalg.norm(axis)
                angle = float(args["angle"])
                # ArmHost sends radians to the simulator protocol.
                for fraction in np.linspace(0, 1, max(2, math.ceil(abs(angle) / .1) + 1))[1:]:
                    rot = Rotation.from_rotvec(axis * angle * fraction).as_matrix()
                    pose = initial.copy()
                    pose[:3, 3] = center + rot @ (initial[:3, 3] - center)
                    pose[:3, :3] = rot @ initial[:3, :3]
                    result = self.move(pose, args.get("grip"), args.get("speed", .25))
                    if not result["reached"] or self.status()["over"]:
                        break
            else:
                from rua_harness.benches.session import SimRefused
                raise SimRefused(f"Unsupported RoboLab operation: {op}")
            result["steps"] = self.steps - before
            reply = {"result": result, "proprio": self.proprio(), "log": np.asarray(self.rows).reshape(-1, 8)}
        self.seconds += time.monotonic() - start
        return {"ok": True, **reply, "status": self.status()}

    def close(self):
        self.native.close()
