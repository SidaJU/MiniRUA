"""Reuse RuaHarness's sandbox, RGB-D/SAM perception, and arm API in an Isaac App."""
from rua_harness.benches.armhost import ArmHost
from rua_harness.benches.session import ArmSession

from fast_rua.envs.rua_harness.robolab_backend import Backend


class RoboLabHost(ArmHost):
    cams = ("agentview", "wrist")
    aliases = {"over_shoulder": "agentview", "over_shoulder_left_camera": "agentview", "wrist_cam": "wrist"}
    finger_stroke_m = .085
    step_s = 1 / 15

    def __init__(self, session, opened, **kwargs):
        self.step_s = float(opened["facts"]["step_s"])
        super().__init__(session, opened, **kwargs)


class RoboLabSession(ArmSession):
    bench = "robolab"
    # Same public methods; backend-specific limitations are stated in the prompt.
    proxy = "rua_harness.benches.libero.proxy"
    host_class = RoboLabHost

    def __init__(self, info, output_dir):
        super().__init__(info, python="unused")
        self.output_dir = output_dir

    def start_server(self, log_path):
        self.server = Backend(self.info["task_name"], self.info["instruction_type"],
                              self.info["eval_seed"], self.output_dir)

    def open_args(self):
        return {}

    def timing(self):
        return {"simulator_s": self.server.seconds}

    def card(self, settings):
        return (f"# Task card\nInstruction (authoritative): {self.instruction!r}\n"
                f"Task: {self.info['task_name']}; seed {self.info['eval_seed']}.\n"
                f"Budget: {self.step_limit} native control steps.\n"
                f"Control period: {self.host.step_s:.6f} seconds per step.\n"
                "Robot: Panda + Robotiq 2F-85 (DROID). Coordinates are metres in the robot-root frame, "
                "+x forward, +y left, +z up. Height is measured from the robot root, not the table.\n"
                "agentview is the left over-shoulder camera; wrist is rigidly mounted on the gripper. "
                "Both images are 640x360. Use robot.camera/to_world/to_pixel for geometry.\n",
                {"skill": False, "task": self.info["task_name"]})

    def result_fields(self, verdict):
        return dict(self.info)
