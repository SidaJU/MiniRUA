import os

from fast_rua.envs.rua_harness.env import RuaHarnessLiberoEnv


class LiberoRobotiqEnv(RuaHarnessLiberoEnv):
    """Calibrated LIBERO: two grippers x three views, matched within each GRPO group."""

    EMBODIMENT = None  # The explicit simulator profile selects Panda / Robotiq per task+seed.
    LIBERO_PROFILE = "libero_robotiq"

    def libero_session_options(self):
        return {"profile": self.LIBERO_PROFILE,
                "camera_config": os.environ.get("RUA_HARNESS_LIBERO_ROBOTIQ_CAMERA_CONFIG") or
                                 os.path.join(os.environ["RUA_HARNESS_ROOT"], "config/libero.fr3.cameras.json"),
                "camera_view": os.environ.get("RUA_HARNESS_LIBERO_ROBOTIQ_CAMERA_VIEW", "random"),
                "camera_seed": int(os.environ.get("RUA_HARNESS_LIBERO_ROBOTIQ_SEED", "0"))}
