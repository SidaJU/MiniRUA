from __future__ import annotations

import os
from pathlib import Path

from fast_rua.envs.rua_harness.env import RuaHarnessLiberoEnv
from fast_rua.envs.robolab.env import RoboLabEnv


class RuaHarnessRoboLabEnv(RuaHarnessLiberoEnv):
    """Fast-RUA trajectory lifecycle + RuaHarness Python harness + native RoboLab rewards."""
    SERVER_RESOURCES = RoboLabEnv.SERVER_RESOURCES
    START_TIMEOUT_S = 1800.
    OPEN_TIMEOUT_S = 1800.
    process_context = classmethod(RoboLabEnv.process_context.__func__)
    session_cap = classmethod(RoboLabEnv.session_cap.__func__)
    task_name = classmethod(RoboLabEnv.task_name.__func__)
    output_dir = None

    @classmethod
    def server_n(cls, config, cluster_resources):
        requested = int(config["server_n"])
        if not 0 < requested <= int(cluster_resources.get("robolab", 0)):
            raise ValueError("Not enough reserved RoboLab GPU slots")
        return requested

    @classmethod
    def setup_env(cls, context):
        from fast_rua.envs.robolab.apps import RoboLabApps

        class HarnessApps(RoboLabApps):
            def variables(self, gpu, app_dir, mps_daemon):
                variables = super().variables(gpu, app_dir, mps_daemon)
                variables.update(
                    RUA_HARNESS_RECORDS=str(context.log_dir / "episodes"),
                    RUA_HARNESS_RL_MAX_TURNS=str(context.config.get("max_turns", 40)),
                    RUA_HARNESS_RL_BUDGET_S=str(context.config.get("budget_s", 7200)),
                )
                return variables

        return HarnessApps(context, env_class=cls).setup_apps()

    def __init__(self, task, instruction_type="default", seed=0):
        super().__init__("robolab", 0, 0)
        self.task, self.instruction_type, self.seed = task, instruction_type, int(seed)
        self.trial_id = self.seed

    def make_session(self):
        from fast_rua.envs.rua_harness.robolab_session import RoboLabSession

        return RoboLabSession({"task_name": self.task, "instruction_type": self.instruction_type,
                               "eval_seed": self.seed}, self.output_dir)

    def harness_prompt(self):
        # Reuse the real API and perception documentation, with backend-specific
        # capabilities instead of LIBERO's termination and motion assumptions.
        folder = Path(os.environ["RUA_HARNESS_ROOT"]) / "prompts/libero"
        parts = [p for p in sorted(folder.glob("*.md")) if "." not in p.stem and p.name[:3] in ("03_", "04_")]
        prompt = "\n\n".join(p.read_text() for p in parts)
        prompt = prompt.replace("512, 512", "360, 640").replace("512×512", "640×360").replace("512 x 512", "640 x 360")
        prompt = "\n".join(line for line in prompt.splitlines() if "`robot.goto(..., dry_run=True)`" not in line)
        prompt = prompt.replace("'open', 'close' or 0..1 (1 = 8 cm between the pads, 0.5 = 4 cm)",
                                "'open' or 'close' (fully open is approximately 8.5 cm between pads)")
        prompt = prompt.replace("('open', 'close' or 0..1)", "('open' or 'close')")
        prompt = prompt.replace("lifts (if low) and brings the hand back to its start pose",
                                "returns the hand directly to its initial Cartesian pose; lift first if an obstacle blocks the path")
        return Path(__file__).with_name("robolab_prompt.md").read_text() + "\n" + prompt
