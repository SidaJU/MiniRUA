"""Standalone simulator server for HardMemory: `python -m HardMemory.server <fd>`."""

from __future__ import annotations

import sys
import time

from rua_harness.benches.armserver import main as serve_main
from rua_harness.benches.libero import control
from rua_harness.benches.libero.profiles import resolve_profile
from rua_harness.benches.libero.server import Server as LiberoServer

from .sim import HardMemoryLiberoSim
from .tasks import TASKS


class HardMemoryServer(LiberoServer):
    def open(
        self,
        task: str,
        seed: int,
        size: int = 512,
        embodiment: str | None = None,
        profile=None,
        camera_config=None,
        camera_view=None,
        camera_seed=None,
    ) -> dict:
        if task not in TASKS:
            raise ValueError(f"Unknown HardMemory task {task!r}; available: {sorted(TASKS)}")
        t0 = time.time()
        spec = TASKS[task]
        options = resolve_profile(
            profile,
            spec.base_task,
            seed,
            size=size,
            embodiment=embodiment,
            camera_config=camera_config,
            camera_view=camera_view,
            camera_seed=camera_seed,
        )
        if self.sim is None or self.sim.task != task or getattr(self, "sim_options", None) != options:
            if self.sim is not None:
                self.sim.close()
            self.sim = None
            self.sim = HardMemoryLiberoSim(task, **options)
            self.sim_options = options
        facts = self.sim.reset(int(seed))
        self.robot = control.Robot(self.sim)
        self.start_tcp = self.sim.tcp()
        self.home_joints = self.sim.arm_joints()
        return {
            "facts": facts,
            "start": self.sim.proprio(),
            "seconds": round(time.time() - t0, 2),
            "level": self.robot.level(),
        }


if __name__ == "__main__":
    serve_main(sys.argv[1:], HardMemoryServer())
