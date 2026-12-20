"""Standalone LiberoSim subclass with HardMemory custom horizon, instruction, and evaluator."""

from __future__ import annotations

import os
import numpy as np

from rua_harness.benches.libero import protocol as P
from rua_harness.benches.libero.cameras import load_calibration
from rua_harness.benches.libero.sim import LiberoSim, _timed, make, task_of

from .tasks import SwapEvaluator, TASKS


class HardMemoryLiberoSim(LiberoSim):
    """Builds the underlying LIBERO scene once with the HardMemory horizon and success predicate."""

    def __init__(
        self,
        task: str,
        size: int = P.IMAGE_SIZE,
        embodiment: str | None = None,
        profile=None,
        camera_config=None,
        camera_view=None,
        camera_seed=None,
    ):
        if task not in TASKS:
            raise ValueError(f"Unknown HardMemory task {task!r}; available: {sorted(TASKS)}")
        self.spec = TASKS[task]
        self.evaluator = SwapEvaluator(self.spec)
        self.suite, self.index = P.parse_task(self.spec.base_task)
        self.task = self.spec.name
        self.size = int(size)
        self.horizon = int(self.spec.horizon)
        self.info, self.init_states, self.bddl = task_of(self.suite, self.index)
        self.embodiment = embodiment or os.environ.get("RUA_HARNESS_LIBERO_ROBOT", "panda")
        self.profile = profile
        self.camera_view = camera_view if camera_view is not None else os.environ.get("RUA_HARNESS_LIBERO_CAMERA_VIEW", "right")
        self.camera_seed = int(camera_seed if camera_seed is not None else os.environ.get("RUA_HARNESS_LIBERO_CAMERA_SEED", "0"))
        self.calibration = load_calibration(camera_config)
        if self.calibration is None and self.camera_view not in ("native", "right"):
            raise ValueError("Camera view randomization requires a calibrated camera config")
        self.calibrated_cameras = None
        self.env = make(
            self.bddl,
            self.horizon,
            self.size,
            embodiment=self.embodiment,
            render=self.calibration is None,
        )
        self.steps = 0
        self.success = False
        self.drawn = False
        self.facts: dict = {}
        self.timings = {"physics_s": 0.0, "observation_s": 0.0}

    def reset(self, seed: int) -> dict:
        facts = super().reset(seed)
        hm = self.evaluator.reset(self)
        facts["task"] = self.spec.name
        facts["base_task"] = self.spec.base_task
        facts["instruction"] = self.spec.instruction
        facts["horizon"] = self.horizon
        facts["hard_memory"] = hm
        self.facts = facts
        return facts

    @_timed("physics_s")
    def step(self, action: np.ndarray) -> bool:
        if self.over:
            return False
        self.env.step(np.asarray(action, dtype=np.float64))
        self.steps += 1
        # Strictly evaluate HardMemory predicate; never trigger the original LIBERO basket goal.
        self.success = bool(self.evaluator.update(self))
        return not self.over

    def status(self) -> dict:
        out = super().status()
        out["hard_memory"] = self.evaluator.metrics()
        return out
