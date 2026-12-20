"""Task specifications and multi-stage evaluators for HardMemory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class HardMemoryTaskSpec:
    name: str
    base_task: str
    horizon: int
    instruction: str
    obj_a: str
    obj_b: str
    move_aside_dist_m: float = 0.07
    place_tol_xy_m: float = 0.06
    place_tol_z_m: float = 0.04
    release_dist_m: float = 0.06
    settle_hold_steps: int = 5


TASKS: dict[str, HardMemoryTaskSpec] = {
    "hm_swap_soup_sauce": HardMemoryTaskSpec(
        name="hm_swap_soup_sauce",
        base_task="libero_10_t7",
        horizon=1000,
        obj_a="alphabet_soup_1",
        obj_b="tomato_sauce_1",
        instruction=(
            "Swap the positions of the alphabet soup and the tomato sauce: "
            "first move the alphabet soup aside to an empty spot on the table, "
            "then place the tomato sauce at the alphabet soup's original position, "
            "and finally place the alphabet soup at the tomato sauce's original position."
        ),
        move_aside_dist_m=0.07,
        place_tol_xy_m=0.06,
        place_tol_z_m=0.04,
        release_dist_m=0.06,
        settle_hold_steps=5,
    ),
}


def _obj_arm_xyz(sim: Any, name: str) -> np.ndarray:
    rs = sim.rs
    data = rs.sim.data._data
    ids = getattr(rs, "obj_body_id", {}) or {}
    if name not in ids:
        raise KeyError(f"Object {name!r} not found in scene obj_body_id keys: {sorted(ids.keys())}")
    bid = ids[name]
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = data.xmat[bid].reshape(3, 3)
    pose[:3, 3] = data.xpos[bid]
    return (sim.to_start @ pose)[:3, 3]


def _dist_xy(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.linalg.norm(p[:2] - q[:2]))


def _dist3(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.linalg.norm(p - q))


class SwapEvaluator:
    """Multi-stage swap evaluator verifying object A & B exchanged initial 3D positions."""

    def __init__(self, spec: HardMemoryTaskSpec):
        self.spec = spec
        self.init_a: np.ndarray | None = None
        self.init_b: np.ndarray | None = None
        self.cur_a: np.ndarray | None = None
        self.cur_b: np.ndarray | None = None
        self.stage_1 = False
        self.stage_2 = False
        self.stage_3 = False
        self.released = False
        self.hold_count = 0
        self.success = False

    def reset(self, sim: Any) -> dict[str, Any]:
        self.init_a = _obj_arm_xyz(sim, self.spec.obj_a).copy()
        self.init_b = _obj_arm_xyz(sim, self.spec.obj_b).copy()
        self.cur_a = self.init_a.copy()
        self.cur_b = self.init_b.copy()
        self.stage_1 = False
        self.stage_2 = False
        self.stage_3 = False
        self.released = False
        self.hold_count = 0
        self.success = False
        return self.metrics()

    def update(self, sim: Any) -> bool:
        if self.init_a is None or self.init_b is None:
            self.reset(sim)
        assert self.init_a is not None and self.init_b is not None

        self.cur_a = _obj_arm_xyz(sim, self.spec.obj_a)
        self.cur_b = _obj_arm_xyz(sim, self.spec.obj_b)
        tcp = np.asarray(sim.tcp(), dtype=np.float64)[:3, 3]
        width = float(sim.proprio()["width"])

        if _dist_xy(self.cur_a, self.init_a) >= self.spec.move_aside_dist_m:
            self.stage_1 = True

        self.stage_2 = (
            _dist_xy(self.cur_b, self.init_a) <= self.spec.place_tol_xy_m
            and abs(float(self.cur_b[2] - self.init_a[2])) <= self.spec.place_tol_z_m
        )
        self.stage_3 = (
            _dist_xy(self.cur_a, self.init_b) <= self.spec.place_tol_xy_m
            and abs(float(self.cur_a[2] - self.init_b[2])) <= self.spec.place_tol_z_m
        )
        self.released = (
            (_dist3(tcp, self.cur_a) >= self.spec.release_dist_m
             and _dist3(tcp, self.cur_b) >= self.spec.release_dist_m)
            or width >= 0.05
        )

        if self.stage_1 and self.stage_2 and self.stage_3 and self.released:
            self.hold_count += 1
            if self.hold_count >= self.spec.settle_hold_steps:
                self.success = True
        else:
            self.hold_count = 0
        return self.success

    def metrics(self) -> dict[str, Any]:
        err_b_to_a = (
            _dist_xy(self.cur_b, self.init_a)
            if self.cur_b is not None and self.init_a is not None
            else None
        )
        err_a_to_b = (
            _dist_xy(self.cur_a, self.init_b)
            if self.cur_a is not None and self.init_b is not None
            else None
        )
        return {
            "task": self.spec.name,
            "base_task": self.spec.base_task,
            "obj_a": self.spec.obj_a,
            "obj_b": self.spec.obj_b,
            "stage_1_soup_moved_aside": bool(self.stage_1),
            "stage_2_sauce_at_soup_init": bool(self.stage_2),
            "stage_3_soup_at_sauce_init": bool(self.stage_3),
            "released": bool(self.released),
            "hold_count": int(self.hold_count),
            "err_sauce_to_soup_init_m": round(err_b_to_a, 4) if err_b_to_a is not None else None,
            "err_soup_to_sauce_init_m": round(err_a_to_b, 4) if err_a_to_b is not None else None,
            "init_a": [round(float(v), 4) for v in self.init_a] if self.init_a is not None else None,
            "init_b": [round(float(v), 4) for v in self.init_b] if self.init_b is not None else None,
            "cur_a": [round(float(v), 4) for v in self.cur_a] if self.cur_a is not None else None,
            "cur_b": [round(float(v), 4) for v in self.cur_b] if self.cur_b is not None else None,
            "success": bool(self.success),
        }
