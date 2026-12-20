"""CPU-only verification for standalone HardMemory task `hm_swap_soup_sauce`.

Zero GPU usage — safe to run while training jobs occupy GPUs.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from HardMemory.session import HardMemorySession
from HardMemory.sim import HardMemoryLiberoSim
from HardMemory.tasks import TASKS


def _set_free_body_pos(sim: HardMemoryLiberoSim, body_name: str, world_pos: np.ndarray) -> None:
    model = sim.rs.sim.model._model
    data = sim.rs.sim.data._data
    bid = sim.rs.obj_body_id[body_name]
    jnt_adr = int(model.body_jntadr[bid])
    assert jnt_adr >= 0, f"Body {body_name!r} has no joint"
    assert model.jnt_type[jnt_adr] == mujoco.mjtJoint.mjJNT_FREE, f"Body {body_name!r} is not a free joint"
    qadr = int(model.jnt_qposadr[jnt_adr])
    dadr = int(model.jnt_dofadr[jnt_adr])
    data.qpos[qadr : qadr + 3] = world_pos
    data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[dadr : dadr + 6] = 0.0
    mujoco.mj_forward(model, data)


def _world_pos(sim: HardMemoryLiberoSim, body_name: str) -> np.ndarray:
    bid = sim.rs.obj_body_id[body_name]
    return sim.rs.sim.data._data.xpos[bid].copy()


def test_unit_physics() -> None:
    print("=== Test 1: HardMemoryLiberoSim physics & swap predicate ===")
    spec = TASKS["hm_swap_soup_sauce"]
    sim = HardMemoryLiberoSim("hm_swap_soup_sauce")
    try:
        facts = sim.reset(0)
        assert facts["task"] == "hm_swap_soup_sauce"
        assert facts["base_task"] == "libero_10_t7"
        assert facts["horizon"] == 1000
        assert facts["instruction"] == spec.instruction
        assert not sim.success
        m0 = sim.status()["hard_memory"]
        print("  init:", m0)
        assert not m0["stage_1_soup_moved_aside"]
        assert not m0["stage_2_sauce_at_soup_init"]
        assert not m0["stage_3_soup_at_sauce_init"]

        soup_w0 = _world_pos(sim, spec.obj_a)
        sauce_w0 = _world_pos(sim, spec.obj_b)
        cheese_w0 = _world_pos(sim, "cream_cheese_1")
        basket_w0 = _world_pos(sim, "basket_1")

        # 1a. Reject original libero_10_t7 goal (soup + cream cheese in basket)
        _set_free_body_pos(sim, spec.obj_a, basket_w0 + np.array([-0.03, 0.0, 0.05]))
        _set_free_body_pos(sim, "cream_cheese_1", basket_w0 + np.array([0.03, 0.0, 0.05]))
        still = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        for _ in range(10):
            sim.step(still)
        m_basket = sim.status()["hard_memory"]
        print("  after original basket goal:", {k: m_basket[k] for k in ("stage_1_soup_moved_aside", "stage_2_sauce_at_soup_init", "stage_3_soup_at_sauce_init", "success")})
        assert m_basket["stage_1_soup_moved_aside"], "Moving soup to basket should latch stage_1"
        assert not sim.success, "Original libero_10_t7 basket goal MUST NOT succeed!"

        # 1b. Verify moving soup aside alone does not succeed
        sim.reset(0)
        soup_w0 = _world_pos(sim, spec.obj_a)
        sauce_w0 = _world_pos(sim, spec.obj_b)
        _set_free_body_pos(sim, spec.obj_a, soup_w0 + np.array([-0.15, 0.12, 0.01]))
        for _ in range(5):
            sim.step(still)
        m_aside = sim.status()["hard_memory"]
        print("  after move aside:", {k: m_aside[k] for k in ("stage_1_soup_moved_aside", "stage_2_sauce_at_soup_init", "stage_3_soup_at_sauce_init", "success")})
        assert m_aside["stage_1_soup_moved_aside"]
        assert not m_aside["stage_2_sauce_at_soup_init"]
        assert not m_aside["stage_3_soup_at_sauce_init"]
        assert not sim.success

        # 1c. Complete swap (sauce -> soup init, soup -> sauce init) + settle
        _set_free_body_pos(sim, spec.obj_b, soup_w0 + np.array([0.0, 0.0, 0.005]))
        _set_free_body_pos(sim, spec.obj_a, sauce_w0 + np.array([0.0, 0.0, 0.005]))
        for _ in range(10):
            sim.step(still)
        m_swap = sim.status()["hard_memory"]
        print("  after swap:", m_swap)
        assert m_swap["stage_1_soup_moved_aside"]
        assert m_swap["stage_2_sauce_at_soup_init"]
        assert m_swap["stage_3_soup_at_sauce_init"]
        assert sim.success, "Swap should trigger success=True"
        assert m_swap["err_sauce_to_soup_init_m"] < 0.015
        assert m_swap["err_soup_to_sauce_init_m"] < 0.015
    finally:
        sim.close()


def test_ipc_session() -> None:
    print("=== Test 2: HardMemorySession <-> HardMemoryServer IPC handshake ===")
    libero_py = os.environ.get("RUA_HARNESS_LIBERO_PYTHON", "/pfs/slfan/SIDAZHU/MiniRUA/work/envs/libero/bin/python")
    spec = TASKS["hm_swap_soup_sauce"]
    with tempfile.TemporaryDirectory(prefix="hm_verify_") as td:
        sess = HardMemorySession(
            {"task_name": "hm_swap_soup_sauce", "eval_seed": 0},
            python=libero_py,
            profile="libero",
        )
        try:
            sess.start_server(Path(td) / "server.log")
            reply = sess.server.call("open", **sess.open_args(), size=512)
            facts = reply["facts"]
            assert facts["task"] == "hm_swap_soup_sauce"
            assert facts["base_task"] == "libero_10_t7"
            assert facts["instruction"] == spec.instruction
            assert facts["horizon"] == 1000
            obs = sess.server.call("observe", cams=["agentview", "wrist"])["obs"]
            for cam in ("agentview", "wrist"):
                img = obs["images"][cam]
                dep = obs["depth"][cam]
                print(f"  IPC rendered {cam}: rgb={img.shape}/{img.dtype}, depth={dep.shape}/{dep.dtype}")
            print("  IPC facts verified:", facts["task"], "| horizon=", facts["horizon"], "| base=", facts["base_task"])
        finally:
            sess.close()


if __name__ == "__main__":
    test_unit_physics()
    test_ipc_session()
    print("ALL HARDMEMORY CHECKS PASSED!")
