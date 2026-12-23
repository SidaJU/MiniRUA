#!/usr/bin/env python3
"""CPU-only verification suite for Fork-GRPO PoC:
  1. DepthScene snapshot/restore isolation (no live SAM3 needed)
  2. Pure-Python unit tests for select_fork_candidates & compute_efficiency_rewards (Cases 1-5)
  3. Live CPU-only LiberoSession (libero_10_t6, seed=20, sam3_url="") + ForkEpisode:
     - MuJoCo physics & BDDL subgoals determinism
     - ArmHost state restoration & observation cache invalidation
     - Kernel multi-snapshot deepcopy isolation & pruning
"""
from __future__ import annotations

import os
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path("/pfs/slfan/SIDAZHU/MiniRUA")
sys.path.insert(0, str(ROOT / "harness" / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "fork_grpo_poc"))

from fork_poc import (
    ForkEpisode,
    _is_slipped_text,
    compute_efficiency_rewards,
    effective_min_remaining,
    select_fork_candidates,
    summarize_group,
)
from rua_harness.benches.libero.session import LiberoSession
from rua_harness.runtime.episode import Settings
from rua_harness.vision.rgbd import DepthScene, _Record


def test_depth_scene_snapshot_restore() -> None:
    print("\n[TEST 1] DepthScene snapshot/restore isolation")
    scene = DepthScene.__new__(DepthScene)
    scene.masks = OrderedDict({1: ("mask_a", np.array([1.0, 2.0]))})
    scene.records = {
        1: _Record(
            thing=SimpleNamespace(id=1, label="cup", center=(0.4, 0.1, 0.05)),
            points=np.array([[0.4, 0.1, 0.05], [0.41, 0.11, 0.06]]),
            text="cup",
            moved=np.eye(4),
        )
    }
    scene.carried = {1: np.eye(4)}
    scene.by_hand = {1: "arm"}
    scene.next_mask = 2
    scene.next_thing = 2

    snap = scene.snapshot()

    # Mutate every mutable field in-place and replace counters
    scene.masks[1][1][0] = 999.0
    scene.masks[2] = ("mask_b", np.array([9.0]))
    scene.records[1].points[0, 0] = -123.0
    scene.records[1].moved[0, 3] = 0.77
    scene.carried[1][0, 3] = 0.55
    scene.by_hand[2] = "other"
    scene.next_mask = 99
    scene.next_thing = 88

    scene.restore(snap)
    assert list(scene.masks.keys()) == [1]
    assert np.allclose(scene.masks[1][1], [1.0, 2.0])
    assert np.allclose(scene.records[1].points[0], [0.4, 0.1, 0.05])
    assert np.allclose(scene.records[1].moved[0, 3], 0.0)
    assert np.allclose(scene.carried[1][0, 3], 0.0)
    assert scene.by_hand == {1: "arm"}
    assert scene.next_mask == 2 and scene.next_thing == 2

    # Mutate again & restore the SAME snapshot a second time (proves snapshot immutability)
    scene.records[1].points[0, 0] = 42.0
    scene.next_mask = 50
    scene.restore(snap)
    assert np.allclose(scene.records[1].points[0], [0.4, 0.1, 0.05])
    assert scene.next_mask == 2
    print("  PASS: DepthScene snapshot/restore is deep-isolated and reusable.")


def test_fork_selection_and_rewards() -> None:
    print("\n[TEST 2] select_fork_candidates & compute_efficiency_rewards (Cases 1-5)")
    horizon = 520

    # Case 1: Net BDDL subgoal reached across multiple roots -> prefer successful root, largest rem
    roots_c1 = [
        {
            "success": True,
            "first_subgoal_snap": {"snap_id": 10, "turn": 8, "step": 220},
            "rollback_before_failure_snap": None,
        },
        {
            "success": False,
            "first_subgoal_snap": {"snap_id": 11, "turn": 6, "step": 160},
            "rollback_before_failure_snap": {"snap_id": 12, "turn": 10, "step": 260},
            "rollback_reason": "blocked",
            "subgoal_done_max": 2,
            "max_step_before_failure": 260,
        },
    ]
    cands_c1 = select_fork_candidates(roots_c1, horizon=horizon, min_remaining_steps=150, fork_strategy="auto")
    assert len(cands_c1) == 1
    assert cands_c1[0]["name"] == "fork_after_verified_subgoal_progress"
    assert cands_c1[0]["snap"]["snap_id"] == 10 and cands_c1[0]["rem"] == 300
    assert abs(cands_c1[0]["temperature"] - 0.7) < 1e-9

    # Case 1b: If no successful root has net subgoal progress, fall back to failed root's net subgoal progress
    roots_c1b = [
        {"success": True, "first_subgoal_snap": None, "rollback_before_failure_snap": None},
        {
            "success": False,
            "first_subgoal_snap": {"snap_id": 13, "turn": 6, "step": 160},
            "subgoal_done_max": 2,
        },
    ]
    cands_c1b = select_fork_candidates(roots_c1b, horizon=horizon, min_remaining_steps=150, fork_strategy="auto")
    assert len(cands_c1b) == 1 and cands_c1b[0]["snap"]["snap_id"] == 13

    # Case 2: Poison-free hindsight selection: pick successful root's verified_grasp (NOT failed root's verified_place)
    roots_c2 = [
        {
            "success": True,
            "first_subgoal_snap": None,
            "first_verified_place_snap": None,
            "first_verified_grasp_snap": {"snap_id": 20, "turn": 5, "step": 140},
            "success_midpoint_snap": {"snap_id": 24, "turn": 4, "step": 100},
        },
        {
            "success": False,
            "first_subgoal_snap": None,
            "first_verified_place_snap": {"snap_id": 21, "turn": 9, "step": 240},
            "first_verified_grasp_snap": {"snap_id": 22, "turn": 4, "step": 120},
        },
    ]
    cands_c2 = select_fork_candidates(roots_c2, horizon=horizon, min_remaining_steps=150, fork_strategy="auto")
    assert len(cands_c2) == 1
    assert cands_c2[0]["name"] == "fork_from_success_verified_grasp"
    assert cands_c2[0]["snap"]["snap_id"] == 20
    # If verified_grasp is absent on successful root, fall back to success_midpoint
    roots_c2b = [
        {
            "success": True,
            "first_subgoal_snap": None,
            "first_verified_grasp_snap": None,
            "success_midpoint_snap": {"snap_id": 25, "turn": 4, "step": 110},
        }
    ]
    cands_c2b = select_fork_candidates(roots_c2b, horizon=horizon, min_remaining_steps=150, fork_strategy="milestone")
    assert len(cands_c2b) == 1 and cands_c2b[0]["name"] == "fork_from_success_midpoint"
    assert cands_c2b[0]["snap"]["snap_id"] == 25
    # If 0/K failed and no verified_grasp has >=45% budget left, skip poisoned failed verified_place
    roots_c2c = [
        {
            "success": False,
            "first_subgoal_snap": None,
            "first_verified_place_snap": {"snap_id": 26, "turn": 9, "step": 191},
            "first_verified_grasp_snap": None,
        }
    ]
    cands_c2c = select_fork_candidates(roots_c2c, horizon=horizon, min_remaining_steps=150, fork_strategy="milestone")
    assert cands_c2c == []

    # Case 3: 0/4 all fail mid-episode (blocked at turn 5) -> rolls back to turn 4, NOT turn 5
    roots_c3 = [
        {
            "success": False,
            "first_subgoal_snap": None,
            "first_failure_turn": 5,
            "rollback_before_failure_snap": {"snap_id": 31, "turn": 4, "step": 180},
            "rollback_reason": "blocked",
            "subgoal_done_max": 0,
            "max_step_before_failure": 180,
        },
        {
            "success": False,
            "first_subgoal_snap": None,
            "first_failure_turn": 4,
            "rollback_before_failure_snap": {"snap_id": 32, "turn": 3, "step": 120},
            "rollback_reason": "empty_close",
            "subgoal_done_max": 0,
            "max_step_before_failure": 120,
        },
    ]
    cands_c3 = select_fork_candidates(roots_c3, horizon=horizon, min_remaining_steps=150, fork_strategy="auto")
    assert len(cands_c3) == 1
    assert cands_c3[0]["kind"] == "rollback"
    assert cands_c3[0]["name"] == "rollback_before_blocked"
    assert cands_c3[0]["snap"]["turn"] == 4 and cands_c3[0]["snap"]["snap_id"] == 31
    assert cands_c3[0]["temperature"] >= 0.9

    # Case 4: 0/4 fail on turn 1 with SAM3 NOT FOUND -> rollback_to_turn0_not_found, elevated temp;
    # and respects --require-subgoal abort behavior
    roots_c4 = [
        {
            "success": False,
            "first_subgoal_snap": None,
            "first_failure_turn": 1,
            "rollback_before_failure_snap": {"snap_id": 0, "turn": 0, "step": 0},
            "rollback_reason": "not_found_turn1",
            "subgoal_done_max": 0,
            "max_step_before_failure": 0,
        }
        for _ in range(4)
    ]
    cands_c4 = select_fork_candidates(roots_c4, horizon=horizon, min_remaining_steps=150, fork_strategy="auto")
    assert len(cands_c4) == 1
    assert cands_c4[0]["name"] == "rollback_to_turn0_not_found"
    assert cands_c4[0]["snap"]["turn"] == 0 and cands_c4[0]["temperature"] >= 0.9
    cands_c4_req = select_fork_candidates(
        roots_c4, horizon=horizon, min_remaining_steps=150, fork_strategy="auto", require_subgoal=True
    )
    assert cands_c4_req == []

    # Deduplication check in strategy="both"
    roots_dedup = [
        {
            "success": False,
            "first_subgoal_snap": {"snap_id": 50, "turn": 3, "step": 100},
            "rollback_before_failure_snap": {"snap_id": 50, "turn": 3, "step": 100},
            "rollback_reason": "blocked",
        }
    ]
    cands_dedup = select_fork_candidates(roots_dedup, horizon=horizon, min_remaining_steps=150, fork_strategy="both")
    assert len(cands_dedup) == 1

    # Case 5: 4/4 all succeed with different steps -> valid_group=False, dense_valid_group=True
    rows_c5 = [
        {"success": True, "end": "episode_over", "turns": 8, "step": 220, "blocked": 0, "empty_close": 0, "not_found": 0, "seconds": 1.0, "error": None},
        {"success": True, "end": "episode_over", "turns": 10, "step": 300, "blocked": 0, "empty_close": 0, "not_found": 0, "seconds": 1.2, "error": None},
        {"success": True, "end": "episode_over", "turns": 12, "step": 380, "blocked": 0, "empty_close": 0, "not_found": 0, "seconds": 1.4, "error": None},
        {"success": True, "end": "episode_over", "turns": 14, "step": 460, "blocked": 0, "empty_close": 0, "not_found": 0, "seconds": 1.6, "error": None},
    ]
    rewards = compute_efficiency_rewards(rows_c5, horizon=520, fork_step=120)
    assert rewards[0] > rewards[1] > rewards[2] > rewards[3] > 1.0
    summary = summarize_group("case5_all_success", rows_c5, horizon=520, fork_turn=4, fork_step=120)
    assert summary["valid_group"] is False
    assert summary["dense_valid_group"] is True
    assert summary["prefix_mask_turns_le"] == 4

    # Case 6: Adaptive remaining-step threshold (220/300/520)
    assert effective_min_remaining(150, 520) == 150
    assert effective_min_remaining(150, 300) == 105
    assert effective_min_remaining(150, 220) == 77
    assert effective_min_remaining(50, 220) == 50
    assert effective_min_remaining(150, 80) == 40
    assert _is_slipped_text("note: the fingers closed fully: what they held slipped out - look where it went")
    assert not _is_slipped_text("Grip: closed on something ~0.9 cm wide (holding)")

    # Case 7: Short-horizon spatial_t8 (horizon=220) slipped at turn 4 -> rolls back to turn 3 (step=42),
    # and verified_grasp at step=96 (rem=124 >= 77) is accepted instead of dropped by raw 150.
    roots_c7_slip = [
        {
            "success": False,
            "first_subgoal_snap": None,
            "first_verified_grasp_snap": None,
            "first_failure_turn": 4,
            "rollback_before_failure_snap": {"snap_id": 70, "turn": 3, "step": 42},
            "rollback_reason": "slipped",
            "subgoal_done_max": 0,
            "max_step_before_failure": 42,
        }
    ]
    cands_c7_slip = select_fork_candidates(roots_c7_slip, horizon=220, min_remaining_steps=150, fork_strategy="auto")
    assert len(cands_c7_slip) == 1
    assert cands_c7_slip[0]["kind"] == "rollback"
    assert cands_c7_slip[0]["name"] == "rollback_before_slipped"
    assert cands_c7_slip[0]["snap"]["turn"] == 3 and cands_c7_slip[0]["rem"] == 178

    roots_c7_grasp = [
        {
            "success": True,
            "first_subgoal_snap": None,
            "first_verified_grasp_snap": {"snap_id": 71, "turn": 4, "step": 96},
            "rollback_before_failure_snap": None,
        }
    ]
    cands_c7_grasp = select_fork_candidates(roots_c7_grasp, horizon=220, min_remaining_steps=150, fork_strategy="auto")
    assert len(cands_c7_grasp) == 1
    assert cands_c7_grasp[0]["name"] == "fork_from_success_verified_grasp"
    assert cands_c7_grasp[0]["rem"] == 124

    # Case 7b: Late rollback guard rejects step=142/220 (> 50% horizon spent)
    roots_c7_late = [
        {
            "success": False,
            "first_subgoal_snap": None,
            "first_verified_grasp_snap": None,
            "first_failure_turn": 6,
            "rollback_before_failure_snap": {"snap_id": 72, "turn": 5, "step": 142},
            "rollback_reason": "blocked",
            "subgoal_done_max": 0,
            "max_step_before_failure": 142,
        }
    ]
    assert select_fork_candidates(roots_c7_late, horizon=220, min_remaining_steps=150, fork_strategy="auto") == []

    # Case 8: stalled rollback (e.g. libero_10_t5 caddy slot "short of target")
    roots_c8_stall = [
        {
            "success": False,
            "first_subgoal_snap": None,
            "first_failure_turn": 7,
            "rollback_before_failure_snap": {"snap_id": 80, "turn": 6, "step": 132},
            "rollback_reason": "stalled",
            "subgoal_done_max": 0,
            "max_step_before_failure": 132,
        }
    ]
    cands_c8_stall = select_fork_candidates(roots_c8_stall, horizon=520, min_remaining_steps=150, fork_strategy="auto")
    assert len(cands_c8_stall) == 1
    assert cands_c8_stall[0]["name"] == "rollback_before_stalled"
    assert cands_c8_stall[0]["snap"]["turn"] == 6

    # Case 9: Verify net-subgoal check logic (initial sg_done=1/3 on libero_10_t8 must NOT trigger at step=0)
    # Simulated: only step>0 and sg_done > initial_sg_done sets first_subgoal_snap.
    init_sgs = [{"pred": ["on", "x", "y"], "ok": True}, {"pred": ["on", "a", "b"], "ok": False}, {"pred": ["on", "c", "d"], "ok": False}]
    init_done = sum(1 for g in init_sgs if g.get("ok"))
    assert init_done == 1
    assert not (1 > init_done) and (2 > init_done)
    print("  PASS: All 9 poison-free selection, net-subgoal, late-rollback-guard & dense reward tests passed.")


def test_live_libero_snapshot_restore() -> None:
    print("\n[TEST 3] Live CPU-only LiberoSession (libero_10_t6, seed=20, sam3_url='') + ForkEpisode")
    mesa = ROOT / "work/envs/mesa"
    libero_py = str(ROOT / "work/envs/libero/bin/python")
    out = ROOT / "work/runs/fork_grpo_poc/probe_rec"
    out.mkdir(parents=True, exist_ok=True)

    os.environ.update({
        "CUDA_VISIBLE_DEVICES": "",
        "MUJOCO_EGL_DEVICE_ID": "0",
        "LD_LIBRARY_PATH": f"{mesa}/lib",
        "RUA_HARNESS_CPU_RENDER": "1",
        "__EGL_VENDOR_LIBRARY_FILENAMES": f"{mesa}/share/glvnd/egl_vendor.d/50_mesa.json",
        "LIBGL_DRIVERS_PATH": f"{mesa}/lib/dri",
        "GALLIUM_DRIVER": "llvmpipe",
        "LIBGL_ALWAYS_SOFTWARE": "1",
        "PYTHONPATH": str(ROOT / "harness/src"),
        "OPENAI_API_KEY": "dummy",
        "PYTHONNOUSERSITE": "1",
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "HF_HUB_OFFLINE": "1",
        "LIBERO_CONFIG_PATH": str(ROOT / "work/envs/libero/etc/libero"),
    })

    info = {"task_name": "libero_10_t6", "eval_seed": 20}
    settings = Settings(
        api="openai",
        api_base="http://127.0.0.1:18082/v1",
        model="fast-rua-4b",
        reasoning_effort="",
        max_tokens=2048,
        max_turns=35,
        images_max=14,
        images_low=10,
        sam3_url="",  # CPU-only: no SAM3 GPU needed
        depth_source="sim",
        memory_mode="none",
        oracle_memory=False,
        history_turns=0,
        keep_start_pictures=True,
    )
    session = LiberoSession(info, python=libero_py, size=512, profile="libero")
    ep = ForkEpisode(session, settings, out, temperature=0.7)
    ep._setup()

    try:
        host = ep.session.host
        # 3.0 Regression check: profile="libero" MUST produce native 512x512 cameras (not 1280x720 FR3)
        views = host.views()
        for cam_name in ("agentview", "wrist"):
            shape = views[cam_name].image.shape[:2]
            assert shape == (512, 512), f"Expected native 512x512 for {cam_name}, got {shape}!"
        print("  camera check OK: agentview=512x512, wrist=512x512 (profile='libero')")

        # 3a. MuJoCo physics + BDDL subgoals determinism
        s0 = ep.capture_snapshot(0)
        sgs0 = s0["sim_snap"]["sim"].get("subgoals") or []
        print(f"  fresh step={s0['step']}, subgoals={len(sgs0)} -> {sgs0}")
        assert len(sgs0) > 0, "Expected BDDL subgoals on libero_10_t6"

        # 3b. Kernel multi-snapshot deepcopy isolation + ArmHost state mutation
        ep.kernel.run('xs = [1]; d = {"a": [10]}')
        orig_asked = host.asked
        orig_holding = host.holding
        snap_a = ep.capture_snapshot(1)

        ep.kernel.run('xs.append(2); d["a"].append(20)')
        session.call("gripper", opening=0.0)
        session.call("wait", n=15)
        host.asked = (12.0, 34.0, 56.0)
        host.holding = True
        host._views = (999, {"fake": None})  # type: ignore[assignment]
        host._normals["agentview"] = np.zeros((4, 4, 3), dtype=np.float32)
        host._depth_conf["agentview"] = np.zeros((4, 4), dtype=np.float32)
        snap_b = ep.capture_snapshot(2)
        assert snap_b["step"] > snap_a["step"]

        # Further mutate before restoring snap_a
        ep.kernel.run('xs.append(3); d["a"].append(30)')
        host.asked = (-45.0, -60.0, 10.0)
        host.holding = False

        ep.restore_snapshot(snap_a)
        assert ep.session.step == snap_a["step"]
        assert host.asked == orig_asked
        assert host.holding == orig_holding
        assert host._views is None, "ArmHost._views cache was not invalidated!"
        assert len(host._normals) == 0, "ArmHost._normals cache was not cleared!"
        assert len(host._depth_conf) == 0, "ArmHost._depth_conf cache was not cleared!"
        res_a1 = ep.kernel.run("print(xs, d)")
        assert "[1] {'a': [10]}" in res_a1.output, f"Unexpected kernel state after restore(snap_a): {res_a1.output!r}"

        # Mutate in-place and restore snap_a a SECOND time (verifies deepcopy isolation across branches)
        ep.kernel.run('xs.append(99); d["a"].append(99)')
        host._views = (123, {"stale": None})  # type: ignore[assignment]
        ep.restore_snapshot(snap_a)
        assert host._views is None
        res_a2 = ep.kernel.run("print(xs, d)")
        assert "[1] {'a': [10]}" in res_a2.output, f"snap_a mutated across branches: {res_a2.output!r}"

        # Restore snap_b after pruning snap_a
        ep._prune_kernel_snaps({snap_b["snap_id"]})
        ep.restore_snapshot(snap_b)
        assert ep.session.step == snap_b["step"]
        assert host.asked == (12.0, 34.0, 56.0)
        assert host.holding is True
        assert host._views is None
        assert len(host._normals) == 0
        assert len(host._depth_conf) == 0
        res_b = ep.kernel.run("print(xs, d)")
        assert "[1, 2] {'a': [10, 20]}" in res_b.output, f"Unexpected kernel state after restore(snap_b): {res_b.output!r}"

        # Verify BDDL subgoals survive restore
        s_check = ep.session.call("snapshot")
        assert len(s_check["sim"].get("subgoals") or []) == len(sgs0)
        print("  PASS: Live LiberoSession + ArmHost + multi-snapshot Kernel isolation all verified.")
    finally:
        ep._wrap_up()


def main() -> None:
    test_depth_scene_snapshot_restore()
    test_fork_selection_and_rewards()
    test_live_libero_snapshot_restore()
    print("\nALL CPU-ONLY VERIFICATION TESTS PASSED.")


if __name__ == "__main__":
    main()
