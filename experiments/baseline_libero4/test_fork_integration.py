#!/usr/bin/env python3
"""CPU-only integration tests for Fork-GRPO inside ``experiments/baseline_libero4/``:
  1. Prefix-masking accuracy in ``online_grpo_libero4.build_trajectory_inputs`` (no GPU needed)
  2. ``classify_fork_category``, ``ForkStatsTracker`` persistence/resume, and ``write_progress_md``
  3. True cross-process snapshot/restore round-trip (Subprocess A exports ``fork_snaps.pkl``,
     Subprocess B restores in a fresh ``LiberoSession(profile='libero')`` + fresh ``Kernel``)
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(os.environ.get("MINIRUA_ROOT", Path(__file__).resolve().parents[2]))
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fork_utils import (
    ALL_FORK_CATEGORIES,
    ForkStatsTracker,
    classify_fork_category,
    select_fork_candidates_from_meta,
)


class _MockTokenizer:
    VOCAB = {
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "system": 3,
        "user": 4,
        "assistant": 5,
        "tool": 6,
        "\n": 7,
        "<think>": 8,
        "</think>": 9,
        "T0": 10,
        "T1": 11,
        "T2": 12,
        "T3": 13,
        "U": 14,
        "R": 15,
    }

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.VOCAB[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "assistant\n<think>\n\n</think>\n\n":
            return [5, 7, 8, 7, 7, 9, 7, 7]
        if text == "assistant\n":
            return [5, 7]
        raise ValueError(f"Unexpected encode text: {text!r}")


class _MockProcessor:
    def __init__(self) -> None:
        self.tokenizer = _MockTokenizer()

    def apply_chat_template(
        self,
        hf_msgs: list[dict],
        tools=None,
        tokenize=True,
        enable_thinking=False,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
    ) -> dict[str, torch.Tensor]:
        toks: list[int] = []
        t = _MockTokenizer.VOCAB
        for m in hf_msgs:
            role = m["role"]
            if role == "system":
                toks += [1, 3, 7, 14, 2]
            elif role == "user":
                toks += [1, 4, 7, 14, 2]
            elif role == "tool":
                toks += [1, 6, 7, 15, 2]
            elif role == "assistant":
                tag = str(m.get("content") or "T0")
                toks += [1, 5, 7, 8, 7, 7, 9, 7, 7, t[tag], 2]
        if add_generation_prompt:
            toks += [1, 5, 7]
        return {"input_ids": torch.tensor([toks], dtype=torch.long)}


def test_prefix_masking() -> None:
    print("\n[TEST 1] build_trajectory_inputs shared-prefix loss masking")
    import online_grpo_libero4 as grpo

    proc = _MockProcessor()
    with tempfile.TemporaryDirectory() as tmp:
        ep_dir = Path(tmp) / "ep0"
        t_dir = ep_dir / "00001"
        t_dir.mkdir(parents=True)
        req = {
            "tools": [],
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "card"},
                {"role": "assistant", "content": "T0"},
                {"role": "tool", "content": "ok"},
                {"role": "assistant", "content": "T1"},
                {"role": "tool", "content": "ok"},
                {"role": "assistant", "content": "T2"},
                {"role": "tool", "content": "ok"},
            ],
        }
        resp = {"choices": [{"message": {"role": "assistant", "content": "T3"}}], "usage": {}}
        (t_dir / "request.json").write_text(json.dumps(req))
        (t_dir / "response.json").write_text(json.dumps(resp))

        def _masked_tags(inp, mask):
            ids = inp["input_ids"][0].tolist()
            return [ids[i] for i, m in enumerate(mask.tolist()) if m and ids[i] in (10, 11, 12, 13)]

        # 1a. prefix_mask_turns=0 -> all 4 assistant turns trained
        inp0, mask0 = grpo.build_trajectory_inputs(proc, ep_dir, max_seq_len=500, prefix_mask_turns=0)
        assert _masked_tags(inp0, mask0) == [10, 11, 12, 13], _masked_tags(inp0, mask0)

        # 1b. prefix_mask_turns=2 -> turns 0,1 masked; turns 2,3 trained
        inp2, mask2 = grpo.build_trajectory_inputs(proc, ep_dir, max_seq_len=500, prefix_mask_turns=2)
        assert _masked_tags(inp2, mask2) == [12, 13], _masked_tags(inp2, mask2)

        # 1c. Truncation: drop turn 0 (header=10 toks, each turn=16 toks -> 3 turns = 58 toks, 4 turns = 74 toks)
        inp_tr, mask_tr = grpo.build_trajectory_inputs(proc, ep_dir, max_seq_len=60, prefix_mask_turns=2)
        # Remaining turns are [T1, T2, T3]; dropped_head=1 => mask first remaining (T1), train [T2, T3]
        assert _masked_tags(inp_tr, mask_tr) == [12, 13], _masked_tags(inp_tr, mask_tr)
    print("  PASS: Prefix masking exact under full and truncated trajectories.")


def test_fork_stats_and_progress_md() -> None:
    print("\n[TEST 2] classify_fork_category, ForkStatsTracker & write_progress_md")
    import online_grpo_libero4 as grpo

    assert classify_fork_category(0, "forward", "bddl_subgoal_progress") == "rescue_subgoal_milestone"
    assert classify_fork_category(0, "forward", "verified_grasp") == "rescue_grasp_milestone"
    assert classify_fork_category(0, "rollback", "not_found_turn1") == "rescue_rollback"
    assert classify_fork_category(1, "forward", "bddl_subgoal_progress") == "forward_subgoal_milestone"
    assert classify_fork_category(1, "forward", "success_verified_grasp") == "forward_hindsight_grasp"
    assert classify_fork_category(1, "forward", "success_midpoint") == "forward_hindsight_midpoint"

    # Metadata selection check
    roots = [
        {
            "ep_tag": "r0", "success": False, "snap_file": "/tmp/a.pkl",
            "first_subgoal_snap_meta": {"snap_id": 1, "turn": 8, "step": 182},
            "rollback_before_failure_snap_meta": {"snap_id": 2, "turn": 4, "step": 75},
            "rollback_reason": "not_found", "subgoal_done_max": 2, "max_step_before_failure": 75,
        }
    ]
    cands = select_fork_candidates_from_meta(roots, horizon=520, min_remaining_steps=150, fork_strategy="both")
    assert [c["name"] for c in cands] == ["fork_after_verified_subgoal_progress", "rollback_before_not_found"]

    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        tracker = ForkStatsTracker(run_dir)
        tracker.start_step(0)
        c_rb = tracker.record_trigger(
            step=0, task="libero_10_t8", seed=20, w_tag="full",
            root_ok=0, root_n=8, candidate=cands[1],
            fork_ok=1, fork_n=8, fork_valid=True, elapsed_s=62.5,
        )
        tracker.record_trajs_used(c_rb, 8)
        st0 = tracker.finish_step()
        assert st0["triggers"] == 1 and st0["valid"] == 1 and st0["rescued"] == 1

        # Simulate --resume reload
        tracker2 = ForkStatsTracker(run_dir)
        assert tracker2.load_if_exists()
        assert tracker2.cum_triggers == 1 and tracker2.cum_rescued_groups == 1
        assert tracker2.by_category["rescue_rollback"]["trajs_used"] == 8
        assert set(ALL_FORK_CATEGORIES).issubset(tracker2.by_category.keys())

        # Verify fork_events.jsonl & progress.md rendering
        ev_lines = (run_dir / "fork_events.jsonl").read_text().strip().splitlines()
        assert len(ev_lines) == 1
        row = {
            "step": 0, "policy": "lora_step_0001", "train_success": 0.125, "train_ok": 1, "train_n": 8,
            "valid_groups": 1, "total_gen_groups": 1, "gen_batches": 1, "used_trajs": 8,
            "fork_enabled": True, "fork_triggers": 1, "fork_valid": 1, "fork_rescued": 1,
            "avg_turns": 12.0, "loss": 0.01, "grad_norm": 0.1,
            "downweighted_states": 0, "skipped_total": 0, "step_seconds": 100.0,
        }
        grpo.write_progress_md(run_dir, "Test Run", [row], fork_tracker=tracker2, fork_enabled=True)
        md = (run_dir / "progress.md").read_text()
        assert "## Fork-GRPO Cumulative Breakdown" in md
        assert "`rescue_rollback` | 1 | 1 | 1 | 8" in md
        assert "1/1\\|1" in md
    print("  PASS: Categorization, metadata selection, persistence/resume & progress.md verified.")


def test_cross_process_snapshot_roundtrip() -> None:
    print("\n[TEST 3] Cross-process snapshot/restore round-trip (two separate LiberoSession subprocesses)")
    harness_py = str(ROOT / "work/envs/harness/bin/python")
    mesa = str(ROOT / "work/envs/mesa")
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": "", "MUJOCO_EGL_DEVICE_ID": "0", "LD_LIBRARY_PATH": f"{mesa}/lib",
        "RUA_HARNESS_CPU_RENDER": "1",
        "__EGL_VENDOR_LIBRARY_FILENAMES": f"{mesa}/share/glvnd/egl_vendor.d/50_mesa.json",
        "LIBGL_DRIVERS_PATH": f"{mesa}/lib/dri", "GALLIUM_DRIVER": "llvmpipe", "LIBGL_ALWAYS_SOFTWARE": "1",
        "LIBERO_CONFIG_PATH": str(ROOT / "work/envs/libero/etc/libero"),
        "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
        "PYTHONPATH": f"{ROOT}:{ROOT / 'harness/src'}:{ROOT / 'experiments/fork_grpo_poc'}:{BASE_DIR}",
        "OPENAI_API_KEY": "dummy", "HF_HUB_OFFLINE": "1", "PYTHONNOUSERSITE": "1", "MINIRUA_ROOT": str(ROOT),
    })

    with tempfile.TemporaryDirectory() as tmp:
        pkl_path = Path(tmp) / "fork_snaps.pkl"
        rec_a = Path(tmp) / "rec_a"
        rec_b = Path(tmp) / "rec_b"

        code_a = f"""
import pickle, numpy as np
from pathlib import Path
from fork_rollout_cli import GatewayForkEpisode
from rua_harness.benches.libero.session import LiberoSession
from rua_harness.runtime.episode import Settings

s = LiberoSession({{"task_name": "libero_10_t6", "eval_seed": 20}}, python={str(ROOT / 'work/envs/libero/bin/python')!r}, size=512, profile="libero")
cfg = Settings(api="openai", api_base="http://127.0.0.1:1/v1", model="m", sam3_url="", api_key_file="")
ep = GatewayForkEpisode(s, cfg, Path({str(rec_a)!r}), temperature=0.7)
ep._setup()
try:
    ep.kernel.run("xs = [1, 2]; pt = np.array([0.4, 0.2, 0.1])")
    s.call("gripper", opening=0.0)
    s.call("wait", n=15)
    s.host.asked = (15.0, -30.0, 0.0)
    s.host.holding = True
    snap = ep.capture_snapshot(3)
    snap["kernel_vars"] = ep.export_kernel_vars(int(snap["snap_id"]))
    assert set(snap["kernel_vars"].keys()) == {{"xs", "pt"}}, snap["kernel_vars"].keys()
    with open({str(pkl_path)!r}, "wb") as f:
        pickle.dump({{"test_snap": snap}}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("EXPORT_OK", snap["step"], len(snap["sim_snap"]["sim"].get("subgoals") or []))
finally:
    ep._wrap_up()
"""
        proc_a = subprocess.run([harness_py, "-c", code_a], env=env, capture_output=True, text=True, timeout=180)
        assert proc_a.returncode == 0, f"Subprocess A failed:\n{proc_a.stdout}\n{proc_a.stderr}"
        assert "EXPORT_OK" in proc_a.stdout, proc_a.stdout

        export_line = [ln for ln in proc_a.stdout.splitlines() if ln.startswith("EXPORT_OK")][-1]
        expected_step = int(export_line.split()[1])
        assert expected_step > 0

        code_b = f"""
import pickle, numpy as np
from pathlib import Path
from fork_rollout_cli import GatewayForkEpisode
from rua_harness.benches.libero.session import LiberoSession
from rua_harness.runtime.episode import Settings

with open({str(pkl_path)!r}, "rb") as f:
    snap = pickle.load(f)["test_snap"]

s = LiberoSession({{"task_name": "libero_10_t6", "eval_seed": 20}}, python={str(ROOT / 'work/envs/libero/bin/python')!r}, size=512, profile="libero")
cfg = Settings(api="openai", api_base="http://127.0.0.1:1/v1", model="m", sam3_url="", api_key_file="")
ep = GatewayForkEpisode(s, cfg, Path({str(rec_b)!r}), temperature=0.9, use_request_temp=True)
ep._setup()
try:
    ep.restore_cross_process_snapshot(snap)
    assert ep.session.step == {expected_step}, f"step mismatch: {{ep.session.step}}"
    assert ep.turns == 3
    assert s.host.asked == (15.0, -30.0, 0.0), s.host.asked
    assert s.host.holding is True
    assert s.host._views is None
    views = s.host.views()
    assert views["agentview"].image.shape[:2] == (512, 512)
    assert views["wrist"].image.shape[:2] == (512, 512)
    r = ep.kernel.run("print(xs, list(np.round(pt, 3)))")
    assert "[1, 2] [np.float64(0.4), np.float64(0.2), np.float64(0.1)]" in r.output or "[1, 2] [0.4, 0.2, 0.1]" in r.output, r.output
    s_check = s.call("snapshot")
    assert len(s_check["sim"].get("subgoals") or []) == len(snap["sim_snap"]["sim"].get("subgoals") or [])
    print("RESTORE_OK", ep.session.step, r.output.strip())
finally:
    ep._wrap_up()
"""
        proc_b = subprocess.run([harness_py, "-c", code_b], env=env, capture_output=True, text=True, timeout=180)
        assert proc_b.returncode == 0, f"Subprocess B failed:\n{proc_b.stdout}\n{proc_b.stderr}"
        assert "RESTORE_OK" in proc_b.stdout, proc_b.stdout
        print(" ", proc_b.stdout.strip().splitlines()[-1])
    print("  PASS: Cross-process snapshot/restore (MuJoCo + ArmHost + 512x512 + Kernel) verified.")


def main() -> None:
    test_prefix_masking()
    test_fork_stats_and_progress_md()
    test_cross_process_snapshot_roundtrip()
    print("\nALL FORK-GRPO INTEGRATION TESTS PASSED.")


if __name__ == "__main__":
    main()
