#!/usr/bin/env python3
"""Minimal Fork-GRPO feasibility PoC on LIBERO-10 (libero_10_t8).

Reuses Fast-RUA's native LiberoSession, Episode, Conversation, Records, and Kernel.
Compares:
  - Root group (step=0, K rollouts, temperature=0.8)
  - Fork group(s) (snapshot at first grasp / mid-episode / first BLOCKED, K rollouts, temperature=0.8)
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path("/pfs/slfan/SIDAZHU/MiniRUA")
if str(ROOT / "harness" / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "harness" / "src"))

from rua_harness.benches.libero.session import LiberoSession
from rua_harness.runtime.episode import Episode, PICTURES_PER_TURN, Settings
from rua_harness.runtime.records import Records


class ForkEpisode(Episode):
    """Subclass of native Episode adding snapshot/restore + temperature sampling."""

    def __init__(self, session, settings: Settings, result_dir: Path, temperature: float = 0.8):
        super().__init__(session, settings, result_dir)
        self.temperature = temperature
        self.events: list[dict[str, Any]] = []
        orig_event = self.rec.event

        def _tap_event(ev: dict[str, Any]) -> None:
            self.events.append(ev)
            orig_event(ev)

        self.rec.event = _tap_event  # type: ignore[method-assign]

    def _ask_with_temp(self) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        url = f"{self.s.api_base.rstrip('/')}/chat/completions"
        messages = self.conv.wire(self.s.history_turns, self.s.keep_start_pictures, None)
        payload = {
            "model": self.s.model,
            "messages": messages,
            "tools": self.tools,
            "tool_choice": "auto",
            "max_tokens": self.s.max_tokens,
            "temperature": self.temperature,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.s.api_key()}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.s.request_timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            raise RuntimeError(f"HTTP {e.code} {e.reason}: {body}") from e
        msg = data["choices"][0]["message"]
        text = msg.get("content") or ""
        calls = msg.get("tool_calls") or []
        return text, calls, data.get("usage") or {}

    def _save_kernel_vars(self) -> None:
        code = (
            "import copy as _cp\n"
            "_FORK_SAVED_NS = {}\n"
            "for _k, _v in list(globals().items()):\n"
            "    if _k.startswith('_') or _k in ('robot', 'np', 'numpy', 'math', 'json', 'os', 'sys', 'time', 'print'):\n"
            "        continue\n"
            "    try:\n"
            "        _FORK_SAVED_NS[_k] = _cp.copy(_v)\n"
            "    except Exception:\n"
            "        _FORK_SAVED_NS[_k] = _v\n"
        )
        self.kernel.run(code)

    def _restore_kernel_vars(self) -> None:
        code = (
            "import copy as _cp\n"
            "if '_FORK_SAVED_NS' in globals():\n"
            "    _keep = {'robot', 'np', 'numpy', 'math', 'json', 'os', 'sys', 'time', 'print', '_FORK_SAVED_NS', '_cp'}\n"
            "    for _k in list(globals().keys()):\n"
            "        if not _k.startswith('__') and _k not in _keep:\n"
            "            del globals()[_k]\n"
            "    for _k, _v in _FORK_SAVED_NS.items():\n"
            "        try:\n"
            "            globals()[_k] = _cp.copy(_v)\n"
            "        except Exception:\n"
            "            globals()[_k] = _v\n"
        )
        self.kernel.run(code)

    def capture_snapshot(self, turn: int) -> dict[str, Any]:
        sim_snap = self.session.call("snapshot")
        self._save_kernel_vars()
        # Capture deep copy of Conversation internal state
        conv_state = copy.deepcopy(self.conv.__dict__)
        return {
            "turn": int(turn),
            "step": int(sim_snap["sim"]["steps"]),
            "sim_snap": sim_snap,
            "conv_state": conv_state,
            "cells": int(self.cells),
            "nudges": int(self.s.nudges),
        }

    def restore_snapshot(self, snap: dict[str, Any]) -> None:
        rep = self.session.call("restore", snapshot=snap["sim_snap"])
        self._restore_kernel_vars()
        self.conv.__dict__.clear()
        self.conv.__dict__.update(copy.deepcopy(snap["conv_state"]))
        self.turn_pictures = []
        self.finish = None
        self.turns = int(snap["turn"])
        self.cells = int(snap["cells"])
        self.end = "unknown"
        # Sync ArmSession cached status & clear terminal flags from prior branch
        self.session.finished = False
        self.session.failure = None
        if hasattr(self.session, "status") and isinstance(rep.get("status"), dict):
            self.session.status = dict(rep["status"])
        self.session.status["over"] = False
        self.session.status["success"] = bool(snap["sim_snap"]["sim"].get("success", False))

    def rollout_from_current(self, start_turn: int, record_snaps: bool = False) -> dict[str, Any]:
        t0 = time.monotonic()
        self.turns = int(start_turn)
        self.finish = None
        self.end = "unknown"
        nudges = self.s.nudges
        blocked_count = 0
        empty_close_count = 0
        grasp_ok_seen = False
        first_grasp_snap: dict[str, Any] | None = None
        first_blocked_snap: dict[str, Any] | None = None
        mid_snap: dict[str, Any] | None = None
        snap_trace: list[dict[str, Any]] = []
        err = None

        try:
            while True:
                if self.session.over:
                    self.end = "episode_over"
                    break
                if self.turns >= self.s.max_turns:
                    self.end = "turn_limit"
                    break
                self.conv.trim()
                text, raw_calls, usage = self._ask_with_temp()
                self.turns += 1
                calls = [self._normalise(c, i) for i, c in enumerate(raw_calls)]
                self.conv.assistant(text, calls, None, None)
                if not calls:
                    if nudges <= 0:
                        self.end = "no_tool_call"
                        break
                    nudges -= 1
                    self.conv.user(self.session.nudge_text())
                    continue

                self.turn_pictures = []
                ev_start = len(self.events)
                for call in calls:
                    answer = self._answer(call)
                    if self.session.private_terminal_feedback and self.session.over:
                        self.turn_pictures = []
                        self.end = "episode_over"
                        break
                    self.conv.tool(call["id"], answer)
                if self.end == "episode_over":
                    break

                if self.turn_pictures:
                    pics = self.turn_pictures[-PICTURES_PER_TURN:]
                    skipped = len(self.turn_pictures) - len(pics)
                    intro = "Pictures from robot.look() in this turn" + (
                        f" (the first {skipped} were left out: at most {PICTURES_PER_TURN} per turn)" if skipped else ""
                    )
                    self.conv.user(intro + ":", pics)
                self.session.pictures_shown()

                turn_evs = self.events[ev_start:]
                turn_blocked = False
                turn_grasp_ok = False
                for ev in turn_evs:
                    k = ev.get("kind")
                    if k == "goto" and (ev.get("result") or {}).get("blocked"):
                        blocked_count += 1
                        turn_blocked = True
                    elif k == "gripper" and ev.get("opening") == 0.0:
                        w = (ev.get("result") or {}).get("width")
                        if w is not None and w < 0.005:
                            empty_close_count += 1
                        elif w is not None and w >= 0.005:
                            turn_grasp_ok = True
                            grasp_ok_seen = True

                if self.finish is not None:
                    self.end = "finish"
                    break

                if record_snaps and not self.session.over:
                    snap = self.capture_snapshot(self.turns)
                    snap_trace.append({
                        "turn": self.turns,
                        "step": snap["step"],
                        "blocked": turn_blocked,
                        "grasp_ok": turn_grasp_ok,
                    })
                    if turn_grasp_ok and first_grasp_snap is None:
                        first_grasp_snap = snap
                    if turn_blocked and first_blocked_snap is None:
                        first_blocked_snap = snap
                    if snap["step"] >= 150 and mid_snap is None:
                        mid_snap = snap
        except Exception as exc:
            self.end = "error"
            err = f"{type(exc).__name__}: {exc}"

        st = self.session.status or {}
        succ = bool(st.get("success", False))
        step = int(st.get("step", -1))
        return {
            "success": succ,
            "end": self.end,
            "error": err,
            "turns": self.turns,
            "step": step,
            "seconds": round(time.monotonic() - t0, 1),
            "blocked": blocked_count,
            "empty_close": empty_close_count,
            "grasp_ok_seen": grasp_ok_seen,
            "first_grasp_snap": first_grasp_snap,
            "first_blocked_snap": first_blocked_snap,
            "mid_snap": mid_snap,
            "snap_trace": snap_trace,
        }


def summarize_group(label: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    s = sum(1 for r in rows if r["success"])
    blk = sum(r["blocked"] for r in rows)
    ec = sum(r["empty_close"] for r in rows)
    valid = 0 < s < n
    print(f"\n[{label}] success={s}/{n} ({s/max(n,1)*100:.1f}%) | valid_group={valid} | total_blocked={blk} | total_empty_close={ec}")
    for i, r in enumerate(rows):
        print(
            f"  #{i}: succ={r['success']} end={r['end']} turns={r['turns']} "
            f"step={r['step']} blk={r['blocked']} empty={r['empty_close']} sec={r['seconds']} err={r['error']}"
        )
    return {"label": label, "success": s, "n": n, "valid_group": valid, "blocked": blk, "empty_close": ec, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="libero_10_t8")
    ap.add_argument("--seed", type=int, default=20)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--vllm-url", default="http://127.0.0.1:18082/v1")
    ap.add_argument("--sam3-url", default="http://127.0.0.1:18312")
    ap.add_argument("--model", default="fast-rua-4b")
    ap.add_argument("--libero-python", default="/pfs/slfan/SIDAZHU/MiniRUA/work/envs/libero/bin/python")
    ap.add_argument("--out-dir", default="/pfs/slfan/SIDAZHU/MiniRUA/work/runs/fork_grpo_poc/results")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {"task_name": args.task, "eval_seed": args.seed}
    settings = Settings(
        api="openai",
        api_base=args.vllm_url,
        model=args.model,
        reasoning_effort="",
        max_tokens=2048,
        max_turns=35,
        images_max=14,
        images_low=10,
        sam3_url=args.sam3_url,
        depth_source="sim",
        memory_mode="none",
        oracle_memory=False,
        history_turns=0,
        keep_start_pictures=True,
    )
    session = LiberoSession(info, python=args.libero_python, size=512)
    ep = ForkEpisode(session, settings, out_dir / "rec", temperature=args.temp)
    ep._setup()

    try:
        root_snap0 = ep.capture_snapshot(0)
        print(f"=== Step 1: Root trajectory with snapshot capture ({args.task}, seed={args.seed}, temp={args.temp}) ===", flush=True)
        root0 = ep.rollout_from_current(start_turn=0, record_snaps=True)
        print(f"root0: succ={root0['success']} end={root0['end']} turns={root0['turns']} step={root0['step']} blk={root0['blocked']} empty={root0['empty_close']}", flush=True)
        print("snap_trace:", root0["snap_trace"], flush=True)

        fork_candidates: list[tuple[str, dict[str, Any]]] = []
        if root0["first_grasp_snap"] is not None:
            fork_candidates.append(("fork_after_first_grasp", root0["first_grasp_snap"]))
        if root0["mid_snap"] is not None and all(root0["mid_snap"]["turn"] != s["turn"] for _, s in fork_candidates):
            fork_candidates.append(("fork_mid_step150", root0["mid_snap"]))
        if root0["first_blocked_snap"] is not None and all(root0["first_blocked_snap"]["turn"] != s["turn"] for _, s in fork_candidates):
            fork_candidates.append(("fork_after_first_blocked", root0["first_blocked_snap"]))

        # Root group (K rollouts from step=0)
        print(f"\n=== Step 2: Root group (K={args.k} from step=0) ===", flush=True)
        root_rows = [{k: v for k, v in root0.items() if not k.endswith("_snap") and k != "snap_trace"}]
        for i in range(1, args.k):
            ep.restore_snapshot(root_snap0)
            r = ep.rollout_from_current(start_turn=0, record_snaps=False)
            root_rows.append({k: v for k, v in r.items() if not k.endswith("_snap") and k != "snap_trace"})
            print(f"  root #{i}: succ={r['success']} turns={r['turns']} step={r['step']} blk={r['blocked']} empty={r['empty_close']} sec={r['seconds']} err={r['error']}", flush=True)

        summaries = [summarize_group(f"ROOT ({args.task}, step=0)", root_rows)]

        # Fork groups
        for fname, snap in fork_candidates:
            print(f"\n=== Step 3: Fork group {fname} (turn={snap['turn']}, step={snap['step']}, K={args.k}) ===", flush=True)
            frows = []
            for i in range(args.k):
                ep.restore_snapshot(snap)
                r = ep.rollout_from_current(start_turn=snap["turn"], record_snaps=False)
                frows.append({k: v for k, v in r.items() if not k.endswith("_snap") and k != "snap_trace"})
                print(f"  {fname} #{i}: succ={r['success']} turns={r['turns']} step={r['step']} blk={r['blocked']} empty={r['empty_close']} sec={r['seconds']} err={r['error']}", flush=True)
            summaries.append(summarize_group(f"{fname} (turn={snap['turn']}, step={snap['step']})", frows))

        with open(out_dir / "summary.json", "w") as f:
            json.dump(
                {"task": args.task, "seed": args.seed, "k": args.k, "temp": args.temp, "snap_trace": root0["snap_trace"], "summaries": summaries},
                f,
                indent=2,
            )
        print(f"\nSaved summary to {out_dir / 'summary.json'}", flush=True)
    finally:
        ep._wrap_up()


if __name__ == "__main__":
    main()
