#!/usr/bin/env python3
"""Fork-GRPO feasibility PoC on LIBERO-10.

Reuses Fast-RUA's native LiberoSession, ArmHost, DepthScene, Episode, Conversation, Records, and Kernel.
Features:
  - Full deterministic snapshot/restore across MuJoCo physics, ArmHost caches/state, DepthScene,
    multi-snapshot deepcopy-isolated Kernel namespace, and Conversation state.
  - Dual-trigger forking:
      1) Forward milestone forks (BDDL subgoal if available; else verified_place / verified_grasp / release / grasp)
      2) Rollback-before-failure forks (rewinds strictly before the first physical failure or pre-progress
         perception NOT FOUND miss, with elevated exploration temperature)
  - Dense step-efficiency reward diagnostics + prefix-mask boundary (turns <= fork_turn).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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

_NOT_FOUND_MARKERS = ("not found", "notfound")
_SLIPPED_MARKERS = ("slipped out",)


def effective_min_remaining(min_remaining_steps: int, horizon: int, ratio: float = 0.35) -> int:
    """Scale remaining-step threshold to short-horizon suites (e.g. 520->150, 300->105, 220->77)."""
    return min(int(min_remaining_steps), max(40, int(round(float(ratio) * int(horizon)))))

FORWARD_MILESTONE_ORDER: tuple[tuple[str, str, str], ...] = (
    ("first_subgoal_snap", "fork_after_verified_subgoal1", "bddl_subgoal"),
    ("first_verified_place_snap", "fork_after_verified_place", "verified_place"),
    ("first_verified_grasp_snap", "fork_after_verified_grasp", "verified_grasp"),
    ("first_release_snap", "fork_after_first_object_placed", "release_after_grasp"),
    ("first_grasp_snap", "fork_after_first_grasp", "grasp_ok"),
)


def compute_efficiency_rewards(
    rows: list[dict[str, Any]],
    horizon: int,
    fork_step: int = 0,
) -> list[float]:
    """Binary success plus a small remaining-step efficiency bonus to break all-success ties."""
    denom = max(1, int(horizon) - int(fork_step))
    rewards: list[float] = []
    for r in rows:
        if r.get("success"):
            step = max(0, int(r.get("step", horizon)))
            rem = max(0, int(horizon) - step)
            rewards.append(round(1.0 + 0.2 * (rem / denom), 6))
        else:
            rewards.append(0.0)
    return rewards


def _best_rem_entry(
    runs: list[dict[str, Any]],
    key: str,
    horizon: int,
    min_remaining_steps: int,
) -> dict[str, Any] | None:
    """Return the snapshot for ``key`` with the largest remaining step budget (>= min_remaining_steps)."""
    best: dict[str, Any] | None = None
    best_rem = -1
    for r in runs:
        snap = r.get(key)
        if snap is None:
            continue
        rem = int(horizon) - int(snap["step"])
        if rem >= int(min_remaining_steps) and rem > best_rem:
            best = snap
            best_rem = rem
    return best


def select_fork_candidates(
    root_runs: list[dict[str, Any]],
    *,
    horizon: int,
    min_remaining_steps: int,
    fork_strategy: str = "auto",
    require_subgoal: bool = False,
    base_temp: float = 0.7,
    fork_temp: float | None = None,
) -> list[dict[str, Any]]:
    """Select forward-milestone and/or rollback-before-failure fork candidates (pure & unit-testable)."""
    eff_strategy = "subgoal" if require_subgoal else str(fork_strategy).strip().lower()
    if eff_strategy not in ("auto", "subgoal", "milestone", "rollback", "both"):
        raise ValueError(f"Unsupported fork_strategy: {fork_strategy!r}")

    eff_min_rem = effective_min_remaining(min_remaining_steps, horizon)
    fwd_temp = float(fork_temp) if fork_temp is not None else float(base_temp)
    rb_temp = float(fork_temp) if fork_temp is not None else max(float(base_temp), 0.9)

    candidates: list[dict[str, Any]] = []
    seen_snap_ids: set[Any] = set()

    def _add(name: str, kind: str, reason: str, snap: dict[str, Any], temp: float) -> None:
        sid = snap.get("snap_id")
        if sid is not None and sid in seen_snap_ids:
            return
        if sid is not None:
            seen_snap_ids.add(sid)
        candidates.append({
            "name": name,
            "kind": kind,
            "reason": reason,
            "snap": snap,
            "temperature": float(temp),
            "rem": int(horizon) - int(snap["step"]),
        })

    # 1. Poison-free forward anchor selection
    succ_runs = [r for r in root_runs if r.get("success")]
    fwd_found = False
    if eff_strategy in ("auto", "subgoal", "milestone", "both"):
        # Priority 1: Verified net BDDL subgoal progress (sg_done > sg_init); prefer successful roots.
        sg_snap = _best_rem_entry(succ_runs, "first_subgoal_snap", horizon, eff_min_rem)
        if sg_snap is None:
            sg_snap = _best_rem_entry(root_runs, "first_subgoal_snap", horizon, eff_min_rem)
        if sg_snap is not None:
            _add("fork_after_verified_subgoal_progress", "forward", "bddl_subgoal_progress", sg_snap, fwd_temp)
            fwd_found = True

        # Priority 2: Hindsight clean-prefix from successful roots (never poisoned).
        if not fwd_found and eff_strategy != "subgoal" and succ_runs:
            for key, name, reason in (
                ("first_verified_grasp_snap", "fork_from_success_verified_grasp", "success_verified_grasp"),
                ("success_midpoint_snap", "fork_from_success_midpoint", "success_midpoint"),
            ):
                snap = _best_rem_entry(succ_runs, key, horizon, eff_min_rem)
                if snap is not None:
                    _add(name, "forward", reason, snap, fwd_temp)
                    fwd_found = True
                    break

        # Priority 3: Fallback when 0/K root succeeded — only clean lifted hold with >=45% budget left.
        if not fwd_found and eff_strategy != "subgoal" and not succ_runs:
            safe_rem = max(eff_min_rem, int(round(0.45 * int(horizon))))
            vg_snap = _best_rem_entry(root_runs, "first_verified_grasp_snap", horizon, safe_rem)
            if vg_snap is not None:
                _add("fork_after_verified_grasp", "forward", "verified_grasp", vg_snap, fwd_temp)
                fwd_found = True

    # 2. Rollback-before-failure candidate (only when <=50% horizon spent, >=50% remaining)
    all_failed = not succ_runs
    want_rollback = eff_strategy in ("rollback", "both") or (
        eff_strategy == "auto" and (not fwd_found or all_failed)
    )
    if want_rollback and not require_subgoal:
        max_rb_step = int(round(0.50 * int(horizon)))
        rb_pool: list[tuple[tuple[int, int, int, int, int], dict[str, Any], dict[str, Any]]] = []
        for r in root_runs:
            if r.get("success"):
                continue
            snap = r.get("rollback_before_failure_snap")
            if snap is None:
                continue
            s_step = int(snap["step"])
            rem = int(horizon) - s_step
            if rem < eff_min_rem or s_step > max_rb_step:
                continue
            score = (
                int(r.get("subgoal_done_max", 0)),
                int(bool(r.get("verified_place_seen"))),
                int(bool(r.get("verified_grasp_seen"))),
                int(r.get("max_step_before_failure", -1)),
                rem,
            )
            rb_pool.append((score, r, snap))
        if rb_pool:
            rb_pool.sort(key=lambda x: x[0], reverse=True)
            _, best_run, rb_snap = rb_pool[0]
            reason = str(best_run.get("rollback_reason") or "failure")
            rb_turn = int(rb_snap["turn"])
            base_reason = reason.replace("_turn1", "") if rb_turn == 0 else reason
            name = f"rollback_to_turn0_{base_reason}" if rb_turn == 0 else f"rollback_before_{reason}"
            _add(name, "rollback", reason, rb_snap, rb_temp)

    return candidates


def _is_not_found_text(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in _NOT_FOUND_MARKERS)


def _is_slipped_text(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in _SLIPPED_MARKERS)


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


class ForkEpisode(Episode):
    """Subclass of native Episode adding full snapshot/restore + temperature sampling + dual-trigger tracing."""

    def __init__(self, session, settings: Settings, result_dir: Path, temperature: float = 0.7):
        super().__init__(session, settings, result_dir)
        self.temperature = float(temperature)
        self._snap_seq = 0
        self.events: list[dict[str, Any]] = []
        orig_event = self.rec.event

        def _tap_event(ev: dict[str, Any]) -> None:
            self.events.append(ev)
            orig_event(ev)

        self.rec.event = _tap_event  # type: ignore[method-assign]

    def _get_tcp_xyz(self) -> tuple[float, float, float] | None:
        host = getattr(self.session, "host", None)
        if host is None or not hasattr(host, "_tcp"):
            return None
        try:
            p = host._tcp()[:3, 3]
            return (float(p[0]), float(p[1]), float(p[2]))
        except Exception:
            return None

    def _ask_with_temp(self, temperature: float | None = None) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        temp = self.temperature if temperature is None else float(temperature)
        url = f"{self.s.api_base.rstrip('/')}/chat/completions"
        messages = self.conv.wire(self.s.history_turns, self.s.keep_start_pictures, None)
        payload = {
            "model": self.s.model,
            "messages": messages,
            "tools": self.tools,
            "tool_choice": "auto",
            "max_tokens": self.s.max_tokens,
            "temperature": temp,
            "chat_template_kwargs": {"enable_thinking": False},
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

    def _save_kernel_vars(self, snap_id: int) -> None:
        sid = int(snap_id)
        code = (
            "import copy as _cp\n"
            "if '_FORK_SAVED_NS' not in globals() or not isinstance(globals()['_FORK_SAVED_NS'], dict):\n"
            "    _FORK_SAVED_NS = {}\n"
            "_skip = {'robot', 'np', 'numpy', 'math', 'json', 'os', 'sys', 'time', 'print', "
            "'_FORK_SAVED_NS', '_cp', '_skip', '_bucket', '_k', '_v', '_snap_id'}\n"
            "_bucket = {}\n"
            "for _k, _v in list(globals().items()):\n"
            "    if _k.startswith('__') or _k.startswith('_FORK_') or _k in _skip:\n"
            "        continue\n"
            "    if _k.startswith('_'):\n"
            "        continue\n"
            "    try:\n"
            "        _bucket[_k] = _cp.deepcopy(_v)\n"
            "    except Exception:\n"
            "        try:\n"
            "            _bucket[_k] = _cp.copy(_v)\n"
            "        except Exception:\n"
            "            _bucket[_k] = _v\n"
            f"_FORK_SAVED_NS[{sid}] = _bucket\n"
        )
        self.kernel.run(code)

    def _restore_kernel_vars(self, snap_id: int) -> None:
        sid = int(snap_id)
        code = (
            "import copy as _cp\n"
            f"_snap_id = {sid}\n"
            "if '_FORK_SAVED_NS' in globals() and _snap_id in _FORK_SAVED_NS:\n"
            "    _keep = {'robot', 'np', 'numpy', 'math', 'json', 'os', 'sys', 'time', 'print', "
            "'_FORK_SAVED_NS', '_cp', '_keep', '_snap_id', '_bucket', '_k', '_v'}\n"
            "    for _k in list(globals().keys()):\n"
            "        if not _k.startswith('__') and _k not in _keep:\n"
            "            del globals()[_k]\n"
            "    _bucket = _FORK_SAVED_NS[_snap_id]\n"
            "    for _k, _v in _bucket.items():\n"
            "        try:\n"
            "            globals()[_k] = _cp.deepcopy(_v)\n"
            "        except Exception:\n"
            "            try:\n"
            "                globals()[_k] = _cp.copy(_v)\n"
            "            except Exception:\n"
            "                globals()[_k] = _v\n"
        )
        self.kernel.run(code)

    def _prune_kernel_snaps(self, keep_ids: set[int]) -> None:
        ids_lit = sorted(int(i) for i in keep_ids)
        code = (
            "if '_FORK_SAVED_NS' in globals() and isinstance(globals()['_FORK_SAVED_NS'], dict):\n"
            f"    _keep_ids = set({ids_lit!r})\n"
            "    for _sid in list(_FORK_SAVED_NS.keys()):\n"
            "        if _sid not in _keep_ids:\n"
            "            del _FORK_SAVED_NS[_sid]\n"
        )
        self.kernel.run(code)

    def capture_snapshot(self, turn: int) -> dict[str, Any]:
        sim_snap = self.session.call("snapshot")
        snap_id = self._snap_seq
        self._snap_seq += 1
        self._save_kernel_vars(snap_id)
        host = getattr(self.session, "host", None)
        host_snap = host.snapshot() if host is not None and hasattr(host, "snapshot") else None
        conv_state = copy.deepcopy(self.conv.__dict__)
        return {
            "snap_id": int(snap_id),
            "turn": int(turn),
            "step": int(sim_snap["sim"]["steps"]),
            "sim_snap": sim_snap,
            "host_snap": host_snap,
            "conv_state": conv_state,
            "cells": int(self.cells),
            "nudges": int(self.s.nudges),
        }

    def restore_snapshot(self, snap: dict[str, Any]) -> None:
        rep = self.session.call("restore", snapshot=snap["sim_snap"])
        host = getattr(self.session, "host", None)
        if host is not None and snap.get("host_snap") is not None and hasattr(host, "restore"):
            host.restore(snap["host_snap"])
        self._restore_kernel_vars(int(snap["snap_id"]))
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

    def rollout_from_current(
        self,
        start_turn: int,
        record_snaps: bool = False,
        min_remaining_steps: int = 150,
        initial_snap: dict[str, Any] | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        self.turns = int(start_turn)
        self.finish = None
        self.end = "unknown"
        nudges = self.s.nudges
        horizon = int((self.session.status or {}).get("horizon") or 520)
        eff_min_rem = effective_min_remaining(min_remaining_steps, horizon)
        blocked_count = 0
        stalled_count = 0
        slipped_count = 0
        empty_close_count = 0
        not_found_count = 0
        grasp_ok_seen = False
        verified_grasp_seen = False
        release_after_grasp_seen = False
        verified_place_seen = False
        holding_now = False
        verified_grasp_in_hold = False
        grasp_tcp: tuple[float, float, float] | None = None
        consec_stagnant = 0

        first_subgoal_snap: dict[str, Any] | None = None
        first_verified_place_snap: dict[str, Any] | None = None
        first_verified_grasp_snap: dict[str, Any] | None = None
        first_release_snap: dict[str, Any] | None = None
        first_grasp_snap: dict[str, Any] | None = None
        first_blocked_snap: dict[str, Any] | None = None
        mid_snap: dict[str, Any] | None = None

        turn_snaps: dict[int, dict[str, Any]] = {}
        if record_snaps and initial_snap is not None:
            turn_snaps[int(start_turn)] = initial_snap

        first_action_fail: tuple[int, str, bool] | None = None  # (turn, reason, had_progress_before)
        first_pre_progress_not_found: tuple[int, str] | None = None
        first_soft_fail: tuple[int, str] | None = None

        init_sgs = ((initial_snap or {}).get("sim_snap") or {}).get("sim", {}).get("subgoals") or []
        initial_sg_done = sum(1 for g in init_sgs if g.get("ok"))
        initial_sg_tot = len(init_sgs)
        snap_trace: list[dict[str, Any]] = []
        subgoal_done_max = initial_sg_done
        subgoal_total = initial_sg_tot
        err = None

        try:
            while True:
                if self.session.over:
                    self.end = "episode_over"
                    break
                if self.turns >= self.s.max_turns:
                    self.end = "turn_limit"
                    break
                step_before_turn = int((self.session.status or {}).get("step") or 0)
                had_progress_before_turn = (
                    subgoal_done_max > initial_sg_done
                    or verified_grasp_seen
                    or verified_place_seen
                    or grasp_ok_seen
                )
                self.conv.trim()
                text, raw_calls, _usage = self._ask_with_temp(temperature=temperature)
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
                turn_not_found = False
                turn_slipped = False
                for call in calls:
                    answer = self._answer(call)
                    if _is_not_found_text(answer):
                        turn_not_found = True
                    if _is_slipped_text(answer):
                        turn_slipped = True
                    if self.session.private_terminal_feedback and self.session.over:
                        self.turn_pictures = []
                        self.end = "episode_over"
                        break
                    self.conv.tool(call["id"], answer)
                if turn_not_found:
                    not_found_count += 1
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
                turn_stalled = False
                turn_empty_close = False
                turn_grasp_ok = False
                turn_verified_grasp = False
                turn_release_after_grasp = False
                turn_verified_place = False
                for ev in turn_evs:
                    k = ev.get("kind")
                    if k == "goto":
                        res = ev.get("result") or {}
                        if res.get("blocked"):
                            blocked_count += 1
                            turn_blocked = True
                        if res.get("stalled"):
                            stalled_count += 1
                            turn_stalled = True
                    elif k == "gripper":
                        opening = ev.get("opening")
                        w = (ev.get("result") or {}).get("width")
                        if opening == 0.0:
                            if w is not None and w < 0.005:
                                empty_close_count += 1
                                turn_empty_close = True
                            elif w is not None and w >= 0.005:
                                turn_grasp_ok = True
                                grasp_ok_seen = True
                                holding_now = True
                                verified_grasp_in_hold = False
                                grasp_tcp = self._get_tcp_xyz()
                        elif opening is not None and opening >= 0.5 and holding_now:
                            turn_release_after_grasp = True
                            release_after_grasp_seen = True
                            rel_tcp = self._get_tcp_xyz()
                            if grasp_tcp is not None and rel_tcp is not None and _dist3(grasp_tcp, rel_tcp) >= 0.12:
                                turn_verified_place = True
                                verified_place_seen = True
                            holding_now = False
                            verified_grasp_in_hold = False
                            grasp_tcp = None

                # Reconcile with true ArmHost.holding so a grasp that slipped during lift in the
                # same cell is flagged as slipped rather than misclassified as verified_grasp.
                host_holding = getattr(getattr(self.session, "host", None), "holding", None)
                if turn_grasp_ok and host_holding is False:
                    turn_slipped = True
                if turn_slipped:
                    slipped_count += 1
                if host_holding is not None:
                    holding_now = bool(host_holding)
                    if not holding_now:
                        verified_grasp_in_hold = False
                        grasp_tcp = None

                if holding_now and grasp_tcp is not None and not verified_grasp_in_hold:
                    cur_tcp = self._get_tcp_xyz()
                    if cur_tcp is not None:
                        if (cur_tcp[2] - grasp_tcp[2] >= 0.04) or (_dist3(grasp_tcp, cur_tcp) >= 0.05):
                            turn_verified_grasp = True
                            verified_grasp_in_hold = True
                            verified_grasp_seen = True

                step_after_turn = int((self.session.status or {}).get("step") or 0)
                if step_after_turn == step_before_turn and self.turns > start_turn + 1:
                    consec_stagnant += 1
                elif step_after_turn > step_before_turn:
                    consec_stagnant = 0
                turn_stagnant = consec_stagnant >= 2

                if self.finish is not None:
                    self.end = "finish"
                    break

                if record_snaps and not self.session.over:
                    snap = self.capture_snapshot(self.turns)
                    turn_snaps[self.turns] = snap
                    remaining = horizon - int(snap["step"])
                    budget_ok = remaining >= eff_min_rem
                    sgs = snap["sim_snap"]["sim"].get("subgoals") or []
                    sg_done = sum(1 for g in sgs if g.get("ok"))
                    sg_tot = len(sgs)
                    subgoal_total = max(subgoal_total, sg_tot)
                    subgoal_done_max = max(subgoal_done_max, sg_done)
                    snap_trace.append({
                        "turn": self.turns,
                        "step": snap["step"],
                        "rem": remaining,
                        "sg": f"{sg_done}/{sg_tot}",
                        "sg_done": sg_done,
                        "sg_tot": sg_tot,
                        "blocked": turn_blocked,
                        "stalled": turn_stalled,
                        "slipped": turn_slipped,
                        "empty_close": turn_empty_close,
                        "not_found": turn_not_found,
                        "stagnant": turn_stagnant,
                        "grasp_ok": turn_grasp_ok,
                        "verified_grasp": turn_verified_grasp,
                        "release_after_grasp": turn_release_after_grasp,
                        "verified_place": turn_verified_place,
                    })

                    # Failure turn tracking for Rollback-before-Failure
                    if (turn_slipped or turn_blocked or turn_empty_close or turn_stalled) and first_action_fail is None:
                        if turn_slipped:
                            reason = "slipped"
                        elif turn_blocked:
                            reason = "blocked"
                        elif turn_empty_close:
                            reason = "empty_close"
                        else:
                            reason = "stalled"
                        first_action_fail = (self.turns, reason, had_progress_before_turn)
                    if turn_not_found and not had_progress_before_turn and first_pre_progress_not_found is None:
                        reason = "not_found_turn1" if self.turns == 1 else "not_found"
                        first_pre_progress_not_found = (self.turns, reason)
                    if (turn_not_found or turn_stagnant) and first_soft_fail is None:
                        if turn_not_found:
                            reason = "not_found_turn1" if self.turns == 1 else "not_found"
                        else:
                            reason = "stagnant"
                        first_soft_fail = (self.turns, reason)

                    if budget_ok:
                        if sg_done > initial_sg_done and int(snap["step"]) > 0 and first_subgoal_snap is None:
                            first_subgoal_snap = snap
                        if subgoal_total > 1 and turn_verified_place and first_verified_place_snap is None:
                            first_verified_place_snap = snap
                        if turn_verified_grasp and first_verified_grasp_snap is None:
                            first_verified_grasp_snap = snap
                        if subgoal_total > 1 and turn_release_after_grasp and first_release_snap is None:
                            first_release_snap = snap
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

        # Hindsight clean-prefix midpoint from successful trajectories
        success_midpoint_snap: dict[str, Any] | None = None
        if record_snaps and succ and turn_snaps:
            target_step = 0.45 * float(step)
            trace_by_turn = {int(tr["turn"]): tr for tr in snap_trace}
            best_key: tuple[int, float, int] | None = None
            for t_idx, s_obj in turn_snaps.items():
                s_step = int(s_obj["step"])
                if not (0 < s_step < step):
                    continue
                if horizon - s_step < eff_min_rem:
                    continue
                tr = trace_by_turn.get(int(t_idx))
                is_clean = (
                    tr is not None
                    and not tr.get("blocked")
                    and not tr.get("stalled")
                    and not tr.get("slipped")
                    and not tr.get("empty_close")
                )
                key = (0 if is_clean else 1, abs(float(s_step) - target_step), -int(horizon - s_step))
                if best_key is None or key < best_key:
                    best_key = key
                    success_midpoint_snap = s_obj

        # Select rollback snapshot strictly BEFORE the chosen failure turn
        rollback_snap: dict[str, Any] | None = None
        rollback_reason: str | None = None
        first_failure_turn: int | None = None
        max_step_before_failure = step
        if record_snaps and not succ:
            candidates_fail: list[tuple[int, str]] = []
            if first_action_fail is not None and first_action_fail[2]:
                candidates_fail.append((first_action_fail[0], first_action_fail[1]))
            if first_pre_progress_not_found is not None:
                candidates_fail.append(first_pre_progress_not_found)
            if first_action_fail is not None and not first_action_fail[2]:
                candidates_fail.append((first_action_fail[0], first_action_fail[1]))
            if first_soft_fail is not None:
                candidates_fail.append(first_soft_fail)
            for fturn, freason in candidates_fail:
                prev_turn = max(int(start_turn), int(fturn) - 1)
                prev_snap = turn_snaps.get(prev_turn)
                if prev_snap is None:
                    continue
                if horizon - int(prev_snap["step"]) >= eff_min_rem:
                    rollback_snap = prev_snap
                    rollback_reason = freason
                    first_failure_turn = int(fturn)
                    max_step_before_failure = int(prev_snap["step"])
                    break

        return {
            "success": succ,
            "end": self.end,
            "error": err,
            "turns": self.turns,
            "step": step,
            "seconds": round(time.monotonic() - t0, 1),
            "blocked": blocked_count,
            "stalled": stalled_count,
            "slipped": slipped_count,
            "empty_close": empty_close_count,
            "not_found": not_found_count,
            "grasp_ok_seen": grasp_ok_seen,
            "verified_grasp_seen": verified_grasp_seen,
            "release_after_grasp_seen": release_after_grasp_seen,
            "verified_place_seen": verified_place_seen,
            "subgoal_init": initial_sg_done,
            "subgoal_done_max": subgoal_done_max,
            "subgoal_total": subgoal_total,
            "subgoal_max": f"{subgoal_done_max}/{subgoal_total}",
            "first_failure_turn": first_failure_turn,
            "rollback_reason": rollback_reason,
            "max_step_before_failure": max_step_before_failure,
            "first_subgoal_snap": first_subgoal_snap,
            "first_verified_place_snap": first_verified_place_snap,
            "first_verified_grasp_snap": first_verified_grasp_snap,
            "success_midpoint_snap": success_midpoint_snap,
            "first_release_snap": first_release_snap,
            "first_grasp_snap": first_grasp_snap,
            "first_blocked_snap": first_blocked_snap,
            "mid_snap": mid_snap,
            "rollback_before_failure_snap": rollback_snap,
            "snap_trace": snap_trace,
        }


def summarize_group(
    label: str,
    rows: list[dict[str, Any]],
    *,
    horizon: int = 520,
    fork_turn: int = 0,
    fork_step: int = 0,
    temperature: float | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    n = len(rows)
    s = sum(1 for r in rows if r.get("success"))
    blk = sum(int(r.get("blocked", 0)) for r in rows)
    stl = sum(int(r.get("stalled", 0)) for r in rows)
    slp = sum(int(r.get("slipped", 0)) for r in rows)
    ec = sum(int(r.get("empty_close", 0)) for r in rows)
    nf = sum(int(r.get("not_found", 0)) for r in rows)
    rewards = compute_efficiency_rewards(rows, horizon=horizon, fork_step=fork_step)
    mean_r = sum(rewards) / max(n, 1)
    var_r = sum((x - mean_r) ** 2 for x in rewards) / max(n, 1)
    std_r = math.sqrt(var_r)
    valid = 0 < s < n
    dense_valid = std_r > 1e-6
    print(
        f"\n[{label}] success={s}/{n} ({s/max(n,1)*100:.1f}%) | "
        f"valid_group={valid} | dense_valid_group={dense_valid} (std={std_r:.4f}) | "
        f"prefix_mask_turns<={fork_turn} | "
        f"blk={blk} stl={stl} slp={slp} empty={ec} not_found={nf}"
    )
    for i, r in enumerate(rows):
        print(
            f"  #{i}: succ={r['success']} R={rewards[i]:.3f} end={r['end']} turns={r['turns']} "
            f"step={r['step']} blk={r['blocked']} stl={r.get('stalled', 0)} slp={r.get('slipped', 0)} "
            f"empty={r['empty_close']} nf={r.get('not_found', 0)} "
            f"sec={r['seconds']} err={r['error']}"
        )
    return {
        "label": label,
        "reason": reason,
        "temperature": temperature,
        "fork_turn": int(fork_turn),
        "fork_step": int(fork_step),
        "prefix_mask_turns_le": int(fork_turn),
        "success": s,
        "n": n,
        "valid_group": valid,
        "dense_valid_group": dense_valid,
        "rewards": rewards,
        "reward_mean": round(mean_r, 6),
        "reward_std": round(std_r, 6),
        "blocked": blk,
        "stalled": stl,
        "slipped": slp,
        "empty_close": ec,
        "not_found": nf,
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="libero_10_t6")
    ap.add_argument("--profile", default="libero",
                    help="LIBERO environment profile (default: libero for native 512x512 cameras).")
    ap.add_argument("--seed", type=int, default=20)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--fork-temp", type=float, default=None,
                    help="Override fork sampling temperature (default: --temp for forward, max(--temp, 0.9) for rollback).")
    ap.add_argument("--fork-strategy", default="auto",
                    choices=["auto", "subgoal", "milestone", "rollback", "both"],
                    help="Dual-trigger fork selection strategy.")
    ap.add_argument("--min-remaining-steps", type=int, default=150)
    ap.add_argument("--require-subgoal", action="store_true",
                    help="Only fork at a BDDL-verified subgoal point; abort if none exists.")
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
        max_turns=40,
        images_max=20,
        images_low=14,
        sam3_url=args.sam3_url,
        depth_source="sim",
        memory_mode="none",
        oracle_memory=False,
        history_turns=0,
        keep_start_pictures=True,
    )
    session = LiberoSession(info, python=args.libero_python, size=512, profile=args.profile)
    ep = ForkEpisode(session, settings, out_dir / "rec", temperature=args.temp)
    ep._setup()

    try:
        root_snap0 = ep.capture_snapshot(0)
        horizon = int((ep.session.status or {}).get("horizon") or 520)
        eff_min_rem = effective_min_remaining(args.min_remaining_steps, horizon)
        print(
            f"=== Step 1: Root group (K={args.k} from step=0, task={args.task}, profile={args.profile}, seed={args.seed}, "
            f"temp={args.temp}, strategy={args.fork_strategy}, require_subgoal={args.require_subgoal}, "
            f"min_rem={args.min_remaining_steps}, eff_min_rem={eff_min_rem}, horizon={horizon}) ===",
            flush=True,
        )
        root_runs = []
        root_rows = []
        for i in range(args.k):
            if i > 0:
                ep.restore_snapshot(root_snap0)
            r = ep.rollout_from_current(
                start_turn=0,
                record_snaps=True,
                min_remaining_steps=args.min_remaining_steps,
                initial_snap=root_snap0,
                temperature=args.temp,
            )
            root_runs.append(r)
            root_rows.append({k: v for k, v in r.items() if not k.endswith("_snap") and k != "snap_trace"})
            print(
                f"  root #{i}: succ={r['success']} end={r['end']} turns={r['turns']} step={r['step']} "
                f"sg={r['subgoal_max']}(init={r['subgoal_init']}) blk={r['blocked']} stl={r['stalled']} slp={r['slipped']} "
                f"empty={r['empty_close']} nf={r['not_found']} "
                f"grasp={r['grasp_ok_seen']} vgrasp={r['verified_grasp_seen']} "
                f"rel={r['release_after_grasp_seen']} vplace={r['verified_place_seen']} "
                f"rb_reason={r['rollback_reason']} sec={r['seconds']} err={r['error']}",
                flush=True,
            )

        summaries = [
            summarize_group(
                f"ROOT ({args.task}, step=0)",
                root_rows,
                horizon=horizon,
                fork_turn=0,
                fork_step=0,
                temperature=args.temp,
                reason="root",
            )
        ]

        fork_candidates = select_fork_candidates(
            root_runs,
            horizon=horizon,
            min_remaining_steps=args.min_remaining_steps,
            fork_strategy=args.fork_strategy,
            require_subgoal=args.require_subgoal,
            base_temp=args.temp,
            fork_temp=args.fork_temp,
        )

        if not fork_candidates:
            if args.require_subgoal:
                print(
                    "\n[ABORT] --require-subgoal: no root trajectory reached subgoal>=1 with "
                    f"remaining >= {eff_min_rem} steps (raw min_rem={args.min_remaining_steps}). Skipping Fork groups.",
                    flush=True,
                )
            else:
                print(
                    f"\n[WARN] No valid fork candidate found with remaining >= {eff_min_rem} steps "
                    f"(raw min_rem={args.min_remaining_steps}, strategy={args.fork_strategy})!",
                    flush=True,
                )
        else:
            keep_ids = {root_snap0["snap_id"]} | {c["snap"]["snap_id"] for c in fork_candidates}
            ep._prune_kernel_snaps(keep_ids)

        for cand in fork_candidates:
            fname = cand["name"]
            snap = cand["snap"]
            ftemp = cand["temperature"]
            rem = cand["rem"]
            fturn = int(snap["turn"])
            fstep = int(snap["step"])
            print(
                f"\n=== Step 2: Fork group {fname} (kind={cand['kind']}, reason={cand['reason']}, "
                f"turn={fturn}, step={fstep}, rem={rem}, temp={ftemp}, K={args.k}) ===",
                flush=True,
            )
            frows = []
            for i in range(args.k):
                ep.restore_snapshot(snap)
                r = ep.rollout_from_current(
                    start_turn=fturn,
                    record_snaps=False,
                    temperature=ftemp,
                )
                frows.append({k: v for k, v in r.items() if not k.endswith("_snap") and k != "snap_trace"})
                print(
                    f"  {fname} #{i}: succ={r['success']} end={r['end']} turns={r['turns']} "
                    f"step={r['step']} blk={r['blocked']} stl={r['stalled']} slp={r['slipped']} "
                    f"empty={r['empty_close']} nf={r['not_found']} sec={r['seconds']} err={r['error']}",
                    flush=True,
                )
            summaries.append(
                summarize_group(
                    f"{fname} (turn={fturn}, step={fstep}, rem={rem}, temp={ftemp})",
                    frows,
                    horizon=horizon,
                    fork_turn=fturn,
                    fork_step=fstep,
                    temperature=ftemp,
                    reason=cand["reason"],
                )
            )

        best_subgoal = _best_rem_entry(root_runs, "first_subgoal_snap", horizon, eff_min_rem)
        with open(out_dir / "summary.json", "w") as f:
            json.dump(
                {
                    "task": args.task,
                    "profile": args.profile,
                    "seed": args.seed,
                    "k": args.k,
                    "temp": args.temp,
                    "fork_temp": args.fork_temp,
                    "fork_strategy": args.fork_strategy,
                    "min_remaining_steps": args.min_remaining_steps,
                    "effective_min_remaining_steps": eff_min_rem,
                    "require_subgoal": bool(args.require_subgoal),
                    "valid_subgoal_fork_point": best_subgoal is not None,
                    "selected_candidates": [
                        {
                            "name": c["name"],
                            "kind": c["kind"],
                            "reason": c["reason"],
                            "turn": int(c["snap"]["turn"]),
                            "step": int(c["snap"]["step"]),
                            "rem": int(c["rem"]),
                            "temperature": float(c["temperature"]),
                        }
                        for c in fork_candidates
                    ],
                    "horizon": horizon,
                    "root_snap_traces": [r["snap_trace"] for r in root_runs],
                    "summaries": summaries,
                },
                f,
                indent=2,
            )
        print(f"\nSaved summary to {out_dir / 'summary.json'}", flush=True)
    finally:
        ep._wrap_up()


if __name__ == "__main__":
    main()
