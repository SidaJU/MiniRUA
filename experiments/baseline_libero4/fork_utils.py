"""Zero-dependency Fork-GRPO selection, reward, categorization, and telemetry helpers.

Shared cleanly between ``online_grpo_libero4.py`` (server Python env, no ``rua_harness`` required)
and ``fork_rollout_cli.py`` (harness Python env).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ALL_FORK_CATEGORIES: tuple[str, ...] = (
    "rescue_subgoal_milestone",
    "rescue_grasp_milestone",
    "rescue_rollback",
    "forward_subgoal_milestone",
    "forward_hindsight_grasp",
    "forward_hindsight_midpoint",
)

SNAP_KEYS: tuple[str, ...] = (
    "first_subgoal_snap",
    "first_verified_grasp_snap",
    "success_midpoint_snap",
    "rollback_before_failure_snap",
)


def effective_min_remaining(min_remaining_steps: int, horizon: int, ratio: float = 0.35) -> int:
    """Scale remaining-step threshold to short-horizon suites (e.g. 520->150, 300->105, 220->77)."""
    return min(int(min_remaining_steps), max(40, int(round(float(ratio) * int(horizon)))))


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
    meta_key: str,
    horizon: int,
    min_remaining_steps: int,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return ``(run, meta_dict)`` for ``meta_key`` with largest remaining step budget."""
    best_run: dict[str, Any] | None = None
    best_meta: dict[str, Any] | None = None
    best_rem = -1
    for r in runs:
        meta = r.get(meta_key)
        if not isinstance(meta, dict):
            continue
        rem = int(horizon) - int(meta["step"])
        if rem >= int(min_remaining_steps) and rem > best_rem:
            best_run = r
            best_meta = meta
            best_rem = rem
    return best_run, best_meta


def select_fork_candidates_from_meta(
    root_runs: list[dict[str, Any]],
    *,
    horizon: int,
    min_remaining_steps: int = 150,
    fork_strategy: str = "auto",
    base_temp: float = 0.7,
    fork_temp: float | None = None,
) -> list[dict[str, Any]]:
    """Select poison-free forward-milestone and/or early rollback fork candidates from lightweight metadata.

    Each root run dict holds optional ``<snap_key>_meta`` dicts: ``{"snap_id": int, "turn": int, "step": int}``
    plus ``snap_file`` (path to ``fork_snaps.pkl``).
    """
    eff_strategy = str(fork_strategy).strip().lower()
    if eff_strategy not in ("auto", "rescue_only", "milestone", "rollback", "both"):
        raise ValueError(f"Unsupported fork_strategy: {fork_strategy!r}")

    eff_min_rem = effective_min_remaining(min_remaining_steps, horizon)
    fwd_temp = float(fork_temp) if fork_temp is not None else float(base_temp)
    rb_temp = float(fork_temp) if fork_temp is not None else max(float(base_temp), 0.9)

    candidates: list[dict[str, Any]] = []
    seen_ids: set[tuple[str, Any]] = set()

    def _add(
        name: str,
        kind: str,
        reason: str,
        snap_key: str,
        run: dict[str, Any],
        meta: dict[str, Any],
        temp: float,
    ) -> None:
        snap_file = str(run.get("snap_file") or "")
        dedup = (snap_file, meta.get("snap_id"))
        if dedup in seen_ids:
            return
        seen_ids.add(dedup)
        candidates.append({
            "name": name,
            "kind": kind,
            "reason": reason,
            "snap_key": snap_key,
            "snap_file": snap_file,
            "snap_id": meta.get("snap_id"),
            "turn": int(meta["turn"]),
            "step": int(meta["step"]),
            "rem": int(horizon) - int(meta["step"]),
            "temperature": float(temp),
            "source_ep_tag": str(run.get("ep_tag") or ""),
        })

    succ_runs = [r for r in root_runs if r.get("success") and r.get("snap_file")]
    all_runs = [r for r in root_runs if r.get("snap_file")]
    all_failed = not succ_runs
    fwd_found = False

    # 1. Poison-free forward anchor selection
    if eff_strategy in ("auto", "rescue_only", "milestone", "both"):
        # Priority 1: Verified net BDDL subgoal progress (sg_done > sg_init); prefer successful roots.
        sg_run, sg_meta = _best_rem_entry(succ_runs, "first_subgoal_snap_meta", horizon, eff_min_rem)
        if sg_meta is None:
            sg_run, sg_meta = _best_rem_entry(all_runs, "first_subgoal_snap_meta", horizon, eff_min_rem)
        if sg_run is not None and sg_meta is not None:
            _add(
                "fork_after_verified_subgoal_progress",
                "forward",
                "bddl_subgoal_progress",
                "first_subgoal_snap",
                sg_run,
                sg_meta,
                fwd_temp,
            )
            fwd_found = True

        # Priority 2: Hindsight clean-prefix from successful roots (never poisoned).
        if not fwd_found and succ_runs:
            for meta_key, snap_key, name, reason in (
                ("first_verified_grasp_snap_meta", "first_verified_grasp_snap", "fork_from_success_verified_grasp", "success_verified_grasp"),
                ("success_midpoint_snap_meta", "success_midpoint_snap", "fork_from_success_midpoint", "success_midpoint"),
            ):
                r_obj, m_obj = _best_rem_entry(succ_runs, meta_key, horizon, eff_min_rem)
                if r_obj is not None and m_obj is not None:
                    _add(name, "forward", reason, snap_key, r_obj, m_obj, fwd_temp)
                    fwd_found = True
                    break

        # Priority 3: Fallback when 0/K failed — only clean lifted hold with >=45% budget left.
        if not fwd_found and all_failed:
            safe_rem = max(eff_min_rem, int(round(0.45 * int(horizon))))
            vg_run, vg_meta = _best_rem_entry(all_runs, "first_verified_grasp_snap_meta", horizon, safe_rem)
            if vg_run is not None and vg_meta is not None:
                _add(
                    "fork_after_verified_grasp",
                    "forward",
                    "verified_grasp",
                    "first_verified_grasp_snap",
                    vg_run,
                    vg_meta,
                    fwd_temp,
                )
                fwd_found = True

    # 2. Early rollback-before-failure candidate (<=50% horizon spent)
    want_rollback = eff_strategy in ("rollback", "both") or (
        eff_strategy in ("auto", "rescue_only") and (not fwd_found or all_failed)
    )
    if want_rollback:
        max_rb_step = int(round(0.50 * int(horizon)))
        rb_pool: list[tuple[tuple[int, int, int, int, int], dict[str, Any], dict[str, Any]]] = []
        for r in all_runs:
            if r.get("success"):
                continue
            meta = r.get("rollback_before_failure_snap_meta")
            if not isinstance(meta, dict):
                continue
            s_step = int(meta["step"])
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
            rb_pool.append((score, r, meta))
        if rb_pool:
            rb_pool.sort(key=lambda x: x[0], reverse=True)
            _, best_run, rb_meta = rb_pool[0]
            reason = str(best_run.get("rollback_reason") or "failure")
            rb_turn = int(rb_meta["turn"])
            base_reason = reason.replace("_turn1", "") if rb_turn == 0 else reason
            name = f"rollback_to_turn0_{base_reason}" if rb_turn == 0 else f"rollback_before_{reason}"
            _add(name, "rollback", reason, "rollback_before_failure_snap", best_run, rb_meta, rb_temp)

    return candidates


def classify_fork_category(root_ok: int, kind: str, reason: str) -> str:
    """Map ``(root_ok, kind, reason)`` to a canonical Fork-GRPO trigger category."""
    if int(root_ok) == 0:
        if kind == "rollback":
            return "rescue_rollback"
        if reason == "bddl_subgoal_progress":
            return "rescue_subgoal_milestone"
        return "rescue_grasp_milestone"
    if reason == "bddl_subgoal_progress":
        return "forward_subgoal_milestone"
    if reason == "success_verified_grasp":
        return "forward_hindsight_grasp"
    return "forward_hindsight_midpoint"


class ForkStatsTracker:
    """Accumulates per-step and cumulative Fork-GRPO trigger statistics with JSON/JSONL persistence."""

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.events_path = self.run_dir / "fork_events.jsonl"
        self.summary_path = self.run_dir / "fork_summary.json"
        self.reset()

    def reset(self) -> None:
        self.cum_triggers = 0
        self.cum_valid_groups = 0
        self.cum_rescued_groups = 0
        self.cum_forward_groups = 0
        self.cum_forward_valid_groups = 0
        self.total_fork_seconds = 0.0
        self.by_category: dict[str, dict[str, int]] = {
            cat: {"triggers": 0, "valid": 0, "rescued": 0, "trajs_used": 0}
            for cat in ALL_FORK_CATEGORIES
        }
        self.by_reason: dict[str, dict[str, int]] = {}
        self.per_step: list[dict[str, Any]] = []
        self._cur_step: dict[str, Any] | None = None

    def start_step(self, step: int) -> None:
        self._cur_step = {
            "step": int(step),
            "triggers": 0,
            "valid": 0,
            "rescued": 0,
            "forward": 0,
            "forward_valid": 0,
            "seconds": 0.0,
            "by_category": {},
        }

    def record_trigger(
        self,
        *,
        step: int,
        task: str,
        seed: int,
        w_tag: str,
        root_ok: int,
        root_n: int,
        candidate: dict[str, Any],
        fork_ok: int,
        fork_n: int,
        fork_valid: bool,
        elapsed_s: float,
    ) -> str:
        cat = classify_fork_category(root_ok, str(candidate["kind"]), str(candidate["reason"]))
        reason = str(candidate["reason"])
        rescued = (int(root_ok) == 0) and bool(fork_valid)
        is_forward = int(root_ok) > 0

        self.cum_triggers += 1
        if fork_valid:
            self.cum_valid_groups += 1
        if rescued:
            self.cum_rescued_groups += 1
        if is_forward:
            self.cum_forward_groups += 1
            if fork_valid:
                self.cum_forward_valid_groups += 1
        self.total_fork_seconds += float(elapsed_s)

        c_entry = self.by_category.setdefault(cat, {"triggers": 0, "valid": 0, "rescued": 0, "trajs_used": 0})
        c_entry["triggers"] += 1
        if fork_valid:
            c_entry["valid"] += 1
        if rescued:
            c_entry["rescued"] += 1

        r_entry = self.by_reason.setdefault(reason, {"triggers": 0, "valid": 0})
        r_entry["triggers"] += 1
        if fork_valid:
            r_entry["valid"] += 1

        if self._cur_step is not None and int(self._cur_step["step"]) == int(step):
            self._cur_step["triggers"] += 1
            if fork_valid:
                self._cur_step["valid"] += 1
            if rescued:
                self._cur_step["rescued"] += 1
            if is_forward:
                self._cur_step["forward"] += 1
                if fork_valid:
                    self._cur_step["forward_valid"] += 1
            self._cur_step["seconds"] = round(self._cur_step["seconds"] + float(elapsed_s), 2)
            self._cur_step["by_category"][cat] = self._cur_step["by_category"].get(cat, 0) + 1

        ev = {
            "step": int(step),
            "task": task,
            "seed": int(seed),
            "window": w_tag,
            "root_ok": int(root_ok),
            "root_n": int(root_n),
            "category": cat,
            "kind": candidate["kind"],
            "reason": reason,
            "name": candidate["name"],
            "fork_turn": int(candidate["turn"]),
            "fork_step": int(candidate["step"]),
            "fork_rem": int(candidate["rem"]),
            "temperature": float(candidate["temperature"]),
            "fork_ok": int(fork_ok),
            "fork_n": int(fork_n),
            "fork_valid": bool(fork_valid),
            "rescued": bool(rescued),
            "elapsed_s": round(float(elapsed_s), 2),
        }
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a") as f:
            f.write(json.dumps(ev) + "\n")
        return cat

    def record_trajs_used(self, category: str | None, count: int) -> None:
        if not category or count <= 0:
            return
        c_entry = self.by_category.setdefault(category, {"triggers": 0, "valid": 0, "rescued": 0, "trajs_used": 0})
        c_entry["trajs_used"] += int(count)

    def finish_step(self) -> dict[str, Any]:
        snap = dict(self._cur_step) if self._cur_step is not None else {
            "step": -1, "triggers": 0, "valid": 0, "rescued": 0,
            "forward": 0, "forward_valid": 0, "seconds": 0.0, "by_category": {},
        }
        self.per_step.append(snap)
        self._cur_step = None
        self.save()
        return snap

    def to_dict(self) -> dict[str, Any]:
        return {
            "cum_triggers": self.cum_triggers,
            "cum_valid_groups": self.cum_valid_groups,
            "cum_rescued_groups": self.cum_rescued_groups,
            "cum_forward_groups": self.cum_forward_groups,
            "cum_forward_valid_groups": self.cum_forward_valid_groups,
            "total_fork_seconds": round(self.total_fork_seconds, 2),
            "by_category": self.by_category,
            "by_reason": self.by_reason,
            "per_step": self.per_step,
        }

    def save(self) -> None:
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)
        self.summary_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    def load_if_exists(self) -> bool:
        if not self.summary_path.exists():
            return False
        data = json.loads(self.summary_path.read_text())
        self.cum_triggers = int(data.get("cum_triggers", 0))
        self.cum_valid_groups = int(data.get("cum_valid_groups", 0))
        self.cum_rescued_groups = int(data.get("cum_rescued_groups", 0))
        self.cum_forward_groups = int(data.get("cum_forward_groups", 0))
        self.cum_forward_valid_groups = int(data.get("cum_forward_valid_groups", 0))
        self.total_fork_seconds = float(data.get("total_fork_seconds", 0.0))
        loaded_cat = data.get("by_category") or {}
        for cat in ALL_FORK_CATEGORIES:
            self.by_category[cat] = dict(loaded_cat.get(cat) or {"triggers": 0, "valid": 0, "rescued": 0, "trajs_used": 0})
        for cat, vals in loaded_cat.items():
            if cat not in self.by_category:
                self.by_category[cat] = dict(vals)
        self.by_reason = {k: dict(v) for k, v in (data.get("by_reason") or {}).items()}
        self.per_step = list(data.get("per_step") or [])
        return True

    def markdown_section(self) -> list[str]:
        lines = [
            "",
            "## Fork-GRPO Cumulative Breakdown",
            "",
            f"- **Total triggers**: `{self.cum_triggers}` | "
            f"**Valid fork groups**: `{self.cum_valid_groups}` | "
            f"**Dead-group rescues (`0/K -> valid`)**: `{self.cum_rescued_groups}` | "
            f"**Forward / Hindsight**: `{self.cum_forward_valid_groups}/{self.cum_forward_groups}` valid | "
            f"**Total fork rollout time**: `{self.total_fork_seconds:.1f}s`",
            "",
            "| Category | Triggers | Valid Groups | Rescued (`0/K→valid`) | Trajs Used |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
        for cat in ALL_FORK_CATEGORIES:
            st = self.by_category.get(cat) or {"triggers": 0, "valid": 0, "rescued": 0, "trajs_used": 0}
            lines.append(
                f"| `{cat}` | {st['triggers']} | {st['valid']} | {st['rescued']} | {st['trajs_used']} |"
            )
        for cat in sorted(self.by_category):
            if cat in ALL_FORK_CATEGORIES:
                continue
            st = self.by_category[cat]
            lines.append(
                f"| `{cat}` | {st['triggers']} | {st['valid']} | {st['rescued']} | {st['trajs_used']} |"
            )
        if self.by_reason:
            lines += [
                "",
                "| Trigger Reason | Triggers | Valid |",
                "| :--- | ---: | ---: |",
            ]
            for reason, st in sorted(self.by_reason.items(), key=lambda kv: (-kv[1]["triggers"], kv[0])):
                lines.append(f"| `{reason}` | {st['triggers']} | {st['valid']} |")
        return lines
