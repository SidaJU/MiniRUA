#!/usr/bin/env python3
"""Cross-process Fork-GRPO rollout worker for ``online_grpo_libero4.py``.

Runs in ``work/envs/harness/bin/python`` with CPU Mesa EGL rendering.
Two modes:
  - ``--mode root``: runs one root trajectory from step=0 with snapshot recording, exports ONLY
    selected candidate snapshots (including ``kernel_vars`` via host-only Kernel RPC) to
    ``<out_dir>/fork_snaps.pkl``, and prints one JSON summary line on stdout.
  - ``--mode fork``: opens a fresh ``LiberoSession(profile="libero")``, restores one snapshot
    from ``--restore-snap`` / ``--snap-key``, rolls out from ``fork_turn``, and prints one JSON
    summary line on stdout.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(os.environ.get("MINIRUA_ROOT", Path(__file__).resolve().parents[2]))
for p in (str(ROOT), str(ROOT / "harness" / "src"), str(ROOT / "experiments" / "fork_grpo_poc"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fork_poc import ForkEpisode
from fork_utils import SNAP_KEYS
from rua_harness.benches.libero.session import LiberoSession
from rua_harness.runtime.episode import Settings


def _classify_http_error(exc: Exception) -> str:
    msg = str(exc)
    if any(tok in msg for tok in ("HTTP ", "timed out", "Connection", "URLError", "gateway")):
        return "gateway_error"
    return "error"


class GatewayForkEpisode(ForkEpisode):
    """``ForkEpisode`` configured to route through ``rl_gateway.py`` with optional per-request temp."""

    def __init__(
        self,
        session,
        settings: Settings,
        result_dir: Path,
        temperature: float = 0.7,
        use_request_temp: bool = False,
    ):
        super().__init__(session, settings, result_dir, temperature=temperature)
        self.use_request_temp = bool(use_request_temp)

    def _ask_with_temp(self, temperature: float | None = None) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        temp = self.temperature if temperature is None else float(temperature)
        url = f"{self.s.api_base.rstrip('/')}/chat/completions"
        messages = self.conv.wire(self.s.history_turns, self.s.keep_start_pictures, None)
        payload: dict[str, Any] = {
            "model": self.s.model,
            "messages": messages,
            "tools": self.tools,
            "tool_choice": "auto",
            "max_tokens": self.s.max_tokens,
            "temperature": temp,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self.use_request_temp:
            payload["_use_request_temp"] = True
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

    def export_kernel_vars(self, snap_id: int) -> dict[str, Any]:
        return self.kernel.export_ns(int(snap_id))

    def import_kernel_vars(self, data: dict[str, Any]) -> int:
        return self.kernel.import_ns(data or {})

    def restore_cross_process_snapshot(self, snap: dict[str, Any]) -> None:
        """Restore a snapshot exported by another process via ``export_kernel_vars``."""
        rep = self.session.call("restore", snapshot=snap["sim_snap"])
        host = getattr(self.session, "host", None)
        if host is not None and snap.get("host_snap") is not None and hasattr(host, "restore"):
            host.restore(snap["host_snap"])
        self.import_kernel_vars(snap.get("kernel_vars") or {})
        self.conv.__dict__.clear()
        self.conv.__dict__.update(copy.deepcopy(snap["conv_state"]))
        self.turn_pictures = []
        self.finish = None
        self.turns = int(snap["turn"])
        self.cells = int(snap["cells"])
        self.end = "unknown"
        self.session.finished = False
        self.session.failure = None
        if hasattr(self.session, "status") and isinstance(rep.get("status"), dict):
            self.session.status = dict(rep["status"])
        self.session.status["over"] = False
        self.session.status["success"] = bool(snap["sim_snap"]["sim"].get("success", False))


def _snap_meta(snap: dict[str, Any] | None) -> dict[str, int] | None:
    if not isinstance(snap, dict):
        return None
    return {
        "snap_id": int(snap["snap_id"]),
        "turn": int(snap["turn"]),
        "step": int(snap["step"]),
    }


def _export_candidate_snaps(ep: GatewayForkEpisode, result: dict[str, Any], out_path: Path) -> dict[str, Any]:
    bundle: dict[str, dict[str, Any]] = {}
    metas: dict[str, dict[str, int] | None] = {}
    for key in SNAP_KEYS:
        snap = result.get(key)
        metas[f"{key}_meta"] = _snap_meta(snap)
        if isinstance(snap, dict):
            exported = dict(snap)
            exported["kernel_vars"] = ep.export_kernel_vars(int(snap["snap_id"]))
            bundle[key] = exported
    if bundle:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    return {"snap_file": str(out_path) if bundle else "", **metas}


def _make_settings(args: argparse.Namespace) -> Settings:
    return Settings(
        api="openai",
        api_base=f"{args.gw_url.rstrip('/')}/ep/{args.ep_tag}/v1",
        model=args.model,
        reasoning_effort="",
        max_tokens=args.max_tokens,
        max_turns=args.max_turns,
        images_max=20,
        images_low=14,
        sam3_url=args.sam3_url,
        geo3d_url=args.geo3d_url,
        depth_source=args.depth_source,
        memory_mode=args.memory_mode,
        oracle_memory=False,
        history_turns=args.history_turns,
        keep_start_pictures=bool(args.keep_start_pictures),
        api_key_file="",
        request_timeout_s=600.0,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["root", "fork"])
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--profile", default="libero")
    ap.add_argument("--ep-tag", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--gw-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sam3-url", default="")
    ap.add_argument("--geo3d-url", default="")
    ap.add_argument("--depth-source", default="sim")
    ap.add_argument("--memory-mode", default="none")
    ap.add_argument("--history-turns", type=int, default=0)
    ap.add_argument("--keep-start-pictures", type=int, default=1)
    ap.add_argument("--max-turns", type=int, default=35)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--use-request-temp", action="store_true", default=False)
    ap.add_argument("--min-remaining-steps", type=int, default=150)
    ap.add_argument("--restore-snap", type=Path, default=None)
    ap.add_argument("--snap-key", default="")
    ap.add_argument("--libero-python", default=str(ROOT / "work/envs/libero/bin/python"))
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    settings = _make_settings(args)
    info = {"task_name": args.task, "eval_seed": int(args.seed)}
    session = LiberoSession(info, python=args.libero_python, size=512, profile=args.profile)
    ep = GatewayForkEpisode(
        session,
        settings,
        args.out_dir,
        temperature=args.temp,
        use_request_temp=args.use_request_temp,
    )

    summary: dict[str, Any] = {
        "ep_tag": args.ep_tag,
        "task": args.task,
        "seed": int(args.seed),
        "history_turns": int(args.history_turns),
        "memory_mode": args.memory_mode,
        "mode": args.mode,
        "success": False,
        "turns": 0,
        "step": -1,
        "horizon": 520,
        "end": "error",
        "seconds": 0.0,
        "errors": [],
        "fork_turn": 0,
        "fork_step": 0,
    }

    try:
        ep._setup()
        horizon = int((ep.session.status or {}).get("horizon") or 520)
        summary["horizon"] = horizon
        summary["step_limit"] = horizon

        if args.mode == "root":
            root_snap0 = ep.capture_snapshot(0)
            res = ep.rollout_from_current(
                start_turn=0,
                record_snaps=True,
                min_remaining_steps=args.min_remaining_steps,
                initial_snap=root_snap0,
                temperature=args.temp,
            )
            snap_file = args.out_dir / "fork_snaps.pkl"
            exported = _export_candidate_snaps(ep, res, snap_file)
            end = str(res["end"])
            if end == "error" and res.get("error"):
                end = _classify_http_error(Exception(str(res["error"])))
            summary.update({
                "success": bool(res["success"]),
                "turns": int(res["turns"]),
                "step": int(res["step"]),
                "end": end,
                "errors": [str(res["error"])] if res.get("error") else [],
                "blocked": int(res.get("blocked", 0)),
                "stalled": int(res.get("stalled", 0)),
                "slipped": int(res.get("slipped", 0)),
                "empty_close": int(res.get("empty_close", 0)),
                "not_found": int(res.get("not_found", 0)),
                "grasp_ok_seen": bool(res.get("grasp_ok_seen", False)),
                "verified_grasp_seen": bool(res.get("verified_grasp_seen", False)),
                "verified_place_seen": bool(res.get("verified_place_seen", False)),
                "subgoal_init": int(res.get("subgoal_init", 0)),
                "subgoal_done_max": int(res.get("subgoal_done_max", 0)),
                "subgoal_total": int(res.get("subgoal_total", 0)),
                "rollback_reason": res.get("rollback_reason"),
                "max_step_before_failure": int(res.get("max_step_before_failure", res["step"])),
                **exported,
            })
        else:
            if args.restore_snap is None or not args.restore_snap.exists():
                raise FileNotFoundError(f"Missing --restore-snap: {args.restore_snap}")
            with args.restore_snap.open("rb") as f:
                bundle = pickle.load(f)
            if args.snap_key not in bundle:
                raise KeyError(f"snap_key {args.snap_key!r} not found in {args.restore_snap} (keys={list(bundle)})")
            snap = bundle[args.snap_key]
            fork_turn = int(snap["turn"])
            fork_step = int(snap["step"])
            ep.restore_cross_process_snapshot(snap)
            res = ep.rollout_from_current(
                start_turn=fork_turn,
                record_snaps=False,
                min_remaining_steps=args.min_remaining_steps,
                temperature=args.temp,
            )
            end = str(res["end"])
            if end == "error" and res.get("error"):
                end = _classify_http_error(Exception(str(res["error"])))
            summary.update({
                "success": bool(res["success"]),
                "turns": int(res["turns"]),
                "step": int(res["step"]),
                "fork_turn": fork_turn,
                "fork_step": fork_step,
                "snap_key": args.snap_key,
                "end": end,
                "errors": [str(res["error"])] if res.get("error") else [],
                "blocked": int(res.get("blocked", 0)),
                "stalled": int(res.get("stalled", 0)),
                "slipped": int(res.get("slipped", 0)),
                "empty_close": int(res.get("empty_close", 0)),
                "not_found": int(res.get("not_found", 0)),
            })
    except Exception as exc:
        summary["end"] = _classify_http_error(exc)
        summary["errors"] = [f"{type(exc).__name__}: {exc}"]
    finally:
        try:
            ep._wrap_up()
        except Exception:
            pass
    summary["seconds"] = round(time.monotonic() - t0, 2)
    summary["record"] = str(args.out_dir)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
