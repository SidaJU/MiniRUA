#!/usr/bin/env python3
"""Official LIBERO 4-suite blind test (TEST_SEEDS=20..29, 400 episodes per model).

Evaluates sequentially on one shared vLLM + 2x SAM3 deployment:
  1. base      -> unmodified Fast-RUA-4B-SFT
  2. step_0015 -> baseline_libero4_official/ckpt/step_0015
  3. step_0040 -> baseline_libero4_official/ckpt/step_0040

Incremental JSONL saving & auto-resume: re-running skips already-completed (task, seed) pairs.
"""
from __future__ import annotations

import argparse
import atexit
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

ROOT = Path(os.environ.get("MINIRUA_ROOT", Path(__file__).resolve().parents[2]))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from online_grpo_libero4 import VLLMManager, run_one_episode, set_gateway_config

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def parse_model_spec(raw: str) -> tuple[str, Path | None]:
    """Parse 'label' (base model) or 'label=/path/to/full_ckpt'."""
    if "=" in raw:
        label, path_str = raw.split("=", 1)
        return label.strip(), Path(path_str.strip())
    return raw.strip(), None


def load_completed(jsonl_path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    done: dict[tuple[str, int], dict[str, Any]] = {}
    if not jsonl_path.exists():
        return done
    for line in jsonl_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            key = (str(row["task"]), int(row["seed"]))
            # Keep clean completions; retry infra failures on resume
            if row.get("end") not in ("timeout", "gateway_error"):
                done[key] = row
        except Exception:
            continue
    return done


def summarize_model(label: str, rows: list[dict[str, Any]], elapsed_s: float) -> dict[str, Any]:
    by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        suite = str(r["task"]).rsplit("_t", 1)[0]
        by_suite[suite].append(r)

    suite_stats = {}
    for s in SUITES:
        sr = by_suite.get(s, [])
        ok = sum(1 for r in sr if r.get("success"))
        n = len(sr)
        suite_stats[s] = {"ok": ok, "n": n, "acc": ok / max(1, n)}

    tot_ok = sum(1 for r in rows if r.get("success"))
    tot_n = len(rows)
    infra_err = sum(1 for r in rows if r.get("end") in ("timeout", "gateway_error"))
    avg_turns = sum(float(r.get("turns", 0)) for r in rows) / max(1, tot_n)
    avg_sec = sum(float(r.get("seconds", 0)) for r in rows) / max(1, tot_n)
    return {
        "label": label,
        "ok": tot_ok,
        "n": tot_n,
        "acc": tot_ok / max(1, tot_n),
        "suites": suite_stats,
        "infra_errors": infra_err,
        "avg_turns": round(avg_turns, 2),
        "avg_ep_seconds": round(avg_sec, 1),
        "elapsed_seconds": round(elapsed_s, 1),
    }


def write_comparison_md(out_dir: Path, summaries: list[dict[str, Any]], seeds: list[int]) -> None:
    lines = [
        "# LIBERO 4-Suite Official Blind Test",
        "",
        f"- **Suites**: `{', '.join(SUITES)}` (40 tasks)",
        f"- **Test Seeds**: `{seeds[0]}..{seeds[-1]}` ({len(seeds)} seeds/task = **{40 * len(seeds)}** episodes/model)",
        "- **Settings**: pure `Full` context (`history_turns=0`), `depth_source=sim`, `memory_mode=none`, `temperature=0.0`, `max_turns=40`, `max_tokens=2048`",
        "",
        "| Model | Overall | Δ vs Base | `spatial` | `object` | `goal` | `libero_10` | Avg Turns | Infra Err | Time |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    base_acc = summaries[0]["acc"] if summaries else 0.0
    for s in summaries:
        delta = (s["acc"] - base_acc) * 100.0
        delta_str = "—" if s is summaries[0] else f"{delta:+.2f}%"
        st = s["suites"]
        lines.append(
            f"| `{s['label']}` | **{s['acc']*100:.2f}%** ({s['ok']}/{s['n']}) | {delta_str} | "
            f"{st['libero_spatial']['acc']*100:.1f}% ({st['libero_spatial']['ok']}/{st['libero_spatial']['n']}) | "
            f"{st['libero_object']['acc']*100:.1f}% ({st['libero_object']['ok']}/{st['libero_object']['n']}) | "
            f"{st['libero_goal']['acc']*100:.1f}% ({st['libero_goal']['ok']}/{st['libero_goal']['n']}) | "
            f"{st['libero_10']['acc']*100:.1f}% ({st['libero_10']['ok']}/{st['libero_10']['n']}) | "
            f"{s['avg_turns']:.1f} | {s['infra_errors']} | {s['elapsed_seconds']/60:.1f}m |"
        )
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--models", nargs="+", required=True, help="e.g. base step_0015=/path/to/ckpt step_0040=/path/to/ckpt")
    ap.add_argument("--base-model-path", type=Path, default=ROOT / "work/models/Fast-RUA-4B-SFT")
    ap.add_argument("--vllm-url", default="http://127.0.0.1:18090")
    ap.add_argument("--vllm-gpu", default="", help="If set, restart vLLM on this GPU for each full checkpoint.")
    ap.add_argument("--vllm-port", type=int, default=18090)
    ap.add_argument("--vllm-served-name", default="fast-rua-4b")
    ap.add_argument("--vllm-max-model-len", type=int, default=65536)
    ap.add_argument("--vllm-gpu-mem-util", type=float, default=0.75)
    ap.add_argument("--vllm-max-new-tokens", type=int, default=2048)
    ap.add_argument("--vllm-max-num-seqs", type=int, default=16)
    ap.add_argument("--gw-url", default="http://127.0.0.1:48720")
    ap.add_argument("--sam3-url", default="http://127.0.0.1:18310,http://127.0.0.1:18311")
    ap.add_argument("--seed-start", type=int, default=20)
    ap.add_argument("--seed-end", type=int, default=30, help="exclusive end (default 30 -> seeds 20..29)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=2048)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    harness_py = str(ROOT / "work" / "envs" / "harness" / "bin" / "python")
    libero_py = str(ROOT / "work" / "envs" / "libero" / "bin" / "python")
    mesa_dir = str(ROOT / "work" / "envs" / "mesa")
    sam3_urls = [u.strip() for u in str(args.sam3_url).split(",") if u.strip()]
    seeds = list(range(args.seed_start, args.seed_end))
    all_pairs = [(f"{suite}_t{t}", s) for suite in SUITES for t in range(10) for s in seeds]

    print(
        f"[BlindTest] {len(args.models)} model(s) x {len(all_pairs)} eps "
        f"(seeds {seeds[0]}..{seeds[-1]}, workers={args.workers}, max_turns={args.max_turns}, sam3={sam3_urls})",
        flush=True,
    )

    vllm_mgr: VLLMManager | None = None
    if str(args.vllm_gpu).strip():
        vllm_mgr = VLLMManager(
            serve_script=ROOT / "serving/serve_vllm.sh",
            python_bin=str(ROOT / "work/envs/server/bin/python"),
            gpu=str(args.vllm_gpu).strip(),
            port=args.vllm_port,
            served_name=args.vllm_served_name,
            max_model_len=args.vllm_max_model_len,
            gpu_mem_util=args.vllm_gpu_mem_util,
            max_new_tokens=args.vllm_max_new_tokens,
            max_num_seqs=args.vllm_max_num_seqs,
            log_path=out_dir / "vllm.log",
        )
        atexit.register(vllm_mgr.stop)

    all_summaries: list[dict[str, Any]] = []
    try:
        for spec in args.models:
            label, ckpt_path = parse_model_spec(spec)
            target_path = args.base_model_path if ckpt_path is None else ckpt_path
            model_dir = out_dir / label
            ep_root = model_dir / "episodes"
            gw_root = model_dir / "gw_records"
            model_dir.mkdir(parents=True, exist_ok=True)
            jsonl_path = model_dir / "results.jsonl"

            active_model = args.vllm_served_name
            if vllm_mgr is not None:
                vllm_mgr.reload(target_path, tag=label)
            elif len(args.models) > 1:
                print(
                    f"[BlindTest WARN] --vllm-gpu not set; assuming external vLLM already serves {label} ({target_path})",
                    flush=True,
                )

            set_gateway_config(args.gw_url, model=active_model, temperature=0.0, records_dir=gw_root)

            done_map = load_completed(jsonl_path)
            pending = [(task, seed) for (task, seed) in all_pairs if (task, seed) not in done_map]
            print(
                f"\n========== [{label}] model={active_model} ({target_path}) | done={len(done_map)}/{len(all_pairs)} | pending={len(pending)} ==========",
                flush=True,
            )

            t0 = time.monotonic()
            write_lock = threading.Lock()
            completed_now = 0
            ok_now = sum(1 for r in done_map.values() if r.get("success"))

            if pending:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futs = {}
                    for idx, (task, seed) in enumerate(pending):
                        ep_tag = f"{label}_{task}_s{seed}"
                        fut = pool.submit(
                            run_one_episode,
                            ROOT,
                            harness_py,
                            libero_py,
                            mesa_dir,
                            sam3_urls[idx % len(sam3_urls)],
                            "",
                            "sim",
                            args.gw_url,
                            active_model,
                            task,
                            seed,
                            ep_tag,
                            ep_root,
                            args.max_turns,
                            "none",
                            0,
                            True,
                            args.max_tokens,
                        )
                        futs[fut] = (task, seed)

                    with jsonl_path.open("a") as jf:
                        for fut in as_completed(futs):
                            res = fut.result()
                            key = (str(res["task"]), int(res["seed"]))
                            with write_lock:
                                done_map[key] = res
                                jf.write(json.dumps(res) + "\n")
                                jf.flush()
                                completed_now += 1
                                if res.get("success"):
                                    ok_now += 1
                                if completed_now % 20 == 0 or completed_now == len(pending):
                                    tot_done = len(done_map)
                                    elapsed = time.monotonic() - t0
                                    rate = completed_now / max(elapsed, 1e-6)
                                    eta_min = (len(pending) - completed_now) / max(rate, 1e-6) / 60.0
                                    print(
                                        f"  [{label}] {tot_done}/{len(all_pairs)} | "
                                        f"running_acc={ok_now}/{tot_done} ({ok_now/max(1,tot_done)*100:.1f}%) | "
                                        f"elapsed={elapsed/60:.1f}m | eta={eta_min:.1f}m | "
                                        f"last={res['task']}_s{res['seed']} succ={res['success']} end={res['end']} ({res['seconds']}s)",
                                        flush=True,
                                    )

            elapsed_s = time.monotonic() - t0
            rows = list(done_map.values())
            (model_dir / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
            stats = summarize_model(label, rows, elapsed_s)
            (model_dir / "suite_summary.json").write_text(json.dumps(stats, indent=2) + "\n")
            all_summaries.append(stats)
            write_comparison_md(out_dir, all_summaries, seeds)

            st = stats["suites"]
            print(
                f"[DONE {label}] {stats['acc']*100:.2f}% ({stats['ok']}/{stats['n']}) | "
                f"spatial={st['libero_spatial']['ok']}/{st['libero_spatial']['n']} | "
                f"object={st['libero_object']['ok']}/{st['libero_object']['n']} | "
                f"goal={st['libero_goal']['ok']}/{st['libero_goal']['n']} | "
                f"10={st['libero_10']['ok']}/{st['libero_10']['n']} | "
                f"infra_err={stats['infra_errors']} | elapsed={elapsed_s/60:.1f}m",
                flush=True,
            )
    finally:
        if vllm_mgr is not None:
            vllm_mgr.stop()

    print(f"\n=== ALL BLIND TESTS COMPLETE -> {out_dir / 'comparison.md'} ===", flush=True)


if __name__ == "__main__":
    main()
