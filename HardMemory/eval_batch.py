"""Run a batch of standalone HardMemory episodes and write summary.json + results.md."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

MEMORY_TOOLS = ("recall", "bev_memory", "look_memory", "surface")
MINI_RUA_ROOT = Path("/pfs/slfan/SIDAZHU/MiniRUA")
HARNESS_PY = MINI_RUA_ROOT / "work" / "envs" / "harness" / "bin" / "python"
LIBERO_PY = MINI_RUA_ROOT / "work" / "envs" / "libero" / "bin" / "python"


def count_mem_calls(record_dir: str | None) -> dict[str, int]:
    counts = {name: 0 for name in MEMORY_TOOLS}
    if not record_dir:
        return counts
    rec = Path(record_dir)
    cells_path = rec / "cells.jsonl"
    if cells_path.is_file():
        try:
            for line in cells_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                for call in obj.get("calls") or []:
                    cname = call.get("name")
                    if cname in counts:
                        counts[cname] += 1
        except Exception:
            pass
    return counts


def run_one(
    *,
    task: str,
    condition: str,
    seed: int,
    model: str,
    api_base: str,
    sam3_url: str,
    out_dir: Path,
    max_turns: int,
    max_tokens: int,
    depth_source: str,
    timeout_s: int,
) -> dict[str, Any]:
    ep_tag = f"{condition}_{task}_s{seed}"
    ep_out = out_dir / "episodes" / ep_tag
    ep_out.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(HARNESS_PY),
        "-m", "HardMemory.run",
        "--task", task,
        "--seed", str(seed),
        "--python", str(LIBERO_PY),
        "--profile", "libero",
        "--out", str(ep_out),
        "--set", f"api_base={api_base}",
        "--set", f"model={model}",
        "--set", "responses=false",
        "--set", "stream=false",
        "--set", f"max_tokens={max_tokens}",
        "--set", f"max_turns={max_turns}",
        "--set", f"sam3_url={sam3_url}",
        "--set", f"depth_source={depth_source}",
        "--set", "api_key_file=",
        "--set", "reasoning_effort=",
        "--set", "memory_mode=dual",
    ]
    if condition == "k2_dual":
        cmd.extend([
            "--set", "history_turns=2",
            "--set", "keep_start_pictures=false",
        ])
    elif condition != "full_dual":
        raise ValueError(f"Unsupported condition: {condition}")

    mesa_dir = MINI_RUA_ROOT / "work" / "envs" / "mesa"
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": "",
        "MUJOCO_EGL_DEVICE_ID": "0",
        "LD_LIBRARY_PATH": f"{mesa_dir}/lib",
        "RUA_HARNESS_CPU_RENDER": "1",
        "__EGL_VENDOR_LIBRARY_FILENAMES": f"{mesa_dir}/share/glvnd/egl_vendor.d/50_mesa.json",
        "LIBGL_DRIVERS_PATH": f"{mesa_dir}/lib/dri",
        "GALLIUM_DRIVER": "llvmpipe",
        "LIBGL_ALWAYS_SOFTWARE": "1",
        "LIBERO_CONFIG_PATH": str(MINI_RUA_ROOT / "work" / "envs" / "libero" / "etc" / "libero"),
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": f"{MINI_RUA_ROOT}:{MINI_RUA_ROOT / 'harness' / 'src'}",
        "OPENAI_API_KEY": "dummy",
        "HF_HUB_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
    })

    t0 = time.time()
    rec_dir: str | None = None
    data: dict[str, Any] = {}
    end_reason = "unknown"
    errors: list[Any] = []
    stdout_tail = ""
    stderr_tail = ""

    try:
        proc = subprocess.run(
            cmd,
            env=env,
            cwd=str(MINI_RUA_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
        )
        stdout_tail = (proc.stdout or "")[-2000:]
        stderr_tail = (proc.stderr or "")[-2000:]
        for line in reversed((proc.stdout or "").splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    data = json.loads(line)
                    break
                except Exception:
                    pass
        if proc.returncode != 0 and not data:
            errors.append(f"returncode={proc.returncode}")
            end_reason = "process_error"
    except subprocess.TimeoutExpired as exc:
        end_reason = "timeout"
        errors.append(f"TimeoutExpired({timeout_s}s)")
        out_b = exc.stdout.decode("utf-8", "ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_b = exc.stderr.decode("utf-8", "ignore") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        stdout_tail = out_b[-2000:]
        stderr_tail = err_b[-2000:]

    rec_dir = data.get("record")
    if not rec_dir:
        cand = sorted([p for p in ep_out.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if cand:
            rec_dir = str(cand[-1])

    if rec_dir:
        res_file = Path(rec_dir) / "result.json"
        if res_file.is_file():
            try:
                file_data = json.loads(res_file.read_text(encoding="utf-8"))
                for k, v in file_data.items():
                    data.setdefault(k, v)
                if data.get("errors"):
                    errors = list(data["errors"])
            except Exception as exc:
                errors.append(f"result_json_read_error: {exc}")

    hm = data.get("hard_memory") or {}
    mem_calls = count_mem_calls(rec_dir)
    if data.get("end"):
        end_reason = str(data["end"])

    row: dict[str, Any] = {
        "ep_tag": ep_tag,
        "task": task,
        "condition": condition,
        "seed": seed,
        "model": model,
        "success": bool(data.get("success", False)),
        "stage_1": bool(hm.get("stage_1_soup_moved_aside", False)),
        "stage_2": bool(hm.get("stage_2_sauce_at_soup_init", False)),
        "stage_3": bool(hm.get("stage_3_soup_at_sauce_init", False)),
        "released": bool(hm.get("released", False)),
        "hold_count": int(hm.get("hold_count", 0) or 0),
        "err_sauce_to_soup_init_m": hm.get("err_sauce_to_soup_init_m"),
        "err_soup_to_sauce_init_m": hm.get("err_soup_to_sauce_init_m"),
        "turns": int(data.get("turns", 0) or 0),
        "step": data.get("step"),
        "step_limit": data.get("step_limit"),
        "end": end_reason,
        "seconds": round(time.time() - t0, 2),
        "errors": errors,
        "mem_calls": mem_calls,
        "mem_calls_total": sum(mem_calls.values()),
        "record": rec_dir,
        "hard_memory": hm,
    }

    (ep_out / "eval_meta.json").write_text(
        json.dumps({**row, "stdout_tail": stdout_tail, "stderr_tail": stderr_tail}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[{ep_tag}] ok={row['success']} s1={int(row['stage_1'])} s2={int(row['stage_2'])} "
        f"s3={int(row['stage_3'])} turns={row['turns']} end={row['end']} "
        f"mem={row['mem_calls_total']} errs={len(row['errors'])} dt={row['seconds']}s",
        flush=True,
    )
    return row


def fmt_cm(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{val * 100.0:.2f}"


def write_report(out_dir: Path, rows: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    rows_sorted = sorted(rows, key=lambda r: (r["condition"], r["seed"]))
    (out_dir / "summary.json").write_text(
        json.dumps({"meta": meta, "episodes": rows_sorted}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    conditions = meta["conditions"]
    lines = [
        f"# HardMemory Evaluation: `{meta['task']}`",
        "",
        f"- **Model**: `{meta['model']}`",
        f"- **Depth source**: `{meta['depth_source']}` | **Max turns**: `{meta['max_turns']}` | **Max tokens**: `{meta['max_tokens']}`",
        f"- **Seeds**: `{meta['seeds']}` | **Conditions**: `{conditions}`",
        f"- **Generated at**: `{meta['finished_at']}`",
        "",
        "## Summary by Condition",
        "",
        "| Condition | Stage 1 | Stage 2 | Stage 3 | Success | Avg Turns | Avg Err Sauce->Soup (cm) | Avg Err Soup->Sauce (cm) | Memory Tool Calls | Errors |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cond in conditions:
        sub = [r for r in rows_sorted if r["condition"] == cond]
        n = len(sub)
        if n == 0:
            continue
        s1 = sum(int(r["stage_1"]) for r in sub)
        s2 = sum(int(r["stage_2"]) for r in sub)
        s3 = sum(int(r["stage_3"]) for r in sub)
        ok = sum(int(r["success"]) for r in sub)
        avg_t = sum(r["turns"] for r in sub) / n
        e_ba = [r["err_sauce_to_soup_init_m"] for r in sub if r["err_sauce_to_soup_init_m"] is not None]
        e_ab = [r["err_soup_to_sauce_init_m"] for r in sub if r["err_soup_to_sauce_init_m"] is not None]
        avg_ba = f"{sum(e_ba) / len(e_ba) * 100.0:.2f}" if e_ba else "-"
        avg_ab = f"{sum(e_ab) / len(e_ab) * 100.0:.2f}" if e_ab else "-"
        tot_mem = sum(r["mem_calls_total"] for r in sub)
        tot_err = sum(len(r["errors"]) for r in sub)
        mc_breakdown = ", ".join(
            f"{k}={sum(r['mem_calls'].get(k, 0) for r in sub)}" for k in MEMORY_TOOLS
        )
        lines.append(
            f"| `{cond}` | {s1}/{n} | {s2}/{n} | {s3}/{n} | **{ok}/{n} ({100.0*ok/n:.1f}%)** | "
            f"{avg_t:.1f} | {avg_ba} | {avg_ab} | {tot_mem} ({mc_breakdown}) | {tot_err} |"
        )

    lines.extend([
        "",
        "## Per-Episode Details",
        "",
        "| Episode | Condition | Seed | S1 | S2 | S3 | Rel | Success | Err Sauce->Soup (cm) | Err Soup->Sauce (cm) | Turns | Step/Limit | End | Mem Calls | Errors | Record |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :--- |",
    ])
    for r in rows_sorted:
        step_str = f"{r['step']}/{r['step_limit']}" if r.get("step") is not None else "-"
        err_str = str(len(r["errors"])) if r["errors"] else "0"
        rec_str = f"`{r['record']}`" if r.get("record") else "-"
        mc = r["mem_calls"]
        mc_str = f"{r['mem_calls_total']} (r={mc['recall']},b={mc['bev_memory']},l={mc['look_memory']},s={mc['surface']})"
        lines.append(
            f"| `{r['ep_tag']}` | `{r['condition']}` | {r['seed']} | "
            f"{int(r['stage_1'])} | {int(r['stage_2'])} | {int(r['stage_3'])} | {int(r['released'])} | "
            f"**{r['success']}** | {fmt_cm(r['err_sauce_to_soup_init_m'])} | {fmt_cm(r['err_soup_to_sauce_init_m'])} | "
            f"{r['turns']} | {step_str} | `{r['end']}` | {mc_str} | {err_str} | {rec_str} |"
        )

    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="hm_swap_soup_sauce")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--conditions", nargs="+", default=["full_dual", "k2_dual"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--sam3-url", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=45)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--depth-source", default="sim")
    ap.add_argument("--timeout-s", type=int, default=1200)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "episodes").mkdir(parents=True, exist_ok=True)

    jobs = [(cond, seed) for cond in args.conditions for seed in args.seeds]
    print(f"Starting HardMemory batch: {len(jobs)} episodes, workers={args.workers}, model={args.model}", flush=True)

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(
                run_one,
                task=args.task,
                condition=cond,
                seed=seed,
                model=args.model,
                api_base=args.api_base,
                sam3_url=args.sam3_url,
                out_dir=out_dir,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                depth_source=args.depth_source,
                timeout_s=args.timeout_s,
            )
            for cond, seed in jobs
        ]
        for fut in as_completed(futs):
            rows.append(fut.result())

    meta = {
        "task": args.task,
        "seeds": args.seeds,
        "conditions": args.conditions,
        "model": args.model,
        "api_base": args.api_base,
        "sam3_url": args.sam3_url,
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
        "depth_source": args.depth_source,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_report(out_dir, rows, meta)
    print(f"Saved summary to {out_dir / 'summary.json'} and {out_dir / 'results.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
