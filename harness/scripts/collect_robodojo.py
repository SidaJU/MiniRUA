"""Collect one RuaHarness episode per RoboDojo task, retaining failures and per-call timing."""
from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
STAGE = ROOT / ".bench-data/robodojo"
POLICY_PYTHON = os.environ.get("POLICY_PYTHON", "python")
SIM_PYTHON = os.environ.get("SIM_PYTHON", "python")
SAM_PYTHON = os.environ.get("SAM_PYTHON", "python")
SAM_CHECKPOINT = os.environ.get("SAM3_CHECKPOINT_PATH", "sam3.pt")


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def prepare():
    """Make a private runnable workspace; original RoboDojo/XPolicyLab remain untouched."""
    source = Path(os.environ.get("ROBODOJO_ROOT", "RoboDojo"))
    xpl = Path(os.environ.get("XPOLICYLAB_ROOT", "XPolicyLab"))
    STAGE.mkdir(parents=True, exist_ok=True)
    for name in ("env", "env_cfg"):
        if not (STAGE / name).exists():
            shutil.copytree(source / name, STAGE / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("Assets", "src", "task", "utils", "scripts", "third_party"):
        if not (STAGE / name).exists():
            (STAGE / name).symlink_to(source / name, target_is_directory=True)
    target = STAGE / "XPolicyLab"
    target.mkdir(exist_ok=True)
    for name in ("utils", "client_server"):
        if not (target / name).exists():
            shutil.copytree(xpl / name, target / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("__init__.py", "model_template.py"):
        shutil.copy2(xpl / name, target / name)
    (target / "policy").mkdir(exist_ok=True)
    (target / "policy/__init__.py").touch()
    if not (target / "policy/RuaHarness").exists():
        (target / "policy/RuaHarness").symlink_to(ROOT / "xpolicylab/RuaHarness", target_is_directory=True)
    config = STAGE / "env_cfg/arx_x5.yml"
    cfg = yaml.safe_load(config.read_text())
    cfg["observation"]["vision"].update(approximate_depth=True, depth=False,
                                          intrinsic_matrix=True, extrinsic_matrix=True)
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    config = STAGE / "env_cfg/camera/camera_config.yml"
    cfg = yaml.safe_load(config.read_text())
    cfg["annotator"]["cam_head"]["distance_to_image_plane_capture"] = {
        "type": "distance_to_image_plane", "device": "cpu"}
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    config = STAGE / "env_cfg/sim/sim_config.yml"
    cfg = yaml.safe_load(config.read_text())
    cfg["scene"]["num_envs"] = 1
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    seed_file = STAGE / "env/seed_manager/seed_manager.py"
    text = seed_file.read_text()
    if "ROBODOJO_LAYOUT_IDS" not in text:
        needle = "        all_layout_ids = list(range(len(matching_files)))\n"
        assert text.count(needle) == 1
        text = text.replace(needle, needle + '''        only = os.environ.get("ROBODOJO_LAYOUT_IDS", "").strip()
        if only:
            wanted = [int(s) for s in only.split(",") if s.strip()]
            if any(s not in all_layout_ids for s in wanted):
                raise ValueError(f"missing requested layouts: {wanted}")
            all_layout_ids = wanted
''')
        seed_file.write_text(text)
    print("Prepared", STAGE, flush=True)


def environment(args, task, gpu, task_dir):
    env = os.environ.copy()
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy",
                "OPENAI_API_KEY", "EASYROUTER_API_KEY"):
        env.pop(key, None)
    cache = ROOT / ".bench-data/cache"
    cache.mkdir(parents=True, exist_ok=True)
    temp = ROOT / ".bench-data/tmp"
    temp.mkdir(parents=True, exist_ok=True)
    env.update(PYTHONPATH=f"{STAGE}:{STAGE / 'XPolicyLab'}:{ROOT / 'src'}", PYTHONUNBUFFERED="1",
               CUDA_VISIBLE_DEVICES=str(gpu), ACCEPT_EULA="Y", OMNI_KIT_ACCEPT_EULA="YES",
               PRIVACY_CONSENT="N", PYTHONNOUSERSITE="1", EVAL_NUM="1", ROBODOJO_LAYOUT_IDS="0",
               ROBODOJO_RUN_ID=args.output.name, RUA_HARNESS_RESULT_DIR=str(task_dir / "episodes"),
               RUA_HARNESS_TRAJECTORY_PATH=str(task_dir / "trajectory.h5"), RUA_HARNESS_HEAD_DEPTH="1",
               RUA_HARNESS_API_BASE=args.api_base, RUA_HARNESS_API_PROXY=args.proxy,
               RUA_HARNESS_API_KEY_FILE=args.key_file, RUA_HARNESS_MODEL=args.model, RUA_HARNESS_SKILLS="1",
               RUA_HARNESS_RESPONSES="1" if args.transport == "responses" else "0",
               RUA_HARNESS_HISTORY_REASONING="1" if args.history_reasoning else "0",
               RUA_HARNESS_REASONING_EFFORT=args.reasoning_effort, RUA_HARNESS_MAX_TURNS=str(args.max_turns),
               RUA_HARNESS_SAM3_URL="http://127.0.0.1:18300", RUA_HARNESS_STREAM="1",
               TMPDIR=str(temp), XDG_CACHE_HOME=str(cache), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    if args.script:
        env["RUA_HARNESS_SCRIPT"] = str(Path(args.script).resolve())
    else:
        env.pop("RUA_HARNESS_SCRIPT", None)
    return env


def serve(args):
    sys.path[:0] = [str(STAGE), str(STAGE / "XPolicyLab")]
    from XPolicyLab.policy.RuaHarness.model import Model
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig
    cfg = yaml.safe_load((ROOT / "xpolicylab/RuaHarness/deploy.yml").read_text())
    cfg.update(host="127.0.0.1", port=args.port, env_cfg_type="arx_x5", action_type="joint",
               task_name=args.task, seed=0, bench_name="RoboDojo")
    asyncio.run(PolicyServer(Model(cfg), PolicyServerConfig(host="127.0.0.1", port=args.port)).serve_forever())


def stop_process(proc):
    if proc is not None and proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def run_one(args, task, gpu):
    task_dir = args.output / task
    status_file = task_dir / "collection.json"
    if status_file.exists():
        return json.loads(status_file.read_text())
    task_dir.mkdir(parents=True, exist_ok=True)
    if (task_dir / "trajectory.h5").exists():
        raise RuntimeError(f"Unfinished trajectory exists: {task_dir}; inspect it before retrying")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = environment(args, task, gpu, task_dir)
    print(f"START {task} GPU={gpu} port={port}", flush=True)
    start = time.monotonic()
    policy = sim = None
    status = {"task": task, "seed": 0, "requested_layout": 0, "gpu": gpu}
    try:
        with (task_dir / "policy.log").open("w") as log:
            policy = subprocess.Popen([POLICY_PYTHON, str(Path(__file__).resolve()), "serve", "--task", task,
                                       "--port", str(port)], env=env, stdout=log, stderr=subprocess.STDOUT,
                                      cwd=STAGE, start_new_session=True)
        ready = False
        for _ in range(120):
            if policy.poll() is not None:
                raise RuntimeError("Policy startup failed; see policy.log")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    ready = True
                    break
            except OSError:
                time.sleep(0.5)
        if not ready:
            raise TimeoutError("Policy server startup timeout")
        # No credential or model proxy configuration is inherited by the simulator.
        sim_env = {k: v for k, v in env.items() if k not in ("RUA_HARNESS_API_KEY_FILE", "RUA_HARNESS_API_PROXY")}
        cmd = [SIM_PYTHON, "-u", str(STAGE / "src/eval_client/main.py"), "--task_name", task,
               "--env_cfg_type", "arx_x5", "--num_envs", "1", "--enable_cameras", "--headless",
               "--device_id", str(gpu), "--policy_name", "RuaHarness", "--port", str(port),
               "--host", "127.0.0.1", "--protocol", "ws", "--additional_info", "rua_harness_collection",
               "--seed", "0", "--kit_args", "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"]
        with (task_dir / "simulator.log").open("w") as log:
            sim = subprocess.Popen(cmd, env=sim_env, cwd=STAGE, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        status["simulator_exit"] = sim.wait(timeout=args.timeout)
        results = sorted((task_dir / "episodes").glob("*/result.json"))
        status["episodes"] = [str(p.relative_to(args.output)) for p in results]
        if len(results) != 1:
            raise RuntimeError(f"Expected exactly one episode, found {len(results)}")
        result = json.loads(results[0].read_text())
        status.update(success=result["success"], progress=result.get("progress"), steps=result.get("step"),
                      end=result.get("end"), turns=result.get("turns"), status="collected")
        if not (task_dir / "trajectory.h5").exists():
            raise RuntimeError("Missing trajectory.h5")
    except Exception as exc:
        status.update(status="infrastructure_error", error=f"{type(exc).__name__}: {exc}")
    finally:
        stop_process(sim)
        stop_process(policy)
        status["wall_s"] = round(time.monotonic() - start, 3)
        write_json(status_file, status)
    print("RESULT", json.dumps(status), flush=True)
    return status


def summarize(output):
    results, rows, requests, native_calls = [], [], [], []
    def records(path):
        for line in path.read_text().splitlines():
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # A live writer may not have finished the final JSONL record yet.
                continue
    for status in sorted(output.glob("*/collection.json")):
        results.append(json.loads(status.read_text()))
    for path in sorted(output.glob("*/episodes/*/cells.jsonl")):
        for cell in records(path):
            for i, call in enumerate(cell["calls"]):
                rows.append({"task": path.parents[2].name, "episode": path.parent.name,
                             "turn": cell["turn"], "cell": cell["cell"], "call": i + 1, **call})
    for path in sorted(output.glob("*/episodes/*/events.jsonl")):
        for event in records(path):
            if event.get("kind") == "request":
                requests.append({"task": path.parents[2].name, **event})
            elif event.get("kind") == "tool_call_timing":
                native_calls.append({"task": path.parents[2].name, **event})
    for name, data in (("tool_timings.csv", rows), ("gpt_requests.csv", requests),
                       ("native_tool_timings.csv", native_calls)):
        if data:
            with (output / name).open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in data for k in row)))
                writer.writeheader()
                writer.writerows(data)
    stats = {}
    for name in sorted({r["name"] for r in rows}):
        selected = [r for r in rows if r["name"] == name]
        stats[name] = {"calls": len(selected)}
        for metric in ("s", "simulator_s", "simulator_wait_s", "recording_s", "non_sim_s", "host_s"):
            values = [r[metric] for r in selected if metric in r]
            if values:
                stats[name][metric] = {"total": sum(values), "mean": float(np.mean(values)),
                                       "p50": float(np.median(values)), "p95": float(np.percentile(values, 95))}
    summary = {"tasks": results, "collected": sum(r["status"] == "collected" for r in results),
               "successes": sum(r.get("success", False) for r in results), "tools": stats,
               "timing_definitions": {
                   "s": "robot call wall time, including sending the result to the Python worker",
                   "simulator_s": "simulator take_action + get_obs wall time (includes rendering and observation capture)",
                   "simulator_wait_s": "policy wait for each action/observation round trip; includes IPC and client recording",
                   "non_sim_s": "s minus simulator_s; includes transport and recording overhead",
                   "host_s": "s minus simulator_wait_s; policy-side planning, perception, and tool overhead",
                   "gpt_requests.csv": "separate model request attempts; not included in robot tool timings"}}
    write_json(output / "summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "serve", "collect", "summarize"))
    p.add_argument("--output", type=Path, default=ROOT / "results/robodojo")
    p.add_argument("--tasks", nargs="*")
    p.add_argument("--gpus", nargs="+", default=["0"])
    p.add_argument("--key-file", default=os.environ.get("OPENAI_API_KEY_FILE", ""))
    p.add_argument("--proxy", default="")
    p.add_argument("--api-base", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    p.add_argument("--model", default="gpt-6-astra")
    p.add_argument("--transport", choices=("responses", "chat"), default="responses")
    p.add_argument("--reasoning-effort", default="xhigh")
    p.add_argument("--history-reasoning", action="store_true")
    p.add_argument("--max-turns", type=int, default=100)
    p.add_argument("--timeout", type=float, default=12000)
    p.add_argument("--script")
    p.add_argument("--port", type=int)
    p.add_argument("--task")
    args = p.parse_args()
    args.output = args.output.resolve()
    if args.command == "prepare":
        prepare()
    elif args.command == "serve":
        serve(args)
    elif args.command == "summarize":
        summary = summarize(args.output)
        print(json.dumps({k: summary[k] for k in ("collected", "successes")}))
    else:
        prepare()
        tasks = args.tasks or sorted(p.stem for p in (ROOT / "prompts/ladders").glob("*.md") if p.name != "README.md")
        args.output.mkdir(parents=True, exist_ok=True)
        manifest = {"tasks": tasks, "seed": 0, "layout": 0, "model": args.model, "skills": True,
                    "api": args.transport, "api_base": args.api_base,
                    "reasoning_effort": args.reasoning_effort, "history_reasoning": args.history_reasoning,
                    "head_depth": "simulator approximate_depth (uint16 mm); no synthetic noise added",
                    "returned_depth_position_resolution_m": 0.01, "wrist_depth": False, "gpus": args.gpus, "max_turns": args.max_turns,
                    "script": args.script, "policy_python": POLICY_PYTHON, "simulator_python": SIM_PYTHON}
        if not (args.output / "manifest.json").exists():
            write_json(args.output / "manifest.json", manifest)
        def slot(gpu, group):
            for task in group:
                result = run_one(args, task, gpu)
                if result["status"] == "infrastructure_error":
                    print(f"HALTING slot {gpu} after infrastructure error in {task}", flush=True)
                    break
        with ThreadPoolExecutor(len(args.gpus)) as pool:
            jobs = [pool.submit(slot, gpu, tasks[i::len(args.gpus)]) for i, gpu in enumerate(args.gpus)]
            while not all(j.done() for j in jobs):
                summarize(args.output)
                time.sleep(10)
            for job in jobs:
                job.result()
        summarize(args.output)


if __name__ == "__main__":
    main()
