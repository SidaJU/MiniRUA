"""LIBERO 4-suite Official Baseline Online GRPO (Full-Parameter FSDP ZeRO-2).

Supports:
- Full-parameter fine-tuning (no LoRA) with PyTorch native FSDP (SHARD_GRAD_OP) via torchrun
  and single-process 1-GPU / 2-GPU fallback
- Automatic Rank-0 vLLM restart between steps for full-weight synchronization
- One-switch Fork-GRPO (--enable-fork)
- --memory-mode none|dual|spatial|episodic
- --mix-k2: 50% K=2 truncated window + 50% full history during RL training
- Held-out validation on every eval step
"""

from __future__ import annotations

import argparse
import atexit
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import functools
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time
from typing import Any

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
from fork_utils import (
    ForkStatsTracker,
    compute_efficiency_rewards,
    select_fork_candidates_from_meta,
)

import httpx
import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration


class VLLMManager:
    """Rank-0 managed vLLM process for full-weight synchronization across RL steps."""

    def __init__(
        self,
        *,
        serve_script: Path,
        python_bin: str,
        gpu: str,
        port: int,
        served_name: str,
        max_model_len: int,
        gpu_mem_util: float,
        max_new_tokens: int,
        max_num_seqs: int,
        log_path: Path,
        host: str = "127.0.0.1",
    ):
        self.serve_script = serve_script
        self.python_bin = python_bin
        self.gpu = str(gpu).strip()
        self.port = int(port)
        self.served_name = served_name
        self.max_model_len = int(max_model_len)
        self.gpu_mem_util = float(gpu_mem_util)
        self.max_new_tokens = int(max_new_tokens)
        self.max_num_seqs = int(max_num_seqs)
        self.log_path = log_path
        self.host = host
        self.proc: subprocess.Popen[Any] | None = None
        self.log_fh: Any = None
        self.current_model_path: Path | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self, model_path: Path, *, tag: str = "init", timeout_s: int = 360) -> None:
        self.stop()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_fh = self.log_path.open("a")
        self.log_fh.write(
            f"\n========== [VLLMManager] START tag={tag} model={model_path} "
            f"gpu={self.gpu} port={self.port} max_model_len={self.max_model_len} ==========\n"
        )
        self.log_fh.flush()

        env = os.environ.copy()
        env.update({
            "MODEL_PATH": str(model_path),
            "SERVED_NAME": self.served_name,
            "CUDA_VISIBLE_DEVICES": self.gpu,
            "TP_SIZE": "1",
            "HOST": self.host,
            "PORT": str(self.port),
            "GPU_MEM_UTIL": str(self.gpu_mem_util),
            "MAX_MODEL_LEN": str(self.max_model_len),
            "MAX_NEW_TOKENS": str(self.max_new_tokens),
            "MAX_NUM_SEQS": str(self.max_num_seqs),
            "PYTHON_BIN": self.python_bin,
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "HF_HUB_OFFLINE": "1",
            "VLLM_NO_USAGE_STATS": "1",
        })
        cmd = [
            "bash", str(self.serve_script),
            "--attention-config", '{"backend":"TRITON_ATTN"}',
            "--mm-encoder-attn-backend", "TORCH_SDPA",
        ]
        t0 = time.monotonic()
        print(
            f"[VLLMManager] Starting vLLM ({tag}) from {model_path} on GPU {self.gpu} "
            f"(port={self.port}, max_model_len={self.max_model_len})...",
            flush=True,
        )
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=self.log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        health_url = f"{self.url}/health"
        with httpx.Client(trust_env=False, timeout=2.0) as client:
            for i in range(1, timeout_s + 1):
                if self.proc.poll() is not None:
                    rc = self.proc.returncode
                    self.stop()
                    raise RuntimeError(f"vLLM exited early (rc={rc}) during start(tag={tag}); check {self.log_path}")
                try:
                    if client.get(health_url).status_code == 200:
                        self.current_model_path = Path(model_path)
                        print(
                            f"[VLLMManager] vLLM READY ({tag}) after {time.monotonic() - t0:.1f}s!",
                            flush=True,
                        )
                        return
                except Exception:
                    pass
                if i % 30 == 0:
                    print(f"  [VLLMManager] waiting for vLLM ({tag})... {i}s", flush=True)
                time.sleep(1.0)
        self.stop()
        raise TimeoutError(f"vLLM did not become healthy within {timeout_s}s (tag={tag}); check {self.log_path}")

    def stop(self, *, wait_s: float = 20.0) -> None:
        proc = self.proc
        self.proc = None
        if proc is not None and proc.poll() is None:
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + wait_s
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.5)
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
            # Brief pause for GPU VRAM & TCP port release
            time.sleep(3.0)
        if self.log_fh is not None:
            try:
                self.log_fh.close()
            except Exception:
                pass
            self.log_fh = None

    def reload(self, new_model_path: Path, *, tag: str = "reload", timeout_s: int = 360) -> None:
        print(f"[VLLMManager] Reloading vLLM with new full weights ({tag}): {new_model_path}", flush=True)
        self.start(new_model_path, tag=tag, timeout_s=timeout_s)


def set_gateway_config(gw_base: str, *, model: str, temperature: float, records_dir: Path) -> None:
    with httpx.Client(trust_env=False, timeout=15.0) as client:
        resp = client.post(
            f"{gw_base}/_admin/config",
            json={"model": model, "temperature": temperature, "records_dir": str(records_dir)},
        )
        resp.raise_for_status()


def run_one_episode(
    root: Path,
    harness_python: str,
    libero_python: str,
    mesa_dir: str,
    sam3_url: str,
    geo3d_url: str,
    depth_source: str,
    gw_base: str,
    model_name: str,
    task: str,
    seed: int,
    ep_tag: str,
    ep_out_dir: Path,
    max_turns: int,
    memory_mode: str = "none",
    history_turns: int = 0,
    keep_start_pictures: bool = True,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    """Execute one LIBERO episode via rua_harness.benches.run and return parsed summary."""
    ep_out_dir.mkdir(parents=True, exist_ok=True)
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
        "PYTHONPATH": str(root / "harness/src"),
        "OPENAI_API_KEY": "dummy",
        "PYTHONNOUSERSITE": "1",
    })
    ep_record_root = ep_out_dir / ep_tag
    ep_record_root.mkdir(parents=True, exist_ok=True)
    cmd = [
        harness_python, "-m", "rua_harness.benches.run",
        "--bench", "libero",
        "--task", task,
        "--seed", str(seed),
        "--profile", "libero",
        "--python", libero_python,
        "--out", str(ep_record_root),
        "--set", f"api_base={gw_base}/ep/{ep_tag}/v1",
        "--set", f"model={model_name}",
        "--set", "responses=false",
        "--set", "stream=false",
        "--set", f"max_turns={max_turns}",
        "--set", f"max_tokens={max_tokens}",
        "--set", f"sam3_url={sam3_url}",
        "--set", f"depth_source={depth_source}",
        "--set", "api_key_file=",
    ]
    if geo3d_url:
        cmd.extend(["--set", f"geo3d_url={geo3d_url}"])
    if memory_mode != "none":
        cmd.extend(["--set", f"memory_mode={memory_mode}"])
    if history_turns > 0:
        cmd.extend([
            "--set", f"history_turns={history_turns}",
            "--set", f"keep_start_pictures={'true' if keep_start_pictures else 'false'}",
        ])

    t0 = time.monotonic()
    summary: dict[str, Any] = {
        "ep_tag": ep_tag,
        "task": task,
        "seed": seed,
        "history_turns": history_turns,
        "memory_mode": memory_mode,
        "success": False,
        "turns": 0,
        "end": "error",
        "seconds": 0.0,
        "record": None,
        "errors": [],
    }
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        summary["end"] = "timeout"
        summary["seconds"] = round(time.monotonic() - t0, 2)
        summary["errors"] = ["timeout after 900s"]
        return summary
    dt = time.monotonic() - t0
    summary["seconds"] = round(dt, 2)
    for line in reversed(proc.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
                summary.update(parsed)
                summary["seconds"] = round(dt, 2)
                break
            except Exception:
                pass
    if proc.returncode != 0 and not summary["errors"]:
        summary["errors"] = [f"rc={proc.returncode}: {proc.stderr[-400:]}"]
    return summary


def _harness_cpu_env(root: Path, mesa_dir: str) -> dict[str, str]:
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
        "LIBERO_CONFIG_PATH": str(root / "work/envs/libero/etc/libero"),
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "PYTHONPATH": f"{root}:{root / 'harness/src'}",
        "OPENAI_API_KEY": "dummy",
        "HF_HUB_OFFLINE": "1",
        "PYTHONNOUSERSITE": "1",
        "MINIRUA_ROOT": str(root),
    })
    return env


def _run_fork_cli(
    cmd: list[str],
    env: dict[str, str],
    base_summary: dict[str, Any],
    timeout_s: int = 900,
) -> dict[str, Any]:
    t0 = time.monotonic()
    summary = dict(base_summary)
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        summary["end"] = "timeout"
        summary["seconds"] = round(time.monotonic() - t0, 2)
        summary["errors"] = [f"timeout after {timeout_s}s"]
        return summary
    dt = time.monotonic() - t0
    summary["seconds"] = round(dt, 2)
    for line in reversed(proc.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
                summary.update(parsed)
                summary["seconds"] = round(dt, 2)
                break
            except Exception:
                pass
    if proc.returncode != 0 and not summary.get("errors"):
        summary["errors"] = [f"rc={proc.returncode}: {proc.stderr[-400:]}"]
    return summary


def run_fork_root_episode(
    root: Path,
    harness_python: str,
    libero_python: str,
    mesa_dir: str,
    sam3_url: str,
    geo3d_url: str,
    depth_source: str,
    gw_base: str,
    model_name: str,
    task: str,
    seed: int,
    ep_tag: str,
    ep_out_dir: Path,
    max_turns: int,
    memory_mode: str = "none",
    history_turns: int = 0,
    keep_start_pictures: bool = True,
    max_tokens: int = 2048,
    min_remaining_steps: int = 150,
    temperature: float = 0.7,
) -> dict[str, Any]:
    ep_record_root = ep_out_dir / ep_tag
    ep_record_root.mkdir(parents=True, exist_ok=True)
    cli = str(Path(__file__).resolve().parent / "fork_rollout_cli.py")
    cmd = [
        harness_python, cli,
        "--mode", "root",
        "--task", task,
        "--seed", str(seed),
        "--profile", "libero",
        "--ep-tag", ep_tag,
        "--out-dir", str(ep_record_root),
        "--gw-url", gw_base,
        "--model", model_name,
        "--sam3-url", sam3_url,
        "--geo3d-url", geo3d_url,
        "--depth-source", depth_source,
        "--memory-mode", memory_mode,
        "--history-turns", str(history_turns),
        "--keep-start-pictures", "1" if keep_start_pictures else "0",
        "--max-turns", str(max_turns),
        "--max-tokens", str(max_tokens),
        "--temp", str(temperature),
        "--min-remaining-steps", str(min_remaining_steps),
        "--libero-python", libero_python,
    ]
    base_summary: dict[str, Any] = {
        "ep_tag": ep_tag, "task": task, "seed": seed,
        "history_turns": history_turns, "memory_mode": memory_mode,
        "success": False, "turns": 0, "step": -1, "horizon": 520,
        "end": "error", "seconds": 0.0, "record": None, "errors": [],
        "fork_turn": 0, "fork_step": 0, "snap_file": "",
    }
    return _run_fork_cli(cmd, _harness_cpu_env(root, mesa_dir), base_summary)


def run_fork_branch_episode(
    root: Path,
    harness_python: str,
    libero_python: str,
    mesa_dir: str,
    sam3_url: str,
    geo3d_url: str,
    depth_source: str,
    gw_base: str,
    model_name: str,
    task: str,
    seed: int,
    ep_tag: str,
    ep_out_dir: Path,
    max_turns: int,
    restore_snap: str,
    snap_key: str,
    temperature: float,
    memory_mode: str = "none",
    history_turns: int = 0,
    keep_start_pictures: bool = True,
    max_tokens: int = 2048,
    min_remaining_steps: int = 150,
) -> dict[str, Any]:
    ep_record_root = ep_out_dir / ep_tag
    ep_record_root.mkdir(parents=True, exist_ok=True)
    cli = str(Path(__file__).resolve().parent / "fork_rollout_cli.py")
    cmd = [
        harness_python, cli,
        "--mode", "fork",
        "--task", task,
        "--seed", str(seed),
        "--profile", "libero",
        "--ep-tag", ep_tag,
        "--out-dir", str(ep_record_root),
        "--gw-url", gw_base,
        "--model", model_name,
        "--sam3-url", sam3_url,
        "--geo3d-url", geo3d_url,
        "--depth-source", depth_source,
        "--memory-mode", memory_mode,
        "--history-turns", str(history_turns),
        "--keep-start-pictures", "1" if keep_start_pictures else "0",
        "--max-turns", str(max_turns),
        "--max-tokens", str(max_tokens),
        "--temp", str(temperature),
        "--use-request-temp",
        "--min-remaining-steps", str(min_remaining_steps),
        "--restore-snap", restore_snap,
        "--snap-key", snap_key,
        "--libero-python", libero_python,
    ]
    base_summary: dict[str, Any] = {
        "ep_tag": ep_tag, "task": task, "seed": seed,
        "history_turns": history_turns, "memory_mode": memory_mode,
        "success": False, "turns": 0, "step": -1, "horizon": 520,
        "end": "error", "seconds": 0.0, "record": None, "errors": [],
        "fork_turn": 0, "fork_step": 0, "snap_key": snap_key,
    }
    return _run_fork_cli(cmd, _harness_cpu_env(root, mesa_dir), base_summary)


def decode_data_url_image(url: str) -> Image.Image:
    _, b64 = url.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def convert_openai_messages_to_hf(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI chat completions messages (including images and tool_calls) to HF processor messages."""
    hf_msgs: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        content = msg.get("content")
        out: dict[str, Any] = {"role": role}
        if isinstance(content, list):
            parts = []
            for item in content:
                if item.get("type") == "text":
                    parts.append({"type": "text", "text": item.get("text", "")})
                elif item.get("type") == "image_url":
                    url = item["image_url"]["url"]
                    parts.append({"type": "image", "image": decode_data_url_image(url)})
            out["content"] = parts
        else:
            out["content"] = content or ""

        if msg.get("tool_calls"):
            parsed_calls = []
            for tc in msg["tool_calls"]:
                tc_copy = json.loads(json.dumps(tc))
                fn = tc_copy.get("function") or {}
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"])
                    except Exception:
                        fn["arguments"] = {"raw": fn["arguments"]}
                parsed_calls.append(tc_copy)
            out["tool_calls"] = parsed_calls
        hf_msgs.append(out)
    return hf_msgs


def _split_message_turns(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    """Split conversation into (header=[system, task_card], list_of_turns) where each turn starts at assistant."""
    header: list[dict[str, Any]] = []
    turns: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    seen_assistant = False
    for msg in messages:
        if msg.get("role") == "assistant":
            if cur:
                turns.append(cur)
            cur = [msg]
            seen_assistant = True
        elif not seen_assistant:
            header.append(msg)
        else:
            cur.append(msg)
    if cur:
        turns.append(cur)
    return header, turns


def build_trajectory_inputs(
    processor: Any,
    gw_ep_dir: Path,
    max_seq_len: int,
    prefix_mask_turns: int = 0,
) -> tuple[dict[str, torch.Tensor], torch.Tensor] | None:
    """Reconstruct multi-turn trajectory (preserving tool_calls & tail turns within max_seq_len) and build mask.

    When ``prefix_mask_turns > 0`` (Fork-GRPO branches), assistant tokens from the first
    ``prefix_mask_turns`` original turns are excluded from the loss mask so credit assignment
    applies strictly to the forked suffix.
    """
    if not gw_ep_dir.exists():
        return None
    turn_dirs = sorted([d for d in gw_ep_dir.iterdir() if d.is_dir() and d.name.isdigit()])
    if not turn_dirs:
        return None
    last_turn = turn_dirs[-1]
    req_path = last_turn / "request.json"
    resp_path = last_turn / "response.json"
    if not req_path.exists() or not resp_path.exists():
        return None

    req = json.loads(req_path.read_text())
    resp = json.loads(resp_path.read_text())
    choices = resp.get("choices") or []
    if not choices:
        return None
    last_assistant = choices[0].get("message") or {}
    if not (last_assistant.get("content") or last_assistant.get("tool_calls")):
        return None

    usage = resp.get("usage") or {}
    vllm_prompt_tokens = usage.get("prompt_tokens")

    tools = req.get("tools")
    messages = list(req["messages"])
    messages.append(last_assistant)
    header, turns = _split_message_turns(messages)
    if not turns:
        return None

    # Runtime token-consistency check against vLLM usage.prompt_tokens on the exact wire request
    if isinstance(vllm_prompt_tokens, int) and vllm_prompt_tokens > 0:
        try:
            hf_req_only = convert_openai_messages_to_hf(list(req["messages"]))
            req_check = processor.apply_chat_template(
                hf_req_only,
                tools=tools,
                tokenize=True,
                enable_thinking=False,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            retok_prompt = int(req_check["input_ids"][0].numel())
            if retok_prompt != vllm_prompt_tokens:
                print(
                    f"[TokenCheck MISMATCH] {gw_ep_dir.name}: vllm_prompt={vllm_prompt_tokens} "
                    f"vs hf_retok={retok_prompt} (diff={retok_prompt - vllm_prompt_tokens:+d}) -> SKIP",
                    flush=True,
                )
                return None
        except Exception as exc:
            print(f"[TokenCheck WARN] {gw_ep_dir.name}: failed prompt check ({exc})", flush=True)

    inputs = None
    kept_k = len(turns)
    for k in range(len(turns), 0, -1):
        cand_msgs = header + [m for t in turns[-k:] for m in t]
        hf_msgs = convert_openai_messages_to_hf(cand_msgs)
        cand_inputs = processor.apply_chat_template(
            hf_msgs,
            tools=tools,
            tokenize=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        )
        if cand_inputs["input_ids"][0].numel() <= max_seq_len:
            inputs = cand_inputs
            kept_k = k
            break

    if inputs is None:
        return None

    dropped_head = len(turns) - kept_k
    masked_asst_turns = max(0, int(prefix_mask_turns) - dropped_head)

    input_ids = inputs["input_ids"][0]
    tok = processor.tokenizer
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    prefix_ids = tok.encode("assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)

    ids_list = input_ids.tolist()
    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    i = 0
    n = len(ids_list)
    plen = len(prefix_ids)
    asst_idx = 0
    while i < n:
        if ids_list[i] == im_start and ids_list[i + 1 : i + 1 + plen] == prefix_ids:
            train_this_turn = asst_idx >= masked_asst_turns
            j = i + 1 + plen
            while j < n and ids_list[j] != im_end:
                if train_this_turn:
                    mask[j] = True
                j += 1
            if j < n and ids_list[j] == im_end:
                if train_this_turn:
                    mask[j] = True
                j += 1
            asst_idx += 1
            i = j
        else:
            i += 1

    if int(mask.sum().item()) == 0:
        return None
    # Verify assistant-turn mask coverage against actual <|im_start|>assistant headers
    asst_hdr = tok.encode("assistant\n", add_special_tokens=False)
    n_asst = sum(1 for idx in range(n - len(asst_hdr)) if ids_list[idx] == im_start and ids_list[idx + 1 : idx + 1 + len(asst_hdr)] == asst_hdr)
    n_matched = sum(1 for idx in range(n - plen) if ids_list[idx] == im_start and ids_list[idx + 1 : idx + 1 + plen] == prefix_ids)
    if n_asst > 0 and n_matched != n_asst:
        print(
            f"[TokenCheck MASK WARN] {gw_ep_dir.name}: matched {n_matched}/{n_asst} assistant turns -> SKIP",
            flush=True,
        )
        return None
    return dict(inputs), mask


def _to_dev(obj: Any, dev: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj if obj.device == dev else obj.to(dev)
    if isinstance(obj, tuple):
        return tuple(_to_dev(x, dev) for x in obj)
    if isinstance(obj, list):
        return [_to_dev(x, dev) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_dev(v, dev) for k, v in obj.items()}
    return obj


def shard_model_two_gpus(model: nn.Module) -> tuple[torch.device, torch.device]:
    """Split Qwen3_5ForConditionalGeneration across cuda:0 and cuda:1 (single-process fallback).

    Keeps lm_head on cuda:0 alongside embed_tokens to preserve tie_word_embeddings=True.
    """
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    lm = model.model.language_model
    n_layers = len(lm.layers)
    split = n_layers // 2

    model.model.visual.to(dev0)
    lm.embed_tokens.to(dev0)
    lm.rotary_emb.to(dev0)
    for layer in lm.layers[:split]:
        layer.to(dev0)

    for layer in lm.layers[split:]:
        layer.to(dev1)
        layer.register_forward_pre_hook(
            lambda _mod, args, kwargs: (_to_dev(args, dev1), _to_dev(kwargs, dev1)),
            with_kwargs=True,
        )
    lm.norm.to(dev1)
    model.lm_head.to(dev0)

    print(
        f"[Trainer] Sharded model across 2 GPUs: visual + embed + lm_head + layers[0:{split}] on cuda:0, "
        f"layers[{split}:{n_layers}] + norm on cuda:1",
        flush=True,
    )
    return dev0, dev1


class GRPOFullModel(nn.Module):
    """FSDP-friendly wrapper computing chunked token-mean GRPO loss on assistant tokens."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self,
        inputs: dict[str, torch.Tensor],
        assistant_mask: torch.Tensor,
        advantage: float,
    ) -> tuple[torch.Tensor, int]:
        return compute_trajectory_loss(self.model, inputs, assistant_mask, advantage, None)


def compute_trajectory_loss(
    model: nn.Module,
    inputs: dict[str, torch.Tensor],
    assistant_mask: torch.Tensor,
    advantage: float,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, int]:
    """Compute token-mean GRPO loss (-adv * logp) only on assistant tokens."""
    if device is not None:
        in_dev = device
    else:
        in_dev = model.model.language_model.embed_tokens.weight.device
    model_inputs = {
        k: (v.to(in_dev) if isinstance(v, torch.Tensor) else v)
        for k, v in inputs.items()
    }
    input_ids = model_inputs["input_ids"]
    labels = input_ids[:, 1:]
    if int(assistant_mask[1:].sum().item()) == 0:
        return torch.zeros((), device=model.lm_head.weight.device), 0

    outputs = model.model(**model_inputs, use_cache=False)
    hidden = outputs.last_hidden_state[:, :-1, :][0]
    hidden_dev = hidden.device
    lm_dev = model.lm_head.weight.device

    target_mask = assistant_mask[1:].to(hidden_dev)
    n_tok = int(target_mask.sum().item())
    if n_tok == 0:
        return torch.zeros((), device=lm_dev), 0

    sel_hidden = hidden[target_mask]
    sel_labels = labels[0].to(hidden_dev)[target_mask].to(lm_dev)

    chunk = 256
    total_nll = torch.zeros((), device=lm_dev, dtype=torch.float32)
    for start in range(0, n_tok, chunk):
        h_c = sel_hidden[start : start + chunk].to(lm_dev)
        l_c = sel_labels[start : start + chunk]
        logits_c = model.lm_head(h_c).float()
        total_nll = total_nll + F.cross_entropy(logits_c, l_c, reduction="sum")

    loss = float(advantage) * (total_nll / n_tok)
    return loss, n_tok


def save_full_checkpoint(
    *,
    is_fsdp: bool,
    rank: int,
    model_or_fsdp: nn.Module,
    raw_model: nn.Module,
    processor: Any,
    optimizer: torch.optim.Optimizer,
    step_next: int,
    ckpt_dir: Path,
) -> None:
    """Save full HuggingFace safetensors checkpoint (rank 0) and per-rank optimizer state."""
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    if is_fsdp:
        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model_or_fsdp, StateDictType.FULL_STATE_DICT, cfg):
            full_sd = model_or_fsdp.state_dict()
        if rank == 0:
            stripped_sd = {
                (k[len("model."):] if k.startswith("model.") else k): v
                for k, v in full_sd.items()
            }
            raw_model.save_pretrained(str(ckpt_dir), state_dict=stripped_sd, safe_serialization=True)
            processor.save_pretrained(str(ckpt_dir))
            del stripped_sd
        del full_sd
        dist.barrier()
    else:
        raw_model.save_pretrained(str(ckpt_dir), safe_serialization=True)
        processor.save_pretrained(str(ckpt_dir))

    torch.save({"step": step_next, "optimizer": optimizer.state_dict()}, ckpt_dir / f"optimizer_rank{rank}.pt")
    if is_fsdp:
        dist.barrier()


def prune_old_checkpoints(
    ckpt_root: Path,
    *,
    latest_step: int,
    keep_last: int,
    eval_every: int,
    total_steps: int,
) -> None:
    """Prune stale optimizer files and old full checkpoints while preserving eval milestones."""
    if not ckpt_root.exists():
        return
    step_dirs: list[tuple[int, Path]] = []
    for p in ckpt_root.iterdir():
        if p.is_dir() and p.name.startswith("step_"):
            try:
                s = int(p.name.split("_", 1)[1])
            except ValueError:
                continue
            step_dirs.append((s, p))
    step_dirs.sort(key=lambda x: x[0])

    # Always remove stale optimizer_rank*.pt from non-latest checkpoints to save disk
    for s, p in step_dirs:
        if s < latest_step:
            for opt_f in p.glob("optimizer*.pt"):
                try:
                    opt_f.unlink()
                except OSError:
                    pass

    if keep_last <= 0 or len(step_dirs) <= keep_last:
        return

    keep_recent = {s for s, _ in step_dirs[-keep_last:]}
    for s, p in step_dirs:
        if s in keep_recent:
            continue
        if s == total_steps:
            continue
        if eval_every > 0 and s % eval_every == 0:
            continue
        try:
            shutil.rmtree(p)
            print(f"[Ckpt] Pruned old checkpoint: {p.name}", flush=True)
        except OSError as exc:
            print(f"[Ckpt WARN] Failed to prune {p.name}: {exc}", flush=True)


class InitialStateSampling:
    """Official Fast-RUA style adaptive initial-state downweighting.

    - Key: (task, seed, window_tag) where window_tag in {"k2", "full"}.
    - An all-success group (all reward == 1.0) marks that state downweighted,
      skipping it with `skip_probability` (default 0.8) on future draws.
    - All-failure groups are NOT downweighted.
    - Recovery probes: if a downweighted state is sampled (1 - skip_probability)
      and produces >= `recovery_min_failures` failures for `recovery_groups`
      consecutive groups, it is un-downweighted.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        skip_probability: float = 0.8,
        recovery_groups: int = 1,
        recovery_min_failures: int = 2,
        seed: int = 42,
    ):
        self.enabled = enabled
        self.skip_probability = skip_probability
        self.recovery_groups = recovery_groups
        self.recovery_min_failures = recovery_min_failures
        self.rng = random.Random(seed)
        self.states: dict[tuple[str, int, str], dict[str, Any]] = {}
        self.skipped_total = 0
        self.recoveries_total = 0

    @property
    def downweighted_count(self) -> int:
        return sum(1 for st in self.states.values() if st["downweighted"])

    def accept(self, key: tuple[str, int, str]) -> bool:
        if not self.enabled:
            return True
        st = self.states.get(key)
        if st is not None and st["downweighted"] and self.rng.random() < self.skip_probability:
            self.skipped_total += 1
            return False
        return True

    def observe(self, key: tuple[str, int, str], rewards: list[float] | np.ndarray) -> None:
        vals = [float(v) for v in rewards]
        st = self.states.setdefault(key, {"judged": 0, "all_one": 0, "downweighted": False, "streak": 0})
        st["judged"] += 1
        if all(v == 1.0 for v in vals):
            st["all_one"] += 1
            st["downweighted"] = True
            st["streak"] = 0
        elif st["downweighted"]:
            n_fail = sum(1 for v in vals if v != 1.0)
            if n_fail >= self.recovery_min_failures:
                st["streak"] += 1
                if st["streak"] >= self.recovery_groups:
                    st["downweighted"] = False
                    st["streak"] = 0
                    self.recoveries_total += 1
            else:
                st["streak"] = 0

    def draw_candidate(
        self,
        pool: list[tuple[str, int]],
        window_tag: str,
        exclude_keys: set[tuple[str, int, str]],
    ) -> tuple[str, int]:
        candidates = [(t, s) for (t, s) in pool if (t, s, window_tag) not in exclude_keys]
        if not candidates:
            candidates = list(pool)
        last = candidates[0]
        for _ in range(64):
            task, seed = self.rng.choice(candidates)
            last = (task, seed)
            if self.accept((task, seed, window_tag)):
                return task, seed
        return last


def write_progress_md(
    run_dir: Path,
    title: str,
    history: list[dict[str, Any]],
    fork_tracker: ForkStatsTracker | None = None,
    fork_enabled: bool = False,
) -> None:
    lines = [
        f"# {title}",
        "",
        "| Step | Policy | Train Success | Valid / Gen Groups | Fork (V/T\\|R) | Gen Batches | Used Trajs | Val K=2 | Val Full | Val Combined | Avg Turns | Loss | Grad Norm | DW/Skip | Step Time |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in history:
        if row.get("val_n"):
            vk2 = f"{row['val_k2_success']:.1%} ({row['val_k2_ok']}/{row['val_k2_n']})"
            vfull = f"{row['val_full_success']:.1%} ({row['val_full_ok']}/{row['val_full_n']})"
            vcomb = f"{row['val_success']:.1%} ({row['val_ok']}/{row['val_n']})"
        else:
            vk2 = vfull = vcomb = "-"
        if row.get("fork_enabled") or int(row.get("fork_triggers", 0)) > 0:
            fk_col = f"{row.get('fork_valid', 0)}/{row.get('fork_triggers', 0)}\\|{row.get('fork_rescued', 0)}"
        else:
            fk_col = "-"
        lines.append(
            f"| {row['step']} | `{row['policy']}` | "
            f"{row['train_success']:.1%} ({row['train_ok']}/{row['train_n']}) | "
            f"{row['valid_groups']}/{row['total_gen_groups']} | "
            f"{fk_col} | "
            f"{row['gen_batches']} | {row['used_trajs']} | "
            f"{vk2} | {vfull} | {vcomb} | {row['avg_turns']:.1f} | "
            f"{row['loss']:.4f} | {row['grad_norm']:.3f} | "
            f"{row['downweighted_states']}/{row['skipped_total']} | {row['step_seconds']:.1f}s |"
        )
    if fork_tracker is not None and (fork_enabled or fork_tracker.cum_triggers > 0):
        lines.extend(fork_tracker.markdown_section())
    (run_dir / "progress.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--model-path", type=Path, required=True)
    ap.add_argument("--run-title", default="LIBERO 4-Suite Official Baseline Online GRPO")
    ap.add_argument("--suites", default="libero_spatial,libero_object,libero_goal,libero_10")
    ap.add_argument("--train-seeds", type=int, default=10)  # official LEARN_SEEDS = 0..9
    ap.add_argument("--val-seed", type=int, default=10)     # official VALIDATION_SEEDS = 10..19 (TEST_SEEDS = 20..29 untouched)
    ap.add_argument("--eval-full-only", action="store_true", default=False)
    ap.add_argument("--vllm-url", default="http://127.0.0.1:18090")
    ap.add_argument("--gw-url", default="http://127.0.0.1:48720")
    ap.add_argument("--sam3-url", default="http://127.0.0.1:18310")
    ap.add_argument("--geo3d-url", default="")
    ap.add_argument("--depth-source", default="sim", choices=["sim", "vggt", "gs"])
    ap.add_argument("--memory-mode", default="none", choices=["none", "dual", "spatial", "episodic"])
    ap.add_argument("--mix-k2", action="store_true", default=False)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--groups-per-step", type=int, default=2)
    ap.add_argument("--target-valid-groups", type=int, default=3)
    ap.add_argument("--max-gen-batches", type=int, default=4)
    ap.add_argument("--initial-state-sampling", action="store_true", default=True)
    ap.add_argument("--skip-prob", type=float, default=0.8)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-turns", type=int, default=35)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-seq-len", type=int, default=47104)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--vllm-gpu", default="0")
    ap.add_argument("--vllm-port", type=int, default=18090)
    ap.add_argument("--vllm-served-name", default="fast-rua-4b")
    ap.add_argument("--vllm-max-model-len", type=int, default=49152)
    ap.add_argument("--vllm-gpu-mem-util", type=float, default=0.75)
    ap.add_argument("--vllm-max-new-tokens", type=int, default=2048)
    ap.add_argument("--vllm-max-num-seqs", type=int, default=16)
    ap.add_argument("--fsdp-sharding", default="SHARD_GRAD_OP", choices=["SHARD_GRAD_OP", "FULL_SHARD"])
    ap.add_argument("--keep-last-ckpts", type=int, default=2)
    ap.add_argument("--use-8bit-adam", action="store_true", default=False)
    ap.add_argument("--rollout-workers", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true", default=False)
    # Optional one-switch Fork-GRPO configuration (all OFF by default for exact baseline parity)
    ap.add_argument("--enable-fork", action="store_true", default=False)
    ap.add_argument("--fork-strategy", default="auto",
                    choices=["auto", "rescue_only", "milestone", "rollback", "both"])
    ap.add_argument("--fork-group-size", type=int, default=0,
                    help="Number of branches per fork trigger (0: same as --group-size).")
    ap.add_argument("--fork-temp", type=float, default=None,
                    help="Override fork temperature (default: 0.7 forward, 0.9 rollback).")
    ap.add_argument("--fork-min-rem", type=int, default=150,
                    help="Raw min remaining step budget (auto-scaled to 35%% of horizon).")
    ap.add_argument("--fork-on-sparse", dest="fork_on_sparse", action="store_true", default=True)
    ap.add_argument("--no-fork-on-sparse", dest="fork_on_sparse", action="store_false")
    ap.add_argument("--fork-dense-reward", action="store_true", default=False,
                    help="Optional remaining-step efficiency tie-breaker on forked groups.")
    args = ap.parse_args()

    eff_fork_k = int(args.fork_group_size) if int(args.fork_group_size) > 0 else int(args.group_size)
    root = Path(os.environ.get("MINIRUA_ROOT", Path(__file__).resolve().parents[2]))
    harness_py = str(root / "work/envs/harness/bin/python")
    libero_py = str(root / "work/envs/libero/bin/python")
    mesa_dir = str(root / "work/envs/mesa")

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_fsdp = world_size > 1
    if is_fsdp:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=2))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda:0")

    n_gpus = torch.cuda.device_count()
    gpu_names = ", ".join(torch.cuda.get_device_name(i) for i in range(n_gpus))
    if rank == 0:
        print(
            f"[Trainer] FULL-PARAMETER mode (is_fsdp={is_fsdp}, world_size={world_size}, "
            f"sharding={args.fsdp_sharding}, 8bit_adam={args.use_8bit_adam}) | "
            f"Loading {args.model_path} on {n_gpus} visible GPU(s): {gpu_names}...",
            flush=True,
        )
    processor = AutoProcessor.from_pretrained(str(args.model_path))
    raw_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(args.model_path), dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    for _p in raw_model.parameters():
        _p.requires_grad_(True)
    raw_model.train()
    raw_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    metrics_path_pre = args.run_dir / "metrics.jsonl"
    history_pre: list[dict[str, Any]] = []
    start_step_pre = 0
    resume_ckpt_pre: Path | None = None
    if rank == 0 and args.resume and metrics_path_pre.exists():
        for line in metrics_path_pre.read_text().splitlines():
            line = line.strip()
            if line:
                history_pre.append(json.loads(line))
        train_rows = [r for r in history_pre if int(r.get("train_n", 0)) > 0]
        if train_rows:
            cand_step = int(train_rows[-1]["step"]) + 1
            cand_dir = args.run_dir / "ckpt" / f"step_{cand_step:04d}"
            if (cand_dir / "config.json").exists():
                start_step_pre = cand_step
                resume_ckpt_pre = cand_dir
    if is_fsdp:
        meta = [start_step_pre, str(resume_ckpt_pre) if resume_ckpt_pre else ""]
        dist.broadcast_object_list(meta, src=0)
        start_step_pre = int(meta[0])
        resume_ckpt_pre = Path(meta[1]) if meta[1] else None

    if resume_ckpt_pre is not None:
        if rank == 0:
            print(f"[Trainer] Loading resumed full weights from {resume_ckpt_pre}...", flush=True)
        del raw_model
        raw_model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(resume_ckpt_pre), dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        for _p in raw_model.parameters():
            _p.requires_grad_(True)
        raw_model.train()
        raw_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if is_fsdp:
        wrap_cls: set[type[nn.Module]] = set()
        for mod in raw_model.modules():
            cname = type(mod).__name__
            if cname in ("Qwen3_5DecoderLayer", "Qwen3_5VisionBlock", "Qwen3_5TextDecoderLayer"):
                wrap_cls.add(type(mod))
        auto_wrap = (
            functools.partial(transformer_auto_wrap_policy, transformer_layer_cls=wrap_cls)
            if wrap_cls else None
        )
        shard_strategy = (
            ShardingStrategy.FULL_SHARD if args.fsdp_sharding == "FULL_SHARD" else ShardingStrategy.SHARD_GRAD_OP
        )
        mp = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.bfloat16,
        )
        wrapped = GRPOFullModel(raw_model)
        model_or_fsdp: nn.Module = FSDP(
            wrapped,
            sharding_strategy=shard_strategy,
            mixed_precision=mp,
            auto_wrap_policy=auto_wrap,
            device_id=device,
            use_orig_params=True,
        )
        trainable = [p for p in model_or_fsdp.parameters() if p.requires_grad]
    else:
        if n_gpus >= 2:
            device, _ = shard_model_two_gpus(raw_model)
        else:
            raw_model = raw_model.to(device)
        model_or_fsdp = GRPOFullModel(raw_model)
        trainable = [p for p in raw_model.parameters() if p.requires_grad]

    n_train = sum(p.numel() for p in trainable)
    if rank == 0:
        print(
            f"[Trainer] Full trainable params (local shard={is_fsdp}): {n_train:,} | "
            f"lr={args.lr} | memory_mode={args.memory_mode} | mix_k2={args.mix_k2}",
            flush=True,
        )
    if args.use_8bit_adam:
        import bitsandbytes as bnb
        optimizer: torch.optim.Optimizer = bnb.optim.AdamW8bit(trainable, lr=args.lr, weight_decay=0.0)
    else:
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)

    if resume_ckpt_pre is not None:
        opt_path = resume_ckpt_pre / f"optimizer_rank{rank}.pt"
        if opt_path.exists():
            opt_state = torch.load(opt_path, map_location="cpu")
            optimizer.load_state_dict(opt_state["optimizer"])
            if rank == 0:
                print(f"[Trainer] Restored optimizer state from {opt_path.name}", flush=True)

    sam3_urls = [u.strip() for u in str(args.sam3_url).split(",") if u.strip()]
    if not sam3_urls:
        sam3_urls = [args.sam3_url]
    if rank == 0:
        print(f"[Trainer] Using {len(sam3_urls)} SAM3 instance(s): {sam3_urls}", flush=True)

    vllm_mgr: VLLMManager | None = None
    if rank == 0:
        vllm_mgr = VLLMManager(
            serve_script=root / "serving" / "serve_vllm.sh",
            python_bin=str(root / "work" / "envs" / "server" / "bin" / "python"),
            gpu=args.vllm_gpu,
            port=args.vllm_port,
            served_name=args.vllm_served_name,
            max_model_len=args.vllm_max_model_len,
            gpu_mem_util=args.vllm_gpu_mem_util,
            max_new_tokens=args.vllm_max_new_tokens,
            max_num_seqs=args.vllm_max_num_seqs,
            log_path=args.run_dir / "vllm.log",
        )
        atexit.register(vllm_mgr.stop)
        init_serve_path = resume_ckpt_pre if resume_ckpt_pre is not None else args.model_path
        vllm_mgr.start(init_serve_path, tag=f"step_{start_step_pre:04d}")
    if is_fsdp:
        dist.barrier()

    # Train pool: official LEARN_SEEDS = 0..9 across configured suites (default: 4 suites x 10 tasks x 10 seeds = 400 states)
    suites = [s.strip() for s in str(args.suites).split(",") if s.strip()]
    train_pool = [(f"{suite}_t{t}", s) for suite in suites for t in range(10) for s in range(args.train_seeds)]
    # Held-out validation set from official VALIDATION_SEEDS (10..19); TEST_SEEDS (20..29) strictly reserved for final test
    eval_full = [(f"{suite}_t{t}", args.val_seed, 0) for suite in suites for t in range(10)]
    eval_k2 = [] if args.eval_full_only else [(f"{suite}_t{t}", args.val_seed, 2) for suite in suites for t in range(10)]
    eval_all = eval_k2 + eval_full
    print(
        f"[Trainer] Suites={suites} | train_pool={len(train_pool)} states | "
        f"val={len(eval_all)} eps (full={len(eval_full)}, k2={len(eval_k2)}, val_seed={args.val_seed})",
        flush=True,
    )

    sampler = InitialStateSampling(
        enabled=args.initial_state_sampling,
        skip_probability=args.skip_prob,
        recovery_groups=1,
        recovery_min_failures=2,
        seed=args.seed,
    )
    print(
        f"[Trainer] DAPO filter_groups enabled: target_valid_groups={args.target_valid_groups}, "
        f"max_gen_batches={args.max_gen_batches}, groups_per_batch={args.groups_per_step}, "
        f"initial_state_sampling={args.initial_state_sampling} (skip_prob={args.skip_prob})",
        flush=True,
    )

    metrics_path = args.run_dir / "metrics.jsonl"
    fork_tracker = ForkStatsTracker(args.run_dir)
    if args.enable_fork:
        print(
            f"[Trainer] Fork-GRPO ENABLED: strategy={args.fork_strategy}, fork_group_size={eff_fork_k}, "
            f"fork_temp={args.fork_temp}, fork_min_rem={args.fork_min_rem}, "
            f"fork_on_sparse={args.fork_on_sparse}, fork_dense_reward={args.fork_dense_reward}",
            flush=True,
        )
    history: list[dict[str, Any]] = list(history_pre)
    active_model = args.vllm_served_name
    start_step = start_step_pre
    if start_step > 0:
        if rank == 0:
            fork_tracker.load_if_exists()
        sampler.rng = random.Random(args.seed + start_step * 997)
        if rank == 0:
            print(f"[Trainer] RESUMED full-parameter run from step_{start_step:04d} (policy={active_model})", flush=True)

    for step in range(start_step, args.steps):
        t_step = time.monotonic()
        step_tag = f"step_{step:04d}"
        val_metrics: dict[str, Any] = {}
        valid_groups = 0
        total_gen_groups = 0
        gen_batches = 0
        train_ok = 0
        train_n = 0
        avg_turns = 0.0
        fork_step_stats: dict[str, Any] = {
            "triggers": 0, "valid": 0, "rescued": 0,
            "forward": 0, "forward_valid": 0, "seconds": 0.0, "by_category": {},
        }
        traj_specs: list[tuple[str, float, int, str | None]] = []
        if rank == 0:
            print(f"\n========== {step_tag} (policy={active_model}) ==========", flush=True)

        if rank == 0:
            # 1. Held-out Validation (greedy temperature=0.0)
            val_metrics = {}
            if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps - 1):
                eval_dir = args.run_dir / "eval" / step_tag
                eval_gw = eval_dir / "gw_records"
                eval_eps = eval_dir / "episodes"
                set_gateway_config(args.gw_url, model=active_model, temperature=0.0, records_dir=eval_gw)
                eval_results: list[dict[str, Any]] = []
                with ThreadPoolExecutor(max_workers=args.rollout_workers) as pool:
                    futs = []
                    for idx, (task, seed, h_turns) in enumerate(eval_all):
                        w_tag = "k2" if h_turns > 0 else "full"
                        futs.append(pool.submit(
                            run_one_episode, root, harness_py, libero_py, mesa_dir,
                            sam3_urls[idx % len(sam3_urls)], args.geo3d_url, args.depth_source, args.gw_url, active_model,
                            task, seed, f"val_{idx:02d}_{w_tag}_{task}_s{seed}", eval_eps, args.max_turns,
                            args.memory_mode, h_turns, (h_turns == 0), args.max_tokens,
                        ))
                    for fut in as_completed(futs):
                        eval_results.append(fut.result())

                k2_res = [r for r in eval_results if r.get("history_turns", 0) > 0]
                full_res = [r for r in eval_results if r.get("history_turns", 0) == 0]
                k2_ok = sum(1 for r in k2_res if r["success"])
                full_ok = sum(1 for r in full_res if r["success"])
                val_ok = k2_ok + full_ok
                val_n = len(eval_results)
                val_metrics = {
                    "val_k2_success": k2_ok / max(1, len(k2_res)),
                    "val_k2_ok": k2_ok,
                    "val_k2_n": len(k2_res),
                    "val_full_success": full_ok / max(1, len(full_res)),
                    "val_full_ok": full_ok,
                    "val_full_n": len(full_res),
                    "val_success": val_ok / max(1, val_n),
                    "val_ok": val_ok,
                    "val_n": val_n,
                    "val_avg_turns": float(np.mean([r["turns"] for r in eval_results])),
                }
                (eval_dir / "summary.json").write_text(json.dumps(eval_results, indent=2) + "\n")
                print(
                    f"[Val {step_tag}] K=2={k2_ok}/{len(k2_res)} ({val_metrics['val_k2_success']:.1%}) | "
                    f"full={full_ok}/{len(full_res)} ({val_metrics['val_full_success']:.1%}) | "
                    f"combined={val_ok}/{val_n} ({val_metrics['val_success']:.1%})",
                    flush=True,
                )

            # 2. Online Rollout with DAPO filter_groups refilling + InitialStateSampling
            roll_dir = args.run_dir / "rollouts" / step_tag
            roll_gw = roll_dir / "gw_records"
            roll_eps = roll_dir / "episodes"
            set_gateway_config(args.gw_url, model=active_model, temperature=0.7, records_dir=roll_gw)

            all_eps: list[dict[str, Any]] = []
            valid_groups_data: list[tuple[tuple[str, int, str], list[dict[str, Any]], np.ndarray, int, str | None]] = []
            used_keys_this_step: set[tuple[str, int, str]] = set()
            step_snap_files: list[str] = []
            gen_batches = 0
            total_gen_groups = 0
            if args.enable_fork:
                fork_tracker.start_step(step)

            for gen_batch in range(args.max_gen_batches):
                if len(valid_groups_data) >= args.target_valid_groups:
                    break
                gen_batches += 1
                batch_specs: list[tuple[int, str, int, int, bool, str]] = []
                for g_idx in range(args.groups_per_step):
                    use_k2 = args.mix_k2 and (g_idx % 2 == 0)
                    h_turns = 2 if use_k2 else 0
                    keep_start = not use_k2
                    w_tag = "k2" if use_k2 else "full"
                    task, seed = sampler.draw_candidate(train_pool, w_tag, used_keys_this_step)
                    used_keys_this_step.add((task, seed, w_tag))
                    batch_specs.append((g_idx, task, seed, h_turns, keep_start, w_tag))

                batch_groups: list[list[dict[str, Any]]] = [[] for _ in range(args.groups_per_step)]
                with ThreadPoolExecutor(max_workers=args.rollout_workers) as pool:
                    fut_to_g = {}
                    for g_idx, task, seed, h_turns, keep_start, w_tag in batch_specs:
                        for m_idx in range(args.group_size):
                            ep_tag = f"b{gen_batch}_g{g_idx}_{w_tag}_m{m_idx}_{task}_s{seed}"
                            sam_u = sam3_urls[(g_idx * args.group_size + m_idx) % len(sam3_urls)]
                            if args.enable_fork:
                                fut = pool.submit(
                                    run_fork_root_episode, root, harness_py, libero_py, mesa_dir,
                                    sam_u, args.geo3d_url, args.depth_source, args.gw_url, active_model,
                                    task, seed, ep_tag, roll_eps, args.max_turns,
                                    args.memory_mode, h_turns, keep_start, args.max_tokens,
                                    args.fork_min_rem, 0.7,
                                )
                            else:
                                fut = pool.submit(
                                    run_one_episode, root, harness_py, libero_py, mesa_dir,
                                    sam_u, args.geo3d_url, args.depth_source, args.gw_url, active_model,
                                    task, seed, ep_tag, roll_eps, args.max_turns,
                                    args.memory_mode, h_turns, keep_start, args.max_tokens,
                                )
                            fut_to_g[fut] = g_idx
                    for fut in as_completed(fut_to_g):
                        batch_groups[fut_to_g[fut]].append(fut.result())

                for (g_idx, task, seed, h_turns, keep_start, w_tag), g in zip(batch_specs, batch_groups):
                    total_gen_groups += 1
                    all_eps.extend(g)
                    if args.enable_fork:
                        for r in g:
                            sf = r.get("snap_file")
                            if sf:
                                step_snap_files.append(str(sf))
                    # Filter out infrastructure failures so timeouts/400s are not treated as 0.0 physics failures
                    clean_g = [r for r in g if r.get("end") not in ("timeout", "gateway_error")]
                    infra_drop = len(g) - len(clean_g)
                    key = (task, seed, w_tag)
                    if len(clean_g) < max(2, len(g) // 2):
                        status_str = f"DROPPED_INFRA (clean={len(clean_g)}/{len(g)}, infra_drop={infra_drop})"
                        print(
                            f"[DAPO] Step {step} batch {gen_batch}: {w_tag} {task}_s{seed} -> {status_str} | "
                            f"valid={len(valid_groups_data)}/{args.target_valid_groups} "
                            f"(total_gen_groups={total_gen_groups}, downweighted={sampler.downweighted_count}, "
                            f"skipped={sampler.skipped_total})",
                            flush=True,
                        )
                        continue

                    rewards = np.array([1.0 if r["success"] else 0.0 for r in clean_g], dtype=np.float32)
                    sampler.observe(key, rewards)
                    root_ok = int(rewards.sum())
                    std = float(np.std(rewards))
                    if std >= 1e-6:
                        valid_groups_data.append((key, clean_g, rewards, 0, None))
                        status_str = f"KEPT (ok={root_ok}/{len(rewards)}, infra_drop={infra_drop})"
                    else:
                        status_str = f"FILTERED (ok={root_ok}/{len(rewards)}, infra_drop={infra_drop})"
                    print(
                        f"[DAPO] Step {step} batch {gen_batch}: {w_tag} {task}_s{seed} -> {status_str} | "
                        f"valid={len(valid_groups_data)}/{args.target_valid_groups} "
                        f"(total_gen_groups={total_gen_groups}, downweighted={sampler.downweighted_count}, "
                        f"skipped={sampler.skipped_total})",
                        flush=True,
                    )

                    if not args.enable_fork:
                        continue

                    horizon = max((int(r.get("horizon") or 520) for r in clean_g), default=520)
                    fork_cands: list[dict[str, Any]] = []
                    if root_ok == 0:
                        strat = "both" if args.fork_strategy in ("auto", "rescue_only") else args.fork_strategy
                        fork_cands = select_fork_candidates_from_meta(
                            clean_g,
                            horizon=horizon,
                            min_remaining_steps=args.fork_min_rem,
                            fork_strategy=strat,
                            base_temp=0.7,
                            fork_temp=args.fork_temp,
                        )[:2]
                    elif (
                        0 < root_ok <= max(1, len(rewards) // 4)
                        and args.fork_on_sparse
                        and args.fork_strategy != "rescue_only"
                        and len(valid_groups_data) < args.target_valid_groups
                    ):
                        fork_cands = select_fork_candidates_from_meta(
                            clean_g,
                            horizon=horizon,
                            min_remaining_steps=args.fork_min_rem,
                            fork_strategy="milestone",
                            base_temp=0.7,
                            fork_temp=args.fork_temp,
                        )[:1]

                    for c_idx, cand in enumerate(fork_cands):
                        tf0 = time.monotonic()
                        fork_g: list[dict[str, Any]] = []
                        with ThreadPoolExecutor(max_workers=args.rollout_workers) as fpool:
                            ffuts = []
                            for fm_idx in range(eff_fork_k):
                                f_tag = f"b{gen_batch}_g{g_idx}_{w_tag}_fk{c_idx}_{cand['kind'][0]}_m{fm_idx}_{task}_s{seed}"
                                sam_u = sam3_urls[(g_idx * eff_fork_k + fm_idx) % len(sam3_urls)]
                                ffuts.append(fpool.submit(
                                    run_fork_branch_episode, root, harness_py, libero_py, mesa_dir,
                                    sam_u, args.geo3d_url, args.depth_source, args.gw_url, active_model,
                                    task, seed, f_tag, roll_eps, args.max_turns,
                                    cand["snap_file"], cand["snap_key"], float(cand["temperature"]),
                                    args.memory_mode, h_turns, keep_start, args.max_tokens, args.fork_min_rem,
                                ))
                            for ff in as_completed(ffuts):
                                fork_g.append(ff.result())
                        dt_fork = time.monotonic() - tf0
                        all_eps.extend(fork_g)
                        f_clean = [r for r in fork_g if r.get("end") not in ("timeout", "gateway_error")]
                        f_ok = sum(1 for r in f_clean if r["success"])
                        if len(f_clean) >= max(2, len(fork_g) // 2):
                            if args.fork_dense_reward:
                                f_rew = np.array(
                                    compute_efficiency_rewards(f_clean, horizon=horizon, fork_step=int(cand["step"])),
                                    dtype=np.float32,
                                )
                            else:
                                f_rew = np.array([1.0 if r["success"] else 0.0 for r in f_clean], dtype=np.float32)
                            f_valid = float(np.std(f_rew)) >= 1e-6
                        else:
                            f_rew = np.zeros(0, dtype=np.float32)
                            f_valid = False

                        cat = fork_tracker.record_trigger(
                            step=step,
                            task=task,
                            seed=seed,
                            w_tag=w_tag,
                            root_ok=root_ok,
                            root_n=len(rewards),
                            candidate=cand,
                            fork_ok=f_ok,
                            fork_n=len(f_clean),
                            fork_valid=f_valid,
                            elapsed_s=dt_fork,
                        )
                        tag_lbl = "RESCUED" if (root_ok == 0 and f_valid) else ("FORWARD" if root_ok > 0 and f_valid else "NO_VAR")
                        print(
                            f"[Fork-GRPO {tag_lbl}] Step {step}: {task}_s{seed} cat={cat} "
                            f"reason={cand['reason']} turn={cand['turn']} step={cand['step']} temp={cand['temperature']} -> "
                            f"ok={f_ok}/{len(f_clean)} (valid={f_valid}, {dt_fork:.1f}s)",
                            flush=True,
                        )
                        if f_valid:
                            valid_groups_data.append((key, f_clean, f_rew, int(cand["turn"]), cat))
                            if root_ok == 0:
                                break  # dead group already rescued; skip secondary candidate

            if args.enable_fork:
                for sf in set(step_snap_files):
                    try:
                        Path(sf).unlink(missing_ok=True)
                    except OSError:
                        pass
                fork_step_stats = fork_tracker.finish_step()
            else:
                fork_step_stats = {
                    "triggers": 0, "valid": 0, "rescued": 0,
                    "forward": 0, "forward_valid": 0, "seconds": 0.0, "by_category": {},
                }

            (roll_dir / "summary.json").write_text(json.dumps(all_eps, indent=2) + "\n")
            train_ok = sum(1 for r in all_eps if r["success"])
            train_n = len(all_eps)
            avg_turns = float(np.mean([r["turns"] for r in all_eps])) if all_eps else 0.0
            print(
                f"[Rollout {step_tag}] success={train_ok}/{train_n} ({train_ok/max(1,train_n):.1%}), "
                f"avg_turns={avg_turns:.1f}, gen_batches={gen_batches}, total_gen_groups={total_gen_groups}",
                flush=True,
            )

        # 3. GRPO Advantage & Full-Parameter Gradient Update (lockstep across FSDP ranks)
        optimizer.zero_grad(set_to_none=True)
        used_trajs = 0
        if rank == 0:
            selected_groups = valid_groups_data[: args.target_valid_groups]
            valid_groups = len(selected_groups)
            for _key, g, rewards, fork_turn, fork_cat in selected_groups:
                std = float(np.std(rewards))
                mean_r = float(np.mean(rewards))
                for r, rew in zip(g, rewards):
                    adv = float((rew - mean_r) / (std + 1e-6))
                    if abs(adv) < 1e-6:
                        continue
                    traj_specs.append((str(roll_gw / r["ep_tag"]), adv, int(fork_turn), fork_cat))
        if is_fsdp:
            box = [traj_specs]
            dist.broadcast_object_list(box, src=0)
            traj_specs = box[0]

        traj_items: list[tuple[dict[str, torch.Tensor], torch.Tensor, float, str | None]] = []
        for gw_dir_str, adv, fork_turn, fork_cat in traj_specs:
            built = build_trajectory_inputs(
                processor,
                Path(gw_dir_str),
                args.max_seq_len,
                prefix_mask_turns=int(fork_turn),
            )
            if built is not None:
                inputs, mask = built
                traj_items.append((inputs, mask, adv, fork_cat))

        total_loss_val = 0.0
        grad_norm_val = 0.0
        peak_vram_gb = 0.0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        if traj_items:
            scale = 1.0 / len(traj_items)
            for inputs, mask, adv, fork_cat in traj_items:
                loss, n_tok = model_or_fsdp(inputs, mask, adv)
                if n_tok > 0:
                    scaled = loss * scale
                    scaled.backward()
                    total_loss_val += float(scaled.item())
                    used_trajs += 1
                    if rank == 0:
                        fork_tracker.record_trajs_used(fork_cat, 1)
            if is_fsdp:
                gn = model_or_fsdp.clip_grad_norm_(1.0)
                grad_norm_val = float(gn.item() if isinstance(gn, torch.Tensor) else gn)
            else:
                grad_norm_val = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
            torch.cuda.empty_cache()
        if rank == 0 and args.enable_fork:
            fork_tracker.save()

        # 4. Save full safetensors checkpoint & restart vLLM with new weights
        next_step_tag = f"step_{step + 1:04d}"
        ckpt_dir = args.run_dir / "ckpt" / next_step_tag
        save_full_checkpoint(
            is_fsdp=is_fsdp,
            rank=rank,
            model_or_fsdp=model_or_fsdp,
            raw_model=raw_model,
            processor=processor,
            optimizer=optimizer,
            step_next=step + 1,
            ckpt_dir=ckpt_dir,
        )
        if rank == 0:
            prune_old_checkpoints(
                args.run_dir / "ckpt",
                latest_step=step + 1,
                keep_last=args.keep_last_ckpts,
                eval_every=args.eval_every,
                total_steps=args.steps,
            )
            assert vllm_mgr is not None
            vllm_mgr.reload(ckpt_dir, tag=next_step_tag)
            policy_label = f"full_{next_step_tag}"
            dt_step = time.monotonic() - t_step
            row = {
                "step": step,
                "policy": policy_label,
                "train_success": train_ok / max(1, train_n),
                "train_ok": train_ok,
                "train_n": train_n,
                "valid_groups": valid_groups,
                "total_gen_groups": total_gen_groups,
                "gen_batches": gen_batches,
                "used_trajs": used_trajs,
                "fork_enabled": bool(args.enable_fork),
                "fork_triggers": int(fork_step_stats["triggers"]),
                "fork_valid": int(fork_step_stats["valid"]),
                "fork_rescued": int(fork_step_stats["rescued"]),
                "fork_forward": int(fork_step_stats["forward"]),
                "fork_forward_valid": int(fork_step_stats["forward_valid"]),
                "fork_seconds": float(fork_step_stats["seconds"]),
                "fork_by_category": fork_step_stats["by_category"],
                "downweighted_states": sampler.downweighted_count,
                "skipped_total": sampler.skipped_total,
                "recoveries_total": sampler.recoveries_total,
                "avg_turns": avg_turns,
                "loss": total_loss_val,
                "grad_norm": grad_norm_val,
                "peak_vram_gb": round(peak_vram_gb, 2),
                "step_seconds": round(dt_step, 1),
                **val_metrics,
            }
            history.append(row)
            with metrics_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            write_progress_md(args.run_dir, args.run_title, history, fork_tracker=fork_tracker, fork_enabled=args.enable_fork)
            print(
                f"[Update {step_tag}] valid={valid_groups}/{total_gen_groups} (batches={gen_batches}), "
                f"used_trajs={used_trajs}, loss={total_loss_val:.4f}, grad_norm={grad_norm_val:.3f}, "
                f"peak_vram={peak_vram_gb:.2f}GiB, dw={sampler.downweighted_count}, skip={sampler.skipped_total}, "
                f"dt={dt_step:.1f}s -> next={policy_label}",
                flush=True,
            )
        if is_fsdp:
            dist.barrier()

    # Final greedy held-out validation on the final full checkpoint
    if rank == 0 and args.steps > 0 and (not history or int(history[-1]["step"]) < args.steps):
        t_final = time.monotonic()
        final_tag = f"step_{args.steps:04d}"
        eval_dir = args.run_dir / "eval" / final_tag
        eval_gw = eval_dir / "gw_records"
        eval_eps = eval_dir / "episodes"
        set_gateway_config(args.gw_url, model=active_model, temperature=0.0, records_dir=eval_gw)
        eval_results = []
        with ThreadPoolExecutor(max_workers=args.rollout_workers) as pool:
            futs = []
            for idx, (task, seed, h_turns) in enumerate(eval_all):
                w_tag = "k2" if h_turns > 0 else "full"
                futs.append(pool.submit(
                    run_one_episode, root, harness_py, libero_py, mesa_dir,
                    sam3_urls[idx % len(sam3_urls)], args.geo3d_url, args.depth_source, args.gw_url, active_model,
                    task, seed, f"val_{idx:02d}_{w_tag}_{task}_s{seed}", eval_eps, args.max_turns,
                    args.memory_mode, h_turns, (h_turns == 0), args.max_tokens,
                ))
            for fut in as_completed(futs):
                eval_results.append(fut.result())

        k2_res = [r for r in eval_results if r.get("history_turns", 0) > 0]
        full_res = [r for r in eval_results if r.get("history_turns", 0) == 0]
        k2_ok = sum(1 for r in k2_res if r["success"])
        full_ok = sum(1 for r in full_res if r["success"])
        val_ok = k2_ok + full_ok
        val_n = len(eval_results)
        val_metrics = {
            "val_k2_success": k2_ok / max(1, len(k2_res)),
            "val_k2_ok": k2_ok,
            "val_k2_n": len(k2_res),
            "val_full_success": full_ok / max(1, len(full_res)),
            "val_full_ok": full_ok,
            "val_full_n": len(full_res),
            "val_success": val_ok / max(1, val_n),
            "val_ok": val_ok,
            "val_n": val_n,
            "val_avg_turns": float(np.mean([r["turns"] for r in eval_results])) if eval_results else 0.0,
        }
        (eval_dir / "summary.json").write_text(json.dumps(eval_results, indent=2) + "\n")
        final_row = {
            "step": args.steps,
            "policy": active_model,
            "train_success": 0.0,
            "train_ok": 0,
            "train_n": 0,
            "valid_groups": 0,
            "total_gen_groups": 0,
            "gen_batches": 0,
            "used_trajs": 0,
            "downweighted_states": sampler.downweighted_count,
            "skipped_total": sampler.skipped_total,
            "recoveries_total": sampler.recoveries_total,
            "avg_turns": val_metrics["val_avg_turns"],
            "loss": 0.0,
            "grad_norm": 0.0,
            "step_seconds": round(time.monotonic() - t_final, 1),
            **val_metrics,
        }
        history.append(final_row)
        with metrics_path.open("a") as f:
            f.write(json.dumps(final_row) + "\n")
        write_progress_md(args.run_dir, args.run_title, history, fork_tracker=fork_tracker, fork_enabled=args.enable_fork)
        print(
            f"[Final Val {final_tag}] K=2={k2_ok}/{len(k2_res)} ({val_metrics['val_k2_success']:.1%}) | "
            f"full={full_ok}/{len(full_res)} ({val_metrics['val_full_success']:.1%}) | "
            f"combined={val_ok}/{val_n} ({val_metrics['val_success']:.1%})",
            flush=True,
        )

    if rank == 0:
        if vllm_mgr is not None:
            vllm_mgr.stop()
        print("\n=== ONLINE GRPO TRAINING COMPLETE ===", flush=True)
    if is_fsdp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
