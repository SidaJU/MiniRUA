#!/usr/bin/env python3
"""Export collected RuaHarness episodes (LIBERO, RoboCasa, RoboTwin, RoboDojo, RoboLab)
into Fast-RUA SFT JSONL format (`train.jsonl`, `val.jsonl`, `images/`).

Reads standard episode records (`result.json`, `transcript.json`, `pictures/`, optional
`cells.jsonl`) produced by `rua_harness.benches.run`, `harness/scripts/collect_libero.py`,
`harness/scripts/collect_robodojo.py`, or `harness/scripts/bench_batch.sh`.

For each successful episode, emits one non-thinking SFT decision row per valid `python`
tool-call turn, with deduplicated relative image paths (`images/<sha256>.<ext>`),
clean tool-call IDs (`call_0001`, ...), and episode-disjoint train/val splitting.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import random


PYTHON_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": (
                "Run a Python cell in the persistent robot session where `robot`, "
                "`np`, and `math` are defined."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute in the persistent session.",
                    }
                },
                "required": ["code"],
            },
        },
    }
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ImageStore:
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.img_dir = out_dir / "images"
        self.img_dir.mkdir(parents=True, exist_ok=True)
        self.seen: dict[str, str] = {}

    def add_file(self, src: Path) -> str:
        raw = src.read_bytes()
        key = sha256_bytes(raw)
        if key not in self.seen:
            ext = src.suffix.lower() if src.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} else ".jpg"
            if ext == ".jpeg":
                ext = ".jpg"
            rel = f"images/{key}{ext}"
            dst = self.out_dir / rel
            if not dst.exists():
                dst.write_bytes(raw)
            self.seen[key] = rel
        return self.seen[key]


def _apply_image_window(messages: list[dict], images_max: int, images_low: int, keep_initial: int = 3) -> list[dict]:
    """Match RuaHarness's sliding image window: keep initial images + newest images."""
    if images_max <= 0:
        return messages
    pic_positions: list[tuple[int, int]] = []
    for mi, msg in enumerate(messages):
        content = msg.get("content")
        if isinstance(content, list):
            for ci, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") == "image":
                    pic_positions.append((mi, ci))
    if len(pic_positions) <= images_max:
        return messages
    drop_n = len(pic_positions) - max(keep_initial, images_low)
    droppable = pic_positions[keep_initial : keep_initial + max(0, drop_n)]
    drop_set = set(droppable)
    out = copy.deepcopy(messages)
    for mi, msg in enumerate(out):
        content = msg.get("content")
        if isinstance(content, list):
            new_parts = []
            for ci, part in enumerate(content):
                if (mi, ci) in drop_set:
                    new_parts.append({"type": "text", "text": "[earlier picture omitted]"})
                else:
                    new_parts.append(part)
            msg["content"] = new_parts
    return out


def _convert_prefix(
    raw_messages: list[dict],
    ep_dir: Path,
    store: ImageStore,
    images_max: int,
    images_low: int,
) -> tuple[list[dict], list[str]]:
    """Convert raw RuaHarness transcript prefix ending in an assistant turn to SFT format."""
    call_map: dict[str, str] = {}
    seq = 0
    converted: list[dict] = []

    for msg in raw_messages:
        role = msg.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"Unsupported role {role!r}")

        out_msg: dict = {"role": role}
        content = msg.get("content")
        if content is None:
            out_msg["content"] = ""
        elif isinstance(content, str):
            out_msg["content"] = content
        elif isinstance(content, list):
            parts = []
            for item in content:
                if not isinstance(item, dict):
                    continue
                kind = item.get("type")
                if kind == "text":
                    parts.append({"type": "text", "text": str(item.get("text", ""))})
                elif kind == "picture":
                    pic_rel = item.get("file")
                    if not pic_rel:
                        raise ValueError("Picture item missing 'file'")
                    pic_path = ep_dir / pic_rel
                    if not pic_path.is_file():
                        raise FileNotFoundError(f"Missing picture: {pic_path}")
                    rel_img = store.add_file(pic_path)
                    parts.append({"type": "image", "image": rel_img})
                elif kind == "image" and item.get("image"):
                    pic_path = Path(item["image"])
                    if not pic_path.is_absolute():
                        pic_path = ep_dir / pic_path
                    rel_img = store.add_file(pic_path)
                    parts.append({"type": "image", "image": rel_img})
            out_msg["content"] = parts
        else:
            out_msg["content"] = str(content)

        if role == "assistant" and msg.get("tool_calls"):
            new_calls = []
            for tc in msg["tool_calls"]:
                old_id = tc.get("id") or f"raw_{seq + 1}"
                if old_id not in call_map:
                    seq += 1
                    call_map[old_id] = f"call_{seq:04d}"
                fn = tc.get("function") or {}
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(args, dict):
                    raise ValueError(f"Tool arguments must be JSON object, got {type(args).__name__}")
                new_calls.append(
                    {
                        "id": call_map[old_id],
                        "type": "function",
                        "function": {"name": fn["name"], "arguments": args},
                    }
                )
            out_msg["tool_calls"] = new_calls

        if role == "tool":
            old_id = msg.get("tool_call_id")
            if old_id not in call_map:
                raise ValueError(f"Unmatched tool_call_id: {old_id!r}")
            out_msg["tool_call_id"] = call_map[old_id]

        converted.append(out_msg)

    converted = _apply_image_window(converted, images_max=images_max, images_low=images_low)
    ordered_images = [
        part["image"]
        for m in converted
        if isinstance(m.get("content"), list)
        for part in m["content"]
        if isinstance(part, dict) and part.get("type") == "image"
    ]
    return converted, ordered_images


def export_episode(
    ep_dir: Path,
    ep_index: int,
    store: ImageStore,
    *,
    include_failed: bool,
    keep_action_errors: bool,
    images_max: int,
    images_low: int,
    stats: Counter,
) -> tuple[str, list[dict]]:
    result = json.loads((ep_dir / "result.json").read_text(encoding="utf-8"))
    if result.get("infrastructure_valid") is False:
        stats["skipped_invalid_infra"] += 1
        return "", []
    success = bool(result.get("success"))
    if not success and not include_failed:
        stats["skipped_unsuccessful"] += 1
        return "", []

    transcript_path = ep_dir / "transcript.json"
    if not transcript_path.is_file():
        stats["skipped_no_transcript"] += 1
        return "", []
    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    if not transcript or transcript[0].get("role") != "system":
        stats["skipped_bad_transcript"] += 1
        return "", []

    cells_by_turn: dict[int, list[dict]] = {}
    cells_path = ep_dir / "cells.jsonl"
    if cells_path.is_file():
        for line in cells_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cell = json.loads(line)
            cells_by_turn.setdefault(int(cell.get("turn", 0)), []).append(cell)

    bench = str(result.get("bench") or "unknown")
    task = str(result.get("task") or ep_dir.name)
    seed = result.get("seed", 0)
    ep_id = f"{bench}/{task}/ep{ep_index:05d}"

    assistant_indices = [i for i, m in enumerate(transcript) if m.get("role") == "assistant"]
    rows: list[dict] = []
    for turn_idx, msg_idx in enumerate(assistant_indices):
        target = transcript[msg_idx]
        calls = target.get("tool_calls") or []
        if len(calls) != 1:
            stats["skipped_non_single_tool_call"] += 1
            continue
        fn = calls[0].get("function") or {}
        if fn.get("name") != "python":
            stats["skipped_non_python_tool"] += 1
            continue
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                stats["skipped_bad_json_args"] += 1
                continue
        code = args.get("code") if isinstance(args, dict) else None
        if not isinstance(code, str) or not code.strip():
            stats["skipped_empty_code"] += 1
            continue
        try:
            ast.parse(code)
        except SyntaxError:
            stats["skipped_syntax_error"] += 1
            continue

        turn_num = turn_idx + 1
        if not keep_action_errors and turn_num in cells_by_turn:
            err = cells_by_turn[turn_num][0].get("error")
            if err and not (str(err).startswith("EpisodeOver:") and turn_num == len(assistant_indices)):
                stats["skipped_action_error"] += 1
                continue

        prefix = transcript[: msg_idx + 1]
        try:
            messages, ordered_images = _convert_prefix(
                prefix, ep_dir, store, images_max=images_max, images_low=images_low
            )
        except Exception:
            stats["skipped_convert_error"] += 1
            continue

        row_id = f"{ep_id}/t{turn_idx:03d}"
        rows.append(
            {
                "id": row_id,
                "images": ordered_images,
                "tools": copy.deepcopy(PYTHON_TOOL_SCHEMA),
                "messages": messages,
                "meta": {
                    "benchmark": bench,
                    "suite": bench,
                    "task": task,
                    "seed": seed,
                    "episode": ep_id,
                    "turn_index": turn_idx,
                    "episode_success": success,
                },
            }
        )
        stats["exported_rows"] += 1

    if rows:
        stats["exported_episodes"] += 1
    return ep_id, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--episodes-dir",
        type=Path,
        action="append",
        required=True,
        help="Root directory containing RuaHarness episode folders (may be passed multiple times).",
    )
    ap.add_argument("--output-dir", type=Path, required=True, help="Output SFT dataset directory.")
    ap.add_argument("--val-ratio", type=float, default=0.01, help="Fraction of episodes held out for val.jsonl.")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for train/val episode split.")
    ap.add_argument("--images-max", type=int, default=20, help="Max images per turn (0 disables windowing).")
    ap.add_argument("--images-low", type=int, default=14, help="Window low-water mark when trimming images.")
    ap.add_argument("--include-failed", action="store_true", help="Also export unsuccessful episodes.")
    ap.add_argument("--keep-action-errors", action="store_true", help="Keep turns whose Python cell raised an error.")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    store = ImageStore(args.output_dir)
    stats: Counter = Counter()

    ep_dirs: list[Path] = []
    for root in args.episodes_dir:
        for res in sorted(root.rglob("result.json")):
            if (res.parent / "transcript.json").is_file():
                ep_dirs.append(res.parent)
    if not ep_dirs:
        raise SystemExit("No episode directories (with result.json + transcript.json) found.")

    episodes_rows: list[tuple[str, list[dict]]] = []
    for idx, ep_dir in enumerate(ep_dirs, start=1):
        ep_id, rows = export_episode(
            ep_dir,
            idx,
            store,
            include_failed=args.include_failed,
            keep_action_errors=args.keep_action_errors,
            images_max=args.images_max,
            images_low=args.images_low,
            stats=stats,
        )
        if rows:
            episodes_rows.append((ep_id, rows))

    if not episodes_rows:
        raise SystemExit(f"Zero exportable rows found. Stats: {dict(stats)}")

    rng = random.Random(args.seed)
    order = list(range(len(episodes_rows)))
    rng.shuffle(order)
    val_n = 0 if len(episodes_rows) < 2 or args.val_ratio <= 0 else max(1, int(round(len(episodes_rows) * args.val_ratio)))
    val_idx = set(order[:val_n])

    train_rows, val_rows = [], []
    for i, (_, rows) in enumerate(episodes_rows):
        (val_rows if i in val_idx else train_rows).extend(rows)

    for split_name, split_rows in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
        out_path = args.output_dir / split_name
        with out_path.open("w", encoding="utf-8") as fh:
            for r in split_rows:
                fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    summary = {
        "discovered_episodes": len(ep_dirs),
        "exported_episodes": len(episodes_rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "unique_images": len(store.seen),
        "stats": dict(stats),
    }
    (args.output_dir / "export_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
