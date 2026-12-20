"""Run one standalone HardMemory episode:

    PYTHONPATH=/pfs/slfan/SIDAZHU/MiniRUA:/pfs/slfan/SIDAZHU/MiniRUA/harness/src \
      python -m HardMemory.run --task hm_swap_soup_sauce --seed 0 --python <libero_py> --out <dir> --set ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import fields
from pathlib import Path

from rua_harness.runtime.episode import Episode, Settings
from rua_harness.benches.run import load_config

from .session import HardMemorySession
from .tasks import TASKS

HARNESS_ROOT = Path(__file__).resolve().parents[1] / "harness"


def settings_for(task: str, config: str | None, sets: list[str]) -> Settings:
    spec = TASKS[task]
    defaults = {"max_turns": 45, "budget_s": 1800.0, "ladder": False}
    cfg = {**defaults, **load_config(config)}
    settings = Settings.from_config(cfg)
    names = {f.name for f in fields(Settings)}
    for item in sets:
        name, sep, value = item.partition("=")
        if not sep or name not in names:
            raise SystemExit(f"--set {item!r}: NAME=VALUE with NAME one of {', '.join(sorted(names))}")
        kind = type(getattr(settings, name))
        if kind is bool:
            setattr(settings, name, value.strip().lower() in ("1", "true", "yes", "on"))
        else:
            setattr(settings, name, kind(value))
    return settings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m HardMemory.run")
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    ap.add_argument("--config", default=str(HARNESS_ROOT / "config" / "benches.yml"))
    ap.add_argument("--python", default=None)
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--egl", default=None)
    ap.add_argument("--profile", default="libero")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    args = ap.parse_args(argv)

    python = args.python or os.environ.get("RUA_HARNESS_LIBERO_PYTHON")
    if not python:
        ap.error("--python or $RUA_HARNESS_LIBERO_PYTHON is required")
    env_file = args.env_file or os.environ.get("RUA_HARNESS_LIBERO_ENV") or None
    egl = args.egl if args.egl is not None else os.environ.get("RUA_HARNESS_EGL_DEVICE")
    settings = settings_for(args.task, args.config, args.set)

    session = HardMemorySession(
        {"task_name": args.task, "eval_seed": args.seed},
        python=python,
        env_file=env_file,
        egl_device=egl,
        profile=args.profile,
    )
    episode = Episode(session, settings, Path(args.out))
    episode.run()
    result = episode.rec.dir / "result.json"
    summary: dict = {"record": str(episode.rec.dir)}
    if result.exists():
        data = json.loads(result.read_text())
        summary.update({
            k: data.get(k)
            for k in ("task", "base_task", "seed", "success", "step", "step_limit", "end", "turns", "errors", "hard_memory")
        })
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
