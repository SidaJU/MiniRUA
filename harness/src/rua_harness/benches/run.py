"""One benchmark episode: ``python -m rua_harness.benches.run --bench robocasa --task CloseFridge --seed 0``
(or ``--bench libero --task libero_goal_swap_t3 --seed 0``, ``--bench robotwin --task adjust_bottle --seed 100000``).

Agent settings: the benchmark's limits (replies, time) as defaults, then ``config/benches.yml``
(or ``--config``), then ``RUA_HARNESS_<NAME>`` environment variables, then ``--set name=value``.
Machine settings: ``--python``, the benchmark's own Python (default ``$RUA_HARNESS_<BENCH>_PYTHON``);
``--env-file``, a file of ``export`` lines its server needs (``$RUA_HARNESS_<BENCH>_ENV``); ``--egl``,
the GPU that renders (``$RUA_HARNESS_EGL_DEVICE``); ``--sim-socket``, a warm simulator server to play on
(:mod:`rua_harness.benches.daemon`) instead of starting one.  The record goes under ``--out``.
RoboCasa's kitchens: ``--split`` (``$RUA_HARNESS_ROBOCASA_SPLIT``), ``pretrain50`` (the default) or
``pretrain``, RoboCasa's own evaluation split (:mod:`.robocasa.protocol`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BENCHES = ("robocasa", "libero", "robotwin", "robolab")


def bench_defaults(bench: str, task: str) -> dict:
    if bench == "robocasa":
        from .robocasa import protocol as P

        return {"max_turns": P.REPLIES[P.task_set(task)], "budget_s": P.EPISODE_S, "ladder": False}
    if bench == "libero":
        from .libero import protocol as P

        P.parse_task(task)
        return {"max_turns": P.REPLIES, "budget_s": P.EPISODE_S, "ladder": False}
    if bench == "robotwin":
        from .robotwin import protocol as P

        P.check_task(task)
        return {"max_turns": P.REPLIES, "budget_s": P.EPISODE_S, "ladder": False}
    if bench == "robolab":
        return {"max_turns": 60, "budget_s": 1800., "ladder": False, "depth": True,
                "reasoning_effort": "xhigh", "images_max": 20, "images_low": 14, "responses": True}
    raise ValueError(f"unknown benchmark {bench!r}")


def make_session(bench: str, task: str, seed: int, *, python: str, env_file: str | None, egl: str | None,
                 split: str | None = None, height_seed: int | None = None, prompt_variant: str | None = None,
                 layout_file: str | None = None, profile: str | None = None):
    if split and bench != "robocasa":
        raise ValueError(f"--split is RoboCasa's; {bench} has one test set")
    if bench == "robocasa":
        from .robocasa.session import CasaSession

        return CasaSession({"task_name": task, "eval_seed": seed, "split": split}, python=python, env_file=env_file,
                           egl_device=egl)
    if bench == "libero":
        from .libero.session import LiberoSession

        return LiberoSession({"task_name": task, "eval_seed": seed}, python=python, env_file=env_file,
                             egl_device=egl, profile=profile or "libero")
    if bench == "robotwin":
        from .robotwin.session import RoboTwinSession

        return RoboTwinSession({"task_name": task, "eval_seed": seed}, python=python, env_file=env_file,
                               egl_device=egl)
    if bench == "robolab":
        from .robolab.session import RoboLabSession

        return RoboLabSession({"task_name": task, "eval_seed": seed,
                               "height_seed": seed if height_seed is None else height_seed,
                               "custom_layout": json.loads(Path(layout_file).read_text()) if layout_file else None,
                               "prompt_variant": prompt_variant},
                              python=python, env_file=env_file, egl_device=egl, size=640)
    raise ValueError(f"unknown benchmark {bench!r}")


def load_config(path: str | None) -> dict:
    if not path or not Path(path).exists():
        return {}
    import yaml

    data = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: not a mapping of settings")
    return data


def settings_for(bench: str, task: str, config: str | None, sets: list[str]):
    from ..runtime.episode import Settings

    cfg = {**bench_defaults(bench, task), **load_config(config)}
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
    ap = argparse.ArgumentParser(prog="python -m rua_harness.benches.run", description=__doc__.splitlines()[0])
    ap.add_argument("--bench", required=True, choices=BENCHES)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--height-seed", type=int, help="RoboLab tabletop seed (defaults to --seed)")
    ap.add_argument("--layout-file", help="RoboLab custom episode layout JSON")
    variants = sorted(path.name.removeprefix("system_prompt.").removesuffix(".md")
                      for path in (ROOT / "prompts" / "robolab").glob("system_prompt.*.md"))
    ap.add_argument("--prompt-variant", choices=variants, help="RoboLab system prompt variant")
    ap.add_argument("--out", default=str(ROOT / "results" / "benches"))
    ap.add_argument("--config", default=str(ROOT / "config" / "benches.yml"))
    ap.add_argument("--python", default=None, help="the benchmark's Python")
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--egl", default=None, help="GPU index for rendering")
    ap.add_argument("--sim-socket", default=None,
                    help="simulator service: Unix socket path or tls://host:port")
    ap.add_argument("--split", default=None,
                    help="RoboCasa's kitchens: pretrain50 (default) or pretrain ($RUA_HARNESS_ROBOCASA_SPLIT)")
    ap.add_argument("--profile", default=None,
                    help="LIBERO environment profile (default: libero; or libero_robotiq)")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    args = ap.parse_args(argv)
    if args.height_seed is not None and args.bench != "robolab":
        ap.error("--height-seed is available for RoboLab")
    if args.layout_file and args.bench != "robolab":
        ap.error("--layout-file is available for RoboLab")
    if args.prompt_variant is not None and args.bench != "robolab":
        ap.error("--prompt-variant is available for RoboLab")

    key = args.bench.upper()
    python = args.python or os.environ.get(f"RUA_HARNESS_{key}_PYTHON")
    if not python:
        ap.error(f"--python or $RUA_HARNESS_{key}_PYTHON: the {args.bench} environment's Python")
    env_file = args.env_file or os.environ.get(f"RUA_HARNESS_{key}_ENV") or None
    egl = args.egl if args.egl is not None else os.environ.get("RUA_HARNESS_EGL_DEVICE")
    settings = settings_for(args.bench, args.task, args.config, args.set)
    if args.bench == "robolab" and not settings.script:
        settings.api_key()

    from ..runtime.episode import Episode

    split = args.split or os.environ.get(f"RUA_HARNESS_{key}_SPLIT") or None
    session = make_session(args.bench, args.task, args.seed, python=python, env_file=env_file, egl=egl, split=split,
                           height_seed=args.height_seed, prompt_variant=args.prompt_variant,
                           layout_file=args.layout_file, profile=args.profile)
    session.sim_socket = args.sim_socket or None
    episode = Episode(session, settings, Path(args.out))
    episode.run()
    result = episode.rec.dir / "result.json"
    summary = {"record": str(episode.rec.dir)}
    if result.exists():
        data = json.loads(result.read_text())
        summary.update({k: data.get(k) for k in ("task", "seed", "success", "step", "step_limit", "end", "turns",
                                                 "errors")})
    print(json.dumps(summary, ensure_ascii=False))
    if args.bench == "robolab":
        return 0 if result.exists() and data.get("infrastructure_valid") and data.get("success") else 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
