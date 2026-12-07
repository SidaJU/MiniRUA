"""RoboDojo-side episode loop for RuaHarness (runs in the simulator's Python; stdlib only).

1. ``get_action`` may answer "wait" while the model is thinking: poll again while the simulation holds.
2. An empty answer means the agent finished: leave the loop and let RoboDojo judge the scene.
3. Every observation carries the episode's step count and limit, and the verdict returns at trial end.
"""

from __future__ import annotations

import os
import time
from typing import Any

STATUS_KEY = "rua_harness"


def _renders_current_state() -> bool:
    """Newer RoboDojo clients render the current physics state before capturing pictures."""
    try:
        import importlib

        importlib.import_module("env.camera_manager.capture.render_sync")
        return True
    except Exception:  # noqa: BLE001
        return False


_FRESH_PICTURES = None


def _episode_status(env: Any) -> dict:
    global _FRESH_PICTURES
    if _FRESH_PICTURES is None:
        _FRESH_PICTURES = _renders_current_state()
    status: dict[str, Any] = {"pictures_behind": 0 if _FRESH_PICTURES else 1}
    if hasattr(env, "_rua_harness_timing"):
        status["timing"] = dict(env._rua_harness_timing)
    counts = getattr(env, "take_action_cnt", None)
    if counts is not None:
        try:
            status["step"] = int(counts[0])
        except (TypeError, IndexError, ValueError):
            pass
    elif isinstance(getattr(env, "episode_step", None), int):
        status["step"] = env.episode_step
    for attr in ("step_lim", "episode_step_limit"):
        value = getattr(env, attr, None)
        if value is not None:
            try:
                status["step_limit"] = int(value)
                break
            except (TypeError, ValueError):
                continue
    for attr in ("task_name", "eval_seed"):
        value = getattr(env, attr, None)
        if value is not None:
            status[attr] = value
    seeds = getattr(env, "env_seeds", None)
    if seeds is not None:
        try:
            status["layout"] = int(seeds[0])
        except (TypeError, IndexError, ValueError):
            pass
    return status


def _is_wait(answer: Any) -> bool:
    return (isinstance(answer, (list, tuple)) and len(answer) == 1 and isinstance(answer[0], dict)
            and answer[0].get(STATUS_KEY) == "wait")


def _close_out(env: Any) -> None:
    """The agent stopped before RoboDojo ended the episode: run the final judgement now."""
    if env.is_episode_end() or not hasattr(env, "success"):
        return
    running = env.get_running_env_idx_list() if hasattr(env, "get_running_env_idx_list") else [0]
    for idx in running:
        env.success[idx] = False
    env.is_episode_end()


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    model_client.call(func_name="reset")
    TASK_ENV._rua_harness_timing = {"simulator_s": 0.0, "physics_s": 0.0,
                                    "observation_s": 0.0, "recording_s": 0.0}
    counters = TASK_ENV._rua_harness_timing
    recorder = None
    if os.environ.get("RUA_HARNESS_TRAJECTORY_PATH"):
        from rua_harness.xpl.trajectory import Trajectory
        recorder = Trajectory(os.environ["RUA_HARNESS_TRAJECTORY_PATH"])
    previous_action = None

    def observe(final: bool = False):
        start = time.monotonic()
        try:
            obs = TASK_ENV.get_obs_batch(env_idx_list=[0], last_frame=True)[0] if final else TASK_ENV.get_obs()
        finally:
            elapsed = time.monotonic() - start
            counters["observation_s"] += elapsed
            counters["simulator_s"] += elapsed
        if os.environ.get("RUA_HARNESS_HEAD_DEPTH") == "1":
            for cam, fields in (obs.get("vision") or {}).items():
                fields.pop("depth", None)
                if cam != "cam_head":
                    fields.pop("approximate_depth", None)
        extra = dict(obs.get("additional_info") or {})
        extra[STATUS_KEY] = _episode_status(TASK_ENV)
        obs["additional_info"] = extra
        if recorder is not None and recorder.last_step != extra[STATUS_KEY].get("step"):
            start = time.monotonic()
            recorder.append(obs, previous_action)
            counters["recording_s"] += time.monotonic() - start
            extra[STATUS_KEY]["timing"] = dict(counters)
        return obs

    try:
        while not TASK_ENV.is_episode_end():
            obs = observe()
            model_client.call(func_name="update_obs", obs=obs)
            answer = model_client.call(func_name="get_action")
            while _is_wait(answer):
                answer = model_client.call(func_name="get_action")
            if not answer:
                break
            for action in answer:
                previous_action = action
                start = time.monotonic()
                try:
                    TASK_ENV.take_action(action)
                finally:
                    elapsed = time.monotonic() - start
                    counters["physics_s"] += elapsed
                    counters["simulator_s"] += elapsed
                if TASK_ENV.is_episode_end():
                    break
    finally:
        if recorder is not None:
            try:
                observe(final=True)
            except Exception as exc:
                print(f"[RuaHarness] final trajectory observation failed: {type(exc).__name__}: {exc}", flush=True)
        _close_out(TASK_ENV)
        verdict = _episode_status(TASK_ENV)
        try:
            verdict["success"] = bool(TASK_ENV.success[0])
        except (TypeError, IndexError, AttributeError):
            verdict["success"] = False
        try:
            scores = TASK_ENV.reward_manager.get_score() if hasattr(TASK_ENV, "get_score") else None
            if scores is not None:
                verdict["progress"] = 100.0 if verdict["success"] else float(scores[0])
        except Exception:  # noqa: BLE001
            pass
        if recorder is not None:
            recorder.close(verdict)
        try:
            model_client.call(func_name="trial_end", obs=verdict)
        except Exception as exc:  # noqa: BLE001
            print(f"[RuaHarness] verdict not delivered to the policy server: {exc}", flush=True)


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    n = int(getattr(TASK_ENV, "num_envs", 1) or 1)
    if n > 1:
        raise RuntimeError(f"RuaHarness runs one conversation per environment; got {n} environments. "
                           "Set eval_batch: false in deploy.yml.")
    eval_one_episode(TASK_ENV, model_client)
