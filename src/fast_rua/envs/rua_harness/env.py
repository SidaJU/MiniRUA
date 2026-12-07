from __future__ import annotations

import os
import time
from pathlib import Path
from uuid import uuid4

from fast_rua.envs.rua_harness.protocol import TRANSPORT, check_action
from fast_rua.envs.rua_harness.task_skills import append_task_skill, validate_skill_mode
from fast_rua.sim.env import EpisodeLost, StatefulEnv
from fast_rua.sim.schemas import ServerContext


class RuaHarnessLiberoEnv(StatefulEnv):
    """One persistent RuaHarness session and sandbox per trajectory, never shared by GRPO siblings.

    The installed RuaHarness LIBERO adapter uses liberopro/robosuite 1.5. Base LIBERO suites
    are selected explicitly; PRO perturbations are separate episode files, never inferred.
    Model code runs only in RuaHarness's sandbox, not in a Ray worker or the simulator host.
    """

    # Use the original LIBERO slots on rollout nodes; CPU Mesa rendering, no policy GPU reservation.
    SERVER_RESOURCES = {"num_cpus": 1, "resources": {"libero": 1}}
    START_TIMEOUT_S = 600.0
    OPEN_TIMEOUT_S = 900.0
    STEP_TIMEOUT_S = 2000.0
    SCHEMA = {}  # Python/finish has its own protocol, not pose-delta JSON.
    CAMERAS = ("agentview", "wrist")
    ENVIRONMENT_PROMPT = ""
    EMBODIMENT = "panda"
    LIBERO_PROFILE = "libero"
    LOG_KEYS = ("native_steps", "record_dir")

    @classmethod
    def server_n(cls, config, cluster_resources):
        count = int(config["server_n"])
        available = int(cluster_resources.get("libero", 0))
        if count < 1 or count > available:
            raise ValueError(f"Requested {count} RuaHarness servers; cluster offers {available}")
        return count

    @classmethod
    def session_cap(cls, config):
        return int(config["server_n"])

    @classmethod
    def setup_env(cls, context: ServerContext):
        from fast_rua.sim.process import SimulatorProcess

        config = context.config
        root = Path(os.environ["RUA_HARNESS_ROOT"]).resolve()
        if not (root / "src/rua_harness/kernel/host.py").is_file():
            raise FileNotFoundError(f"Not a RuaHarness checkout: {root}")
        mesa = Path(os.environ["LIBERO_MESA_DIR"])
        vendor = mesa / "share/glvnd/egl_vendor.d/50_mesa.json"
        if not vendor.is_file():
            raise FileNotFoundError(f"Fast-RUA's CPU Mesa installation is missing: {vendor}")
        variables = {
            **os.environ,
            "PYTHONPATH": str(root / "src"),
            "RUA_HARNESS_CPU_RENDER": "1",
            "RUA_HARNESS_EGL_DEVICE": "",
            "HEXA_EGL_DEVICE": "",
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "EGL_PLATFORM": "device",
            "MUJOCO_EGL_DEVICE_ID": "0",
            "CUDA_VISIBLE_DEVICES": "",
            "__EGL_VENDOR_LIBRARY_FILENAMES": str(vendor),
            "LIBGL_DRIVERS_PATH": str(mesa / "lib/dri"),
            "GALLIUM_DRIVER": "llvmpipe",
            "LIBGL_ALWAYS_SOFTWARE": "1",
            "LP_NUM_THREADS": "1",
            "LD_LIBRARY_PATH": os.pathsep.join(
                filter(None, [str(mesa / "lib"), os.environ.get("RUA_HARNESS_HOST_LIB"), os.environ.get("LD_LIBRARY_PATH")])
            ),
            "XDG_RUNTIME_DIR": str(context.log_dir / "xdg"),
            "RUA_HARNESS_RECORDS": str(context.log_dir / "episodes"),
            "RUA_HARNESS_RL_PROMPT_PROFILE": config.get("prompt_profile", ""),
            "RUA_HARNESS_RL_SKILL_MODE": validate_skill_mode(config.get("skill_mode", "off")),
            "RUA_HARNESS_NATIVE_XML": "1" if config.get("native_xml") else "0",
            "RUA_HARNESS_RL_MAX_TURNS": str(config.get("max_turns", 40)),
            "RUA_HARNESS_RL_BUDGET_S": str(config.get("budget_s", 7200)),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        Path(variables["XDG_RUNTIME_DIR"]).mkdir(parents=True, exist_ok=True, mode=0o700)
        process = SimulatorProcess(
            "rua_harness", cls, os.environ["RUA_HARNESS_PYTHON"], [], variables, root, context.log_dir
        )
        return [process], 1

    @classmethod
    def task_name(cls, env_args):
        return f"{env_args['suite']}/task_{env_args['task_id']}"

    def __init__(self, suite: str, task_id: int, trial_id: int):
        if not 0 <= int(task_id) < 10 or not 0 <= int(trial_id) < 50:
            raise ValueError("Expected task_id in 0..9 and trial_id in 0..49")
        self.suite, self.task_id, self.trial_id = suite, int(task_id), int(trial_id)
        self.session = self.kernel = self.rec = None
        self.pictures = []
        self.turns = 0
        self.terminal = False
        self.started = None
        self.picture_number = 0
        self.cells = 0
        self.skill_mode = validate_skill_mode(os.environ.get("RUA_HARNESS_RL_SKILL_MODE", "off"))
        self.skill_audit = {"mode": self.skill_mode, "applied": False}
        self.concise_prompt = os.environ.get("RUA_HARNESS_RL_PROMPT_PROFILE") in ("libero_concise", "libero_gso_concise")
        self.max_turns = int(os.environ.get("RUA_HARNESS_RL_MAX_TURNS", "40"))
        self.budget_s = float(os.environ.get("RUA_HARNESS_RL_BUDGET_S", "7200"))
        if self.max_turns < 1 or self.budget_s <= 0:
            raise ValueError("Positive turn and time budgets required")

    def open(self):
        if os.environ.get("RUA_HARNESS_CPU_RENDER") == "1":
            from fast_rua.envs.rua_harness.rendering import select_software_device

            select_software_device()
        from rua_harness.kernel.host import Kernel
        from rua_harness.runtime.episode import Settings
        from rua_harness.runtime.records import Records

        sam = os.environ.get("RUA_HARNESS_SAM3_URL", "")
        if not sam:
            raise RuntimeError("RUA_HARNESS_SAM3_URL is required: do not silently disable harness perception")
        settings = Settings(skills=False, ladder=False, sam3_url=sam, max_turns=self.max_turns, budget_s=self.budget_s)
        self.session = self.make_session()
        # UUID avoids collisions when n siblings reset the same task at the same second.
        self.rec = Records(Path(os.environ["RUA_HARNESS_RECORDS"]), self.session.info, name=uuid4().hex)
        try:
            self.session.open(settings, self.rec, self._attach)
            if self.concise_prompt:
                self.started = time.monotonic()
            if self.session.over:
                raise EpisodeLost("Simulator returned a terminal initial state")
            if not self.session.perception:
                raise RuntimeError(f"RuaHarness perception unavailable: {self.session.errors}")
            self.kernel = Kernel(
                self.rec.workspace,
                self.session.dispatch,
                proxy=self.session.proxy,
                cpu_s=settings.cell_cpu_s,
                idle_s=settings.cell_idle_s,
                total_s=settings.cell_total_s,
                log=self.rec.event,
                timing=self.session.timing,
            )
            self.kernel.start()
            card, _ = self.session.card(settings)
            card, self.skill_audit = append_task_skill(card, self.suite, self.task_id, self.skill_mode)
            self.rec.write_json("skill.json", self.skill_audit)
            if self.concise_prompt:
                label = "LIBERO" if self.LIBERO_PROFILE == "libero" else "LIBERO randomized camera and gripper"
                card = card.replace("LIBERO-PRO", label)
                card += (f"\nYou have up to {self.max_turns} replies and {self.budget_s / 60:.0f} minutes "
                         f"for this episode; {self.session.timing_note()}\n")
            elif self.suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
                card = card.replace("(LIBERO-PRO,", "(LIBERO base suite in the RuaHarness LIBERO-PRO backend,")
            native_xml = os.environ.get("RUA_HARNESS_NATIVE_XML") == "1"
            self.prompt = self.harness_prompt()
            if not native_xml:
                self.prompt += "\n" + TRANSPORT
            self.rec.write_text("prompt.md", self.prompt + "\n" + card)
            if not self.concise_prompt:
                self.started = time.monotonic()
            self.pictures = []
            for camera, image in self.session.start_pictures():
                self._attach(camera, image, f"{camera} at the start")
            result = self._result(card, 0, "opened")
            if self.concise_prompt:
                result["reply_limit"] = self.max_turns
                result["seconds_remaining"] = max(0.0, self.budget_s - (time.monotonic() - self.started))
            if native_xml:
                result["native_tools"] = self.session.tools()
                result["nudge_text"] = self.session.nudge_text()
                result["nudges"] = settings.nudges
            return result
        except BaseException:
            self.close()
            raise

    def make_session(self):
        from rua_harness.benches.libero.session import LiberoSession

        return LiberoSession(
            {"task_name": f"{self.suite}_t{self.task_id}", "eval_seed": self.trial_id},
            python=os.environ["RUA_HARNESS_LIBERO_PYTHON"],
            env_file=os.environ.get("RUA_HARNESS_LIBERO_ENV"),
            egl_device=os.environ.get("RUA_HARNESS_EGL_DEVICE"),
            embodiment=self.EMBODIMENT,
            **self.libero_session_options(),
        )

    def libero_session_options(self):
        return {"profile": self.LIBERO_PROFILE}

    def harness_prompt(self):
        from rua_harness.runtime.card import system_prompt

        chapters = "libero_concise/source" if self.concise_prompt else self.LIBERO_PROFILE
        prompt = system_prompt(chapters)
        if self.LIBERO_PROFILE == "libero_robotiq" and self.session is not None:
            from rua_harness.benches.libero.geometry import render_prompt
            prompt = render_prompt(prompt, self.session.facts)
        return prompt

    def _attach(self, kind, image, caption):
        from PIL import Image

        picture = image.copy() if isinstance(image, Image.Image) else Image.fromarray(image).convert("RGB")
        label = caption or kind
        if self.rec is not None:
            import io

            self.picture_number += 1
            buffer = io.BytesIO()
            picture.convert("RGB").save(buffer, format="JPEG", quality=90)
            path = self.rec.picture(self.picture_number, kind, buffer.getvalue())
            self.rec.event({"kind": "picture", "path": path, "caption": caption, "reply": self.turns})
            if self.concise_prompt:
                label = f"[picture {self.picture_number}: {label}]"
                buffer.seek(0)
                with Image.open(buffer) as jpeg:
                    picture = jpeg.convert("RGB")
        self.pictures.append((label, picture))
        # Bound output image memory as well as the number sent to the policy.
        self.pictures = self.pictures[-8:]

    def step(self, action):
        # A reply may contain multiple tool calls, or no calls at all.
        reply = self.turns + 1
        if self.concise_prompt and "reply_number" in action:
            reply = action["reply_number"]
            action = action["action"]
            if type(reply) is not int or reply < max(self.turns, 1):
                raise ValueError("Expected a nondecreasing model reply number")
        check_action(action)
        if self.terminal:
            raise RuntimeError("Episode already ended")
        before = int(self.session.step or 0)
        self.pictures = []
        if self.concise_prompt and reply > self.max_turns:
            self.terminal = True
            return self._result("Episode reply budget exhausted.", before, "turn_limit")
        self.turns = reply
        if time.monotonic() - self.started >= self.budget_s:
            self.terminal = True
            return self._result("Episode time budget exhausted.", before, "time_limit")
        if action["name"] == "finish":
            self.session.conclude(60.0)
            self.terminal = True
            self.rec.event({"kind": "finish", **action["arguments"]})
            return self._result("Episode ended; success is determined by the simulator.", before, "finish")
        result = self.kernel.run(action["arguments"]["code"])
        if self.session.failure:
            raise EpisodeLost(self.session.failure)
        if self.concise_prompt:
            from rua_harness.runtime.episode import _clip

            text = result.output
            if result.error:
                text = (text.rstrip("\n") + "\n" if text.strip() else "") + result.error
            text = _clip(text.strip("\n") or "(no output)")
            text += f"\n— step {self.session.step} of {self.session.step_limit} · reply {self.turns} of {self.max_turns}"
            if result.restarted:
                text += " · the Python session was restarted"
            if result.stopped or self.session.over:
                text += "\n" + self.session.over_text()
        else:
            text = result.output
            if result.error:
                text = text.rstrip() + "\n" + result.error
            text = text.strip() or "(no output)"
            if len(text) > 16000:
                text = text[:8000] + "\n[output truncated]\n" + text[-8000:]
            text += f"\nstep {self.session.step} of {self.session.step_limit}; reply {self.turns} of {self.max_turns}"
            if result.restarted:
                text += "\nThe Python session was restarted; previous variables are lost."
        self.cells += 1
        self.rec.cell(
            self.cells if self.concise_prompt else self.turns,
            action["arguments"]["code"],
            {
                "output": result.output,
                "error": result.error,
                "calls": result.calls,
                "step_before": before,
                "step_after": self.session.step,
            },
        )
        self.terminal = self.session.over or (not self.concise_prompt and self.turns >= self.max_turns)
        return self._result(text, before, "env" if self.session.over else "turn_limit" if self.terminal else "cell")

    def _result(self, text, before, outcome):
        if self.session.failure:
            raise EpisodeLost(self.session.failure)
        self.terminal = self.terminal or self.session.over
        verdict = self.session.verdict or {}
        success = bool(verdict.get("success")) and not verdict.get("failure")
        after = int(self.session.step or 0)
        # Stateful replay is never used. Keep real control-step counts, not fake native motion vectors.
        actions = [{"control_step": n} for n in range(before + 1, after + 1)]
        content = [{"type": "text", "text": text}]
        for caption, image in self.pictures:
            content.extend([{"type": "text", "text": caption}, {"type": "image", "image": image}])
        if not self.terminal:
            self.session.pictures_shown()
        return {
            "images": [image for _, image in self.pictures] if not self.terminal else None,
            "content": content if not self.terminal else None,
            "system_prompt": self.prompt,
            "state": None,
            "actions": actions,
            "rewards": [float(success)] if self.terminal else [],
            "done": self.terminal,
            "executed": len(actions),
            "native_steps": after,
            "outcome": outcome,
            "instruction": self.session.instruction,
            "record_dir": str(self.rec.dir),
        }

    def close(self):
        try:
            if self.rec is not None:
                self.rec.write_json(
                    "result.json",
                    {
                        "suite": self.suite,
                        "task_id": self.task_id,
                        "trial_id": self.trial_id,
                        "task_skill": self.skill_audit,
                        "geometry": ({key: self.session.facts.get(key) for key in
                                      ("environment", "embodiment", "eef", "camera_calibration", "initial_camera_poses_cv", "initial_tool_angles")}
                                     if self.session is not None and hasattr(self.session, "facts") else {}),
                        **({"task": self.task, "instruction_type": self.instruction_type}
                           if hasattr(self, "task") else {}),
                        "turns": self.turns,
                        "verdict": self.session.verdict if self.session is not None else None,
                    },
                )
        finally:
            try:
                if self.kernel is not None:
                    self.kernel.close()
            finally:
                try:
                    if self.session is not None:
                        self.session.close()
                finally:
                    if self.rec is not None:
                        self.rec.close()
