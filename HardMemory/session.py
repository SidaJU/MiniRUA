"""Standalone HardMemory session wrapping LiberoSession without modifying harness/."""

from __future__ import annotations

import socket
import subprocess
from pathlib import Path
from typing import Any

from rua_harness.benches.libero.session import LiberoSession
from rua_harness.benches.session import SimServer, server_env

from .tasks import TASKS

MINI_RUA_ROOT = Path(__file__).resolve().parents[1]
HARNESS_SRC = MINI_RUA_ROOT / "harness" / "src"


class _HardMemorySimServer(SimServer):
    """SimServer that allows standalone `HardMemory.server` and keeps MiniRUA + harness/src on PYTHONPATH."""

    def __init__(self, module: str, python: str, *, env_file: str | None = None, egl_device: str | None = None,
                 log_path: Path | None = None, timeout_s: float = 900.0, address: str | None = None):
        import threading
        self.module = module
        self.python = python
        self.env_file = env_file
        self.egl_device = egl_device
        self.log_path = log_path
        self.timeout_s = timeout_s
        self.address = address
        self.warm = None
        self.proc = None
        self.sock = None
        self.lock = threading.Lock()
        self.calls = 0
        self.seconds = 0.0

    def start(self) -> None:
        if self.address:
            self._connect()
            return
        ours, theirs = socket.socketpair()
        env = server_env(self.env_file, self.egl_device)
        env["PYTHONPATH"] = f"{MINI_RUA_ROOT}:{HARNESS_SRC}"
        log = open(self.log_path, "ab") if self.log_path else subprocess.DEVNULL
        workdir = self.log_path.parent if self.log_path else MINI_RUA_ROOT
        try:
            self.proc = subprocess.Popen(
                [self.python, "-m", self.module, str(theirs.fileno())],
                pass_fds=(theirs.fileno(),),
                env=env,
                cwd=str(workdir),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        finally:
            theirs.close()
            if log is not subprocess.DEVNULL:
                log.close()
        ours.settimeout(self.timeout_s)
        self.sock = ours


class HardMemorySession(LiberoSession):
    bench = "hard_memory"
    server_module = "HardMemory.server"

    def __init__(self, info: dict[str, Any], *, python: str, env_file: str | None = None,
                 egl_device: str | None = None, **kwargs: Any):
        task_name = str(info["task_name"])
        if task_name not in TASKS:
            raise ValueError(f"Unknown HardMemory task {task_name!r}; available: {sorted(TASKS)}")
        spec = TASKS[task_name]
        super().__init__({**info, "task_name": spec.base_task}, python=python,
                         env_file=env_file, egl_device=egl_device, **kwargs)
        self.task = spec.name
        self.base_task = spec.base_task
        self.spec = spec

    def prompt_folder(self) -> str:
        return "libero"

    def start_server(self, log_path: Path | None) -> None:
        self.server = _HardMemorySimServer(
            self.server_module,
            self.python,
            env_file=self.env_file,
            egl_device=self.egl_device,
            log_path=log_path,
            timeout_s=self.server_timeout_s,
            address=self.sim_socket,
        )
        self.server.start()

    def open_args(self) -> dict[str, Any]:
        args = super().open_args()
        args["task"] = self.task
        return args

    def labels(self) -> dict[str, Any]:
        out = super().labels()
        out["base_task"] = self.base_task
        if self.status.get("hard_memory") is not None:
            out["hard_memory"] = self.status["hard_memory"]
        return out

    def conclude(self, timeout_s: float) -> dict | None:
        if self.server is not None and not self.finished:
            try:
                st = self.server.call("status")
                if isinstance(st, dict) and st.get("hard_memory") is not None:
                    self._final_hard_memory = st["hard_memory"]
            except Exception:
                pass
        return super().conclude(timeout_s)

    def result_fields(self, verdict: dict) -> dict[str, Any]:
        out = super().result_fields(verdict)
        out["base_task"] = self.base_task
        hm = getattr(self, "_final_hard_memory", None)
        if hm is None:
            hm = self.facts.get("hard_memory")
        out["hard_memory"] = hm
        return out

    def card(self, settings) -> tuple[str, dict]:
        text, used = super().card(settings)
        text = text.replace(
            f"(LIBERO-PRO, task {self.index} of {self.suite})",
            f"(HardMemory swap task, built on {self.base_task} / {self.suite})",
        )
        used["base_task"] = self.base_task
        return text, used
