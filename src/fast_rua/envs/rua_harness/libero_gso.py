"""Base LIBERO Goal/Spatial/Object with the SFT model's RuaHarness Python/SAM interface."""

import os
from pathlib import Path

from fast_rua.envs.rua_harness.env import RuaHarnessLiberoEnv


class LiberoGsoEnv(RuaHarnessLiberoEnv):
    LIBERO_PROFILE = "libero"

    def harness_prompt(self):
        # Keep the SFT's tool documentation. The original fixed Panda cameras
        # need their original world description, not the calibrated Robotiq one.
        root = Path(os.environ["RUA_HARNESS_ROOT"]) / "prompts"
        parts = []
        for path in sorted((root / "libero_concise/source").glob("*.md")):
            if "." in path.stem:
                continue
            if path.name == "02_world.md":
                path = root / "libero" / path.name
            parts.append(path.read_text().strip())
        if not parts:
            raise FileNotFoundError("Missing RuaHarness prompt chapters")
        return "\n\n".join(parts) + "\n"
