"""Explicit environment contracts; selecting standard LIBERO never reads variant defaults."""
import hashlib
import os
from pathlib import Path

DEFAULT_CAMERA_CONFIG = str(Path(__file__).resolve().parents[4] / "config/libero.fr3.cameras.json")


def select_embodiment(task, seed, random_seed=0):
    digest = hashlib.sha256(f"embodiment-v1:{random_seed}:{task}:{seed}".encode()).digest()
    return ("panda", "droid")[digest[0] % 2]


def resolve_profile(profile, task, seed, *, size=512, embodiment=None,
                    camera_config=None, camera_view=None, camera_seed=None):
    if profile == "libero":
        # Ignore all ambient and explicit experimental overrides for this environment.
        return dict(profile=profile, size=512, embodiment="panda", camera_config="native",
                    camera_view="native", camera_seed=0)
    if profile not in (None, "libero_robotiq"):
        raise ValueError(f"Unknown LIBERO environment: {profile}")
    if profile == "libero_robotiq":
        random_seed = int(camera_seed if camera_seed is not None else 0)
        config = camera_config or DEFAULT_CAMERA_CONFIG
        if config == "native":
            raise ValueError("libero_robotiq requires calibrated camera intrinsics and resolution")
        return dict(profile=profile, size=512, embodiment=select_embodiment(task, seed, random_seed),
                    camera_config=config, camera_view=camera_view or "random", camera_seed=random_seed)
    # Direct simulator diagnostics retain explicit, single-embodiment overrides.
    return dict(profile=None, size=int(size), embodiment=embodiment or os.environ.get("RUA_HARNESS_LIBERO_ROBOT", "panda"),
                camera_config=camera_config or os.environ.get("RUA_HARNESS_LIBERO_CAMERA_CONFIG", DEFAULT_CAMERA_CONFIG),
                camera_view=camera_view or os.environ.get("RUA_HARNESS_LIBERO_CAMERA_VIEW", "right"),
                camera_seed=int(camera_seed if camera_seed is not None else os.environ.get("RUA_HARNESS_LIBERO_CAMERA_SEED", "0")))
