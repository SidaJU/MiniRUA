"""Lossless per-action RGB/approximate-depth observations, recorded on the simulator side."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np


class Trajectory:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = h5py.File(path, "x")
        self.file.attrs["format"] = "rua_harness-robodojo-v1"
        self.file.attrs["alignment"] = "observation[i] follows action_from_previous[i]; first action is null"
        self.file.attrs["depth"] = "head approximate_depth only, uint16 millimetres; not exact geometry"
        self.count = 0
        self.last_step = None

    def append(self, obs, action=None):
        info = (obs.get("additional_info") or {}).get("rua_harness") or {}
        group = self.file.create_group(f"observations/{self.count:06d}")
        group.attrs["step"] = int(info.get("step") or 0)
        group.attrs["instruction"] = str(obs.get("instruction") or "")
        group.attrs["status_json"] = json.dumps(info)
        group.attrs["action_from_previous"] = json.dumps(action, default=lambda x: np.asarray(x).tolist())
        for key, value in (obs.get("state") or {}).items():
            arr = np.asarray(value)
            if arr.dtype.kind in "biuf":
                group.create_dataset("state/" + key, data=arr)
        for cam, fields in (obs.get("vision") or {}).items():
            for key in ("color", "approximate_depth", "intrinsic_matrix", "extrinsic_matrix"):
                if key not in fields or (key == "approximate_depth" and cam != "cam_head"):
                    continue
                arr = np.asarray(fields[key])
                if arr.dtype.kind not in "biuf":
                    raise ValueError(f"trajectory expects decoded numeric {cam}/{key}, got {arr.dtype}")
                group.create_dataset(f"vision/{cam}/{key}", data=arr,
                                     compression="lzf" if arr.ndim >= 2 else None)
        self.last_step = info.get("step")
        self.count += 1
        self.file.attrs["observations"] = self.count
        self.file.flush()

    def close(self, verdict):
        self.file.attrs["verdict_json"] = json.dumps(verdict)
        self.file.close()
