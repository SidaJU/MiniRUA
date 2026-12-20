"""Client for MiniRUA's Geo3D service (VGGT RGB-only metric depth, normals, and Stage 2 3DGS)."""

from __future__ import annotations

import base64
import io
import json
import math
import zlib
from typing import Any

import httpx
import numpy as np
from PIL import Image


def _rgb_to_b64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _zb64_to_arr(b64_str: str, shape: tuple[int, ...]) -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(b64_str))
    return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()


def compute_world_normals(
    depth: np.ndarray,
    pose_c2w_gl: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    """Compute unit surface normals in world/arm frame from a metric depth map."""
    H, W = depth.shape
    d_smooth = depth.astype(np.float32)
    try:
        import cv2
        d_smooth = cv2.GaussianBlur(d_smooth, (5, 5), 1.0)
    except ImportError:
        pass
    u = np.arange(W, dtype=np.float32)[None, :]
    v = np.arange(H, dtype=np.float32)[:, None]

    # OpenGL camera coordinates: x right, y up, -z forward
    x_cam = (u - cx) / fx * d_smooth
    y_cam = -(v - cy) / fy * d_smooth
    z_cam = -d_smooth
    pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)

    R = pose_c2w_gl[:3, :3].astype(np.float32)
    t = pose_c2w_gl[:3, 3].astype(np.float32)
    pts_world = pts_cam @ R.T + t

    dx = np.zeros_like(pts_world)
    dy = np.zeros_like(pts_world)
    dx[:, 1:-1, :] = pts_world[:, 2:, :] - pts_world[:, :-2, :]
    dy[1:-1, :, :] = pts_world[2:, :, :] - pts_world[:-2, :, :]

    # cross(dy, dx) points toward camera (+z_cam / upward on tabletop)
    normals = np.cross(dy, dx)
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / np.maximum(norm, 1e-8)

    view_dir = t[None, None, :] - pts_world
    dot = np.sum(normals * view_dir, axis=-1, keepdims=True)
    normals = np.where(dot < 0, -normals, normals)
    normals[d_smooth <= 0.02] = 0.0
    return normals.astype(np.float32)


def summarize_surface(
    normal_map: np.ndarray,
    depth_map: np.ndarray,
    xy: tuple[float, float],
    radius: int = 4,
) -> dict[str, Any]:
    """Summarize local surface normal, tilt, and flatness around pixel (x, y)."""
    H, W = normal_map.shape[:2]
    ix = int(round(float(xy[0])))
    iy = int(round(float(xy[1])))
    if not (0 <= ix < W and 0 <= iy < H):
        return {"ok": False, "error": f"pixel ({ix}, {iy}) out of bounds ({W}x{H})"}

    x0, x1 = max(0, ix - radius), min(W, ix + radius + 1)
    y0, y1 = max(0, iy - radius), min(H, iy + radius + 1)
    patch_n = normal_map[y0:y1, x0:x1].reshape(-1, 3)
    patch_d = depth_map[y0:y1, x0:x1].reshape(-1)
    valid = (np.linalg.norm(patch_n, axis=-1) > 0.5) & (patch_d > 0.02)
    if int(valid.sum()) < 3:
        return {"ok": False, "error": "no valid geometry at pixel"}

    vn = patch_n[valid]
    mean_n = vn.mean(axis=0)
    norm_len = float(np.linalg.norm(mean_n))
    if norm_len < 1e-6:
        return {"ok": False, "error": "degenerate normal"}
    unit_n = mean_n / norm_len
    flatness = float(np.mean(vn @ unit_n))
    nz = max(-1.0, min(1.0, float(unit_n[2])))
    tilt_deg = float(math.degrees(math.acos(abs(nz))))

    # Approach vector is -unit_n (pointing into the surface)
    ax, ay, az = -float(unit_n[0]), -float(unit_n[1]), -float(unit_n[2])
    horiz = math.hypot(ax, ay)
    # In RuaHarness: pitch 0 = horizontal, pitch 90 = straight down (-z)
    approach_pitch = float(math.degrees(math.atan2(-az, horiz)))
    approach_yaw = float(math.degrees(math.atan2(ay, ax))) if horiz > 1e-4 else 0.0

    return {
        "ok": True,
        "normal": [round(float(unit_n[0]), 4), round(float(unit_n[1]), 4), round(float(unit_n[2]), 4)],
        "tilt_deg": round(tilt_deg, 1),
        "flatness": round(flatness, 4),
        "stable_place": bool(tilt_deg < 15.0 and flatness > 0.96),
        "approach_pitch": round(approach_pitch, 1),
        "approach_yaw": round(approach_yaw, 1),
    }


class Geo3DClient:
    def __init__(self, base_url: str, timeout: float = 180.0):
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(trust_env=False, timeout=timeout)

    def close(self) -> None:
        self.client.close()

    def predict_depth(self, views_payload: list[dict[str, Any]]) -> dict[str, Any]:
        payload_views = []
        for v in views_payload:
            item = {
                "name": v["name"],
                "image_b64": _rgb_to_b64(v["image"]),
                "pose": np.asarray(v["pose"], dtype=float).tolist(),
                "focal": float(v["focal"]),
                "fx": float(v.get("fx", v["focal"])),
                "fy": float(v.get("fy", v["focal"])),
                "cx": float(v.get("cx", (v["image"].shape[1] - 1) / 2.0)),
                "cy": float(v.get("cy", (v["image"].shape[0] - 1) / 2.0)),
            }
            if v.get("anchors"):
                item["anchors"] = v["anchors"]
            payload_views.append(item)

        resp = self.client.post(f"{self.base_url}/predict_depth", json={"views": payload_views})
        resp.raise_for_status()
        data = resp.json()
        if not data.get("ok"):
            raise RuntimeError(f"Geo3D error: {data.get('error')}")

        parsed: dict[str, dict[str, np.ndarray]] = {}
        for cam, info in data["views"].items():
            H, W = int(info["height"]), int(info["width"])
            parsed[cam] = {
                "depth": _zb64_to_arr(info["depth_b64"], (H, W)),
                "conf": _zb64_to_arr(info["conf_b64"], (H, W)),
                "normal": _zb64_to_arr(info["normal_b64"], (H, W, 3)),
            }
        return {
            "scale": float(data.get("scale", 1.0)),
            "elapsed_ms": float(data.get("elapsed_ms", 0.0)),
            "views": parsed,
        }

    def _encode_views(self, views_payload: list[dict[str, Any]]) -> list[dict[str, Any]]:
        payload_views = []
        for v in views_payload:
            item = {
                "name": v["name"],
                "image_b64": _rgb_to_b64(v["image"]),
                "pose": np.asarray(v["pose"], dtype=float).tolist(),
                "focal": float(v["focal"]),
                "fx": float(v.get("fx", v["focal"])),
                "fy": float(v.get("fy", v["focal"])),
                "cx": float(v.get("cx", (v["image"].shape[1] - 1) / 2.0)),
                "cy": float(v.get("cy", (v["image"].shape[0] - 1) / 2.0)),
            }
            if v.get("robot") is not None:
                raw_r = np.ascontiguousarray(np.asarray(v["robot"], dtype=np.uint8)).tobytes()
                item["robot_b64"] = base64.b64encode(zlib.compress(raw_r, level=1)).decode("ascii")
            payload_views.append(item)
        return payload_views

    def gs_update(
        self,
        scene_id: str,
        views_payload: list[dict[str, Any]],
        steps: int | None = None,
        use_gs_depth: bool = True,
        async_opt: bool | None = None,
    ) -> dict[str, Any]:
        payload_views = self._encode_views(views_payload)
        req_body: dict[str, Any] = {
            "scene_id": scene_id,
            "views": payload_views,
            "use_gs_depth": use_gs_depth,
        }
        if steps is not None:
            req_body["steps"] = int(steps)
        if async_opt is not None:
            req_body["async_opt"] = bool(async_opt)
        resp = self.client.post(f"{self.base_url}/gs_update", json=req_body)
        resp.raise_for_status()
        data = resp.json()
        if not data.get("ok"):
            raise RuntimeError(f"Geo3D gs_update error: {data.get('error')}")

        parsed: dict[str, dict[str, np.ndarray]] = {}
        for cam, info in data["views"].items():
            H, W = int(info["height"]), int(info["width"])
            parsed[cam] = {
                "depth": _zb64_to_arr(info["depth_b64"], (H, W)),
                "conf": _zb64_to_arr(info["conf_b64"], (H, W)),
                "normal": _zb64_to_arr(info["normal_b64"], (H, W, 3)),
            }
        return {
            "scale": float(data.get("scale", 1.0)),
            "elapsed_ms": float(data.get("elapsed_ms", 0.0)),
            "gs": data.get("gs", {}),
            "views": parsed,
        }

    def gs_render(
        self,
        scene_id: str,
        *,
        pos: list[float] | None = None,
        look_at: list[float] | None = None,
        pose: list[list[float]] | None = None,
        focal: float = 480.0,
        width: int = 512,
        height: int = 512,
    ) -> dict[str, Any]:
        resp = self.client.post(
            f"{self.base_url}/gs_render",
            json={
                "scene_id": scene_id,
                "pos": pos,
                "look_at": look_at,
                "pose": pose,
                "focal": focal,
                "width": width,
                "height": height,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        if not data.get("ok"):
            raise RuntimeError(f"Geo3D gs_render error: {data.get('error')}")
        H, W = int(data["height"]), int(data["width"])
        rgb = np.asarray(Image.open(io.BytesIO(base64.b64decode(data["rgb_b64"]))).convert("RGB"), dtype=np.uint8)
        depth = _zb64_to_arr(data["depth_b64"], (H, W))
        normal = _zb64_to_arr(data["normal_b64"], (H, W, 3))
        return {
            "rgb": rgb,
            "depth": depth,
            "normal": normal,
            "num_gaussians": int(data["num_gaussians"]),
            "num_keyframes": int(data["num_keyframes"]),
            "psnr": float(data["psnr"]),
        }

    def gs_stream(
        self, scene_id: str, views_payload: list[dict[str, Any]], steps: int | None = None
    ) -> dict[str, Any]:
        """Fire-and-forget mid-motion frame push to background 3DGS refinement queue."""
        req_body: dict[str, Any] = {"scene_id": scene_id, "views": self._encode_views(views_payload)}
        if steps is not None:
            req_body["steps"] = int(steps)
        resp = self.client.post(f"{self.base_url}/gs_stream", json=req_body)
        resp.raise_for_status()
        return resp.json()

    def gs_flush(self, scene_id: str, timeout_s: float = 60.0) -> dict[str, Any]:
        """Wait for background 3DGS optimization to finish for scene_id."""
        resp = self.client.post(
            f"{self.base_url}/gs_flush", json={"scene_id": scene_id, "timeout_s": float(timeout_s)}
        )
        resp.raise_for_status()
        return resp.json()

    def gs_reset(self, scene_id: str) -> None:
        try:
            self.client.post(f"{self.base_url}/gs_reset", json={"scene_id": scene_id})
        except Exception:
            pass

    def gs_save(self, scene_id: str, path: str) -> dict[str, Any]:
        resp = self.client.post(f"{self.base_url}/gs_save", json={"scene_id": scene_id, "path": path})
        resp.raise_for_status()
        return resp.json()

    def gs_load(self, scene_id: str, path: str) -> dict[str, Any]:
        resp = self.client.post(f"{self.base_url}/gs_load", json={"scene_id": scene_id, "path": path})
        resp.raise_for_status()
        return resp.json()
