"""Geo3D HTTP server for MiniRUA: RGB-only metric depth & surface normal estimation (Stage 1)
and incremental 3DGS scene memory (Stage 2) powered by VGGT-1B.
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any
import zlib

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

from gs_memory import OnlineGaussianScene, look_at_gl_pose


def _b64_to_rgb(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _arr_to_zb64(arr: np.ndarray) -> str:
    raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    return base64.b64encode(zlib.compress(raw, level=1)).decode("ascii")


def _compute_world_normals(
    depth: np.ndarray,
    pose_c2w_gl: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    """Compute unit surface normals in world/arm frame from a metric depth map."""
    H, W = depth.shape
    # Smooth depth slightly before finite differences to suppress pixel discretization noise
    d_smooth = cv2.GaussianBlur(depth.astype(np.float32), (5, 5), 1.0)
    u = np.arange(W, dtype=np.float32)[None, :]
    v = np.arange(H, dtype=np.float32)[:, None]

    # OpenGL camera coordinates: x right, y up, -z forward
    x_cam = (u - cx) / fx * d_smooth
    y_cam = -(v - cy) / fy * d_smooth
    z_cam = -d_smooth
    pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)  # (H, W, 3)

    R = pose_c2w_gl[:3, :3].astype(np.float32)
    t = pose_c2w_gl[:3, 3].astype(np.float32)
    pts_world = pts_cam @ R.T + t

    # Central differences
    dx = np.zeros_like(pts_world)
    dy = np.zeros_like(pts_world)
    dx[:, 1:-1, :] = pts_world[:, 2:, :] - pts_world[:, :-2, :]
    dy[1:-1, :, :] = pts_world[2:, :, :] - pts_world[:-2, :, :]

    # Screen-space right (dx) x down (dy): in OpenGL camera, cross(right, down) points -z (into scene),
    # so cross(dy, dx) points toward camera (+z_cam / upward on tabletop)
    normals = np.cross(dy, dx)
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / np.maximum(norm, 1e-8)

    # Ensure normal faces toward the camera center
    view_dir = t[None, None, :] - pts_world
    dot = np.sum(normals * view_dir, axis=-1, keepdims=True)
    normals = np.where(dot < 0, -normals, normals)
    normals[d_smooth <= 0.02] = 0.0
    return normals.astype(np.float32)


def _ray_plane_z0(
    pose: np.ndarray, fx: float, fy: float, cx: float, cy: float, H: int, W: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.arange(W, dtype=np.float32)[None, :]
    v = np.arange(H, dtype=np.float32)[:, None]
    xc = (u - cx) / fx
    yc = -(v - cy) / fy
    zc = -np.ones_like(xc)
    R = pose[:3, :3].astype(np.float32)
    t = pose[:3, 3].astype(np.float32)
    dx_w = R[0, 0] * xc + R[0, 1] * yc + R[0, 2] * zc
    dy_w = R[1, 0] * xc + R[1, 1] * yc + R[1, 2] * zc
    dz_w = R[2, 0] * xc + R[2, 1] * yc + R[2, 2] * zc
    d = np.where(dz_w < -0.05, -t[2] / np.minimum(dz_w, -0.05), np.nan)
    return d, t[0] + d * dx_w, t[1] + d * dy_w


def _ransac_table_align(pr_d: np.ndarray, normals: np.ndarray, pose: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Align predicted depth to metric scale+shift using flat tabletop pixels (z=0) via RANSAC."""
    H, W = pr_d.shape
    d_z0, xw, yw = _ray_plane_z0(pose, fx, fy, cx, cy, H, W)
    ws = (xw >= 0.15) & (xw <= 0.85) & (yw >= -0.45) & (yw <= 0.45)
    mask = ws & (np.abs(normals[..., 2]) > 0.40) & np.isfinite(d_z0) & (d_z0 > 0.10) & (d_z0 < 1.8) & (pr_d > 0.05)
    n_pts = int(mask.sum())
    if n_pts < 100:
        return pr_d
    # Subsample up to 4000 points for fast RANSAC
    ys, xs = np.where(mask)
    step = max(1, len(ys) // 4000)
    x = pr_d[ys[::step], xs[::step]].astype(np.float64)
    y = d_z0[ys[::step], xs[::step]].astype(np.float64)

    # If depth range is narrow (e.g. wrist looking straight down), 2-param fit is ill-conditioned: use scale-only!
    if float(np.std(x)) < 0.08:
        s = float(np.median(y / np.maximum(x, 1e-4)))
        if 0.2 <= s <= 3.5:
            return np.clip(s * pr_d.astype(np.float64), 0.02, 5.0).astype(np.float32)
        return pr_d

    rng = np.random.default_rng(0)
    best_inliers = None
    best_cnt = 0
    for _ in range(80):
        idx = rng.choice(len(x), size=2, replace=False)
        x1, x2 = x[idx[0]], x[idx[1]]
        if abs(x2 - x1) < 0.05:
            continue
        a = (y[idx[1]] - y[idx[0]]) / (x2 - x1)
        if not (0.5 <= a <= 2.2):
            continue
        b = y[idx[0]] - a * x1
        if abs(b) > 0.4:
            continue
        inliers = np.abs(a * x + b - y) < 0.025  # 2.5 cm tolerance
        cnt = int(inliers.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inliers = inliers

    if best_inliers is not None and best_cnt >= 50:
        a, b = np.polyfit(x[best_inliers], y[best_inliers], 1)
        if 0.5 <= a <= 2.2 and abs(b) <= 0.4:
            return np.clip(a * pr_d.astype(np.float64) + b, 0.02, 5.0).astype(np.float32)
    s = float(np.median(y / np.maximum(x, 1e-4)))
    return np.clip(s * pr_d.astype(np.float64), 0.02, 5.0).astype(np.float32)


class Geo3DEngine:
    def __init__(self, checkpoint: Path, img_size: int = 392):
        self.checkpoint = checkpoint
        self.img_size = img_size
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()
        self.gs_scenes: dict[str, OnlineGaussianScene] = {}
        t0 = time.monotonic()
        self.model = VGGT()
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model = self.model.to(self.device).eval()
        self.model.aggregator.to(dtype=torch.bfloat16)
        # Warmup
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = self.model(torch.zeros(1, 2, 3, img_size, img_size, device=self.device))
        self.load_s = round(time.monotonic() - t0, 2)
        self.default_gs_steps = int(os.environ.get("RUA_GS_STEPS", "240"))
        self.init_gs_steps = int(os.environ.get("RUA_GS_INIT_STEPS", "24"))
        self.async_gs = os.environ.get("RUA_GS_ASYNC", "1") != "0"
        self.continuous_gs = os.environ.get("RUA_GS_CONTINUOUS", "1") == "1"
        self.continuous_max_steps = int(os.environ.get("RUA_GS_CONTINUOUS_MAX_STEPS", "6000"))
        self._active_scene_id: str | None = None
        self.multiview_vggt = os.environ.get("RUA_VGGT_MULTIVIEW", "1") == "1"
        self.max_vggt_refs = int(os.environ.get("RUA_VGGT_MAX_REFS", "4"))
        self.vggt_ref_views: dict[str, list[dict]] = {}
        self.gs_init_mode = os.environ.get("RUA_GS_INIT_MODE", "vggt").strip().lower()
        self.gs_min_views = int(os.environ.get("RUA_GS_MIN_VIEWS", "0"))
        self._pending_gs_views: dict[str, list[dict]] = {}
        self.anysplat_joint_reinit = os.environ.get("RUA_ANYSPLAT_JOINT_REINIT", "1") == "1"
        self.anysplat_max_views = int(os.environ.get("RUA_ANYSPLAT_MAX_VIEWS", "12"))
        self._anysplat_views: dict[str, list[dict]] = {}
        self.anysplat: Any = None
        if self.gs_init_mode == "anysplat":
            from anysplat_init import AnySplatInitializer
            anysplat_dir = os.environ.get("RUA_ANYSPLAT_DIR", "/pfs/slfan/SIDAZHU/models/AnySplat")
            self.anysplat = AnySplatInitializer(model_dir=anysplat_dir, device=self.device)
        self._stream_lock = threading.Lock()
        self._stream_queue: deque[tuple[str, list[dict], int]] = deque(maxlen=4)
        self._stop_event = threading.Event()
        self._bg_thread = threading.Thread(target=self._bg_worker_loop, daemon=True)
        self._bg_thread.start()
        print(
            f"[Geo3D] VGGT-1B ready in {self.load_s}s on {self.device} "
            f"(gs_init={self.gs_init_mode}, gs_min_views={self.gs_min_views}, gs_steps={self.default_gs_steps}, "
            f"init_steps={self.init_gs_steps}, async={self.async_gs}, continuous={self.continuous_gs}, "
            f"multiview_vggt={self.multiview_vggt})",
            flush=True,
        )

    def _predict_depth_for_scene(self, scene_id: str, views: list[dict], multiview: bool | None = None) -> dict:
        use_mv = self.multiview_vggt if multiview is None else bool(multiview)
        if not use_mv:
            return self.predict_depth(views)

        with self.lock:
            refs = list(self.vggt_ref_views.get(scene_id, []))

        joint_views = []
        for idx, rv in enumerate(refs):
            rv_copy = dict(rv)
            rv_copy["name"] = f"__ref_{idx}"
            joint_views.append(rv_copy)
        joint_views.extend(views)

        pred = self.predict_depth(joint_views)
        # Strip internal ref keys before returning to caller
        pred["views"] = {k: v for k, v in pred["views"].items() if not k.startswith("__ref_")}

        # Update diverse reference buffer (keep initial agentview + diverse wrist poses > 5 cm apart)
        with self.lock:
            cur_refs = self.vggt_ref_views.setdefault(scene_id, [])
            for v in views:
                pos = np.asarray(v["pose"], dtype=np.float64)[:3, 3]
                if not cur_refs:
                    cur_refs.append(dict(v))
                else:
                    dists = [float(np.linalg.norm(pos - np.asarray(r["pose"], dtype=np.float64)[:3, 3])) for r in cur_refs]
                    if min(dists) > 0.05:
                        cur_refs.append(dict(v))
                        if len(cur_refs) > self.max_vggt_refs:
                            # Keep first anchor view + most recent diverse views
                            cur_refs[:] = [cur_refs[0]] + cur_refs[-(self.max_vggt_refs - 1) :]
        return pred

    def _prepare_gs_inputs(self, views: list[dict], pred: dict) -> list[dict]:
        gs_inputs = []
        for v in views:
            name = v["name"]
            rgb = _b64_to_rgb(v["image_b64"])
            H, W = rgb.shape[:2]
            pr_depth = np.frombuffer(zlib.decompress(base64.b64decode(pred["views"][name]["depth_b64"])), dtype=np.float32).reshape(H, W)
            pr_normal = np.frombuffer(zlib.decompress(base64.b64decode(pred["views"][name]["normal_b64"])), dtype=np.float32).reshape(H, W, 3)
            robot_mask = np.zeros((H, W), dtype=bool)
            if v.get("robot_b64"):
                raw_r = zlib.decompress(base64.b64decode(v["robot_b64"]))
                robot_mask = np.frombuffer(raw_r, dtype=np.uint8).reshape(H, W) > 0
            pose = np.asarray(v["pose"], dtype=np.float64)
            fx = float(v.get("fx", v["focal"]))
            fy = float(v.get("fy", v["focal"]))
            cx = float(v.get("cx", (W - 1) / 2.0))
            cy = float(v.get("cy", (H - 1) / 2.0))
            gs_inputs.append({
                "name": name, "image": rgb, "depth": pr_depth, "normal": pr_normal, "robot": robot_mask,
                "pose": pose, "fx": fx, "fy": fy, "cx": cx, "cy": cy, "H": H, "W": W,
            })
        return gs_inputs

    def _bg_worker_loop(self) -> None:
        while not self._stop_event.is_set():
            # 1. Process queued mid-motion streamed frames first
            stream_item = None
            with self._stream_lock:
                if self._stream_queue:
                    stream_item = self._stream_queue.popleft()
            if stream_item is not None:
                scene_id, views, steps = stream_item
                try:
                    pred = self._predict_depth_for_scene(scene_id, views)
                    gs_inputs = self._prepare_gs_inputs(views, pred)
                    with self.lock:
                        scene = self.gs_scenes.get(scene_id)
                        if scene is None:
                            scene = OnlineGaussianScene(self.device)
                            self.gs_scenes[scene_id] = scene
                        scene.ingest_views(gs_inputs, init_steps=16, target_steps=steps)
                except Exception as exc:
                    print(f"[Geo3D] bg stream error ({scene_id}): {exc}", flush=True)
                continue

            # 2. Refine any scene with pending optimization steps in short 20-step chunks
            did_work = False
            with self.lock:
                scene_ids = list(self.gs_scenes.keys())
            for sid in scene_ids:
                with self.lock:
                    scene = self.gs_scenes.get(sid)
                    if scene is not None and scene.pending_opt_steps > 0:
                        chunk = min(20, scene.pending_opt_steps)
                        try:
                            scene.optimize_chunk(chunk)
                        except Exception as exc:
                            print(f"[Geo3D] bg opt error ({sid}): {exc}", flush=True)
                            scene.pending_opt_steps = 0
                        did_work = True
                        break

            # 3. Continuous non-sleeping refinement on the active scene when idle
            if not did_work and self.continuous_gs and self._active_scene_id is not None:
                with self.lock:
                    scene = self.gs_scenes.get(self._active_scene_id)
                    if (
                        scene is not None
                        and scene.means3D is not None
                        and scene.keyframes
                        and scene.total_opt_steps < self.continuous_max_steps
                    ):
                        try:
                            scene.optimize_chunk(20)
                        except Exception as exc:
                            print(f"[Geo3D] bg continuous opt error ({self._active_scene_id}): {exc}", flush=True)
                            self._active_scene_id = None
                        did_work = True

            if not did_work:
                time.sleep(0.02)

    def predict_depth(self, views: list[dict]) -> dict:
        t0 = time.monotonic()
        S = len(views)
        if S == 0:
            raise ValueError("views must be non-empty")

        imgs_t = []
        orig_shapes = []
        gt_centers = []
        for v in views:
            rgb = _b64_to_rgb(v["image_b64"])
            H, W = rgb.shape[:2]
            orig_shapes.append((H, W))
            gt_pose = np.asarray(v["pose"], dtype=np.float64)
            gt_centers.append(gt_pose[:3, 3])
            t_img = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
            t_img = F.interpolate(
                t_img.unsqueeze(0), size=(self.img_size, self.img_size), mode="bilinear", align_corners=False
            )[0]
            imgs_t.append(t_img)

        batch = torch.stack(imgs_t, dim=0).unsqueeze(0).to(self.device)  # [1, S, 3, H', W']
        with self.lock, torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.model(batch)
            depth_pred = out["depth"][0, :, :, :, 0].float()  # [S, H', W']
            conf_pred = out["depth_conf"][0].float()  # [S, H', W']
            extri, _ = pose_encoding_to_extri_intri(
                out["pose_enc"], image_size_hw=(self.img_size, self.img_size), build_intrinsics=False
            )
            extri_np = extri[0].float().cpu().numpy()  # [S, 3, 4] world-to-cam

        # Compute metric scale from known multi-camera baseline when S >= 2
        scale = 1.0
        if S >= 2:
            pred_centers = [-extri_np[i, :3, :3].T @ extri_np[i, :3, 3] for i in range(S)]
            gt_dists, pred_dists = [], []
            for i in range(S):
                for j in range(i + 1, S):
                    dg = float(np.linalg.norm(gt_centers[i] - gt_centers[j]))
                    dp = float(np.linalg.norm(pred_centers[i] - pred_centers[j]))
                    if dg > 0.05 and dp > 1e-4:
                        gt_dists.append(dg)
                        pred_dists.append(dp)
            if gt_dists:
                scale = float(np.median(np.array(gt_dists) / np.array(pred_dists)))

        # Optional per-view anchor depth (e.g. known hand/robot points) can further refine scale
        results_raw = []
        for i, v in enumerate(views):
            H, W = orig_shapes[i]
            d_i = F.interpolate(
                depth_pred[i : i + 1].unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False
            )[0, 0].cpu().numpy()
            c_i = F.interpolate(
                conf_pred[i : i + 1].unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False
            )[0, 0].cpu().numpy()

            d_metric = np.clip(d_i * scale, 0.02, 8.0).astype(np.float32)
            pose = np.asarray(v["pose"], dtype=np.float64)
            fx = float(v.get("fx", v["focal"]))
            fy = float(v.get("fy", v["focal"]))
            cx = float(v.get("cx", (W - 1) / 2.0))
            cy = float(v.get("cy", (H - 1) / 2.0))
            normals = _compute_world_normals(d_metric, pose, fx, fy, cx, cy)
            if v.get("table_align", True):
                d_metric = _ransac_table_align(d_metric, normals, pose, fx, fy, cx, cy)
                normals = _compute_world_normals(d_metric, pose, fx, fy, cx, cy)

            results_raw.append({
                "name": v["name"],
                "depth": d_metric,
                "conf": c_i,
                "normal": normals,
                "pose": pose,
                "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                "H": H, "W": W,
            })

        results = {}
        for r in results_raw:
            results[r["name"]] = {
                "depth_b64": _arr_to_zb64(r["depth"]),
                "conf_b64": _arr_to_zb64(r["conf"]),
                "normal_b64": _arr_to_zb64(r["normal"]),
                "height": r["H"],
                "width": r["W"],
            }

        return {
            "ok": True,
            "scale": scale,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "views": results,
        }

    def _ingest_scene_locked(
        self,
        scene_id: str,
        scene: OnlineGaussianScene,
        gs_inputs: list[dict],
        *,
        use_async: bool,
        target_steps: int,
    ) -> dict:
        """Internal helper (caller holds self.lock): initialize/update OnlineGaussianScene."""
        anysplat_meta = None
        skip_bp = False
        if self.gs_init_mode == "anysplat" and self.anysplat is not None:
            buf = self._anysplat_views.setdefault(scene_id, [])
            added_new = False
            for item in gs_inputs:
                pos = np.asarray(item["pose"], dtype=np.float64)[:3, 3]
                view_rec = {
                    "image": item["image"],
                    "pose": item["pose"],
                    "robot": item["robot"],
                    "fx": item["fx"],
                    "fy": item["fy"],
                    "W": item["W"],
                    "H": item["H"],
                }
                if not buf:
                    buf.append(view_rec)
                    added_new = True
                else:
                    dists = [float(np.linalg.norm(pos - np.asarray(b["pose"], dtype=np.float64)[:3, 3])) for b in buf]
                    if min(dists) > 0.04 and len(buf) < self.anysplat_max_views:
                        buf.append(view_rec)
                        added_new = True

            need_ff_init = (scene.means3D is None and len(buf) >= 2) or (
                self.anysplat_joint_reinit and added_new and len(buf) >= 2 and len(buf) <= self.anysplat_max_views
            )
            if need_ff_init:
                ff = self.anysplat.predict_world_gaussians(buf, max_gaussians=scene.max_gaussians)
                scene.set_gaussians_from_feedforward(
                    ff["means3D"], ff["scales"], ff["quats_wxyz"], ff["rgb"], ff["opacities"]
                )
                anysplat_meta = {
                    "num_views": ff["num_views"],
                    "num_gaussians": ff["num_gaussians"],
                    "sim3_scale": ff["sim3_scale"],
                    "sim3_rmse_m": ff["sim3_rmse_m"],
                    "elapsed_ms": ff["elapsed_ms"],
                }
            skip_bp = scene.means3D is not None

        if use_async:
            init_s = min(self.init_gs_steps, target_steps)
            stats = scene.ingest_views(
                gs_inputs,
                init_steps=init_s,
                target_steps=target_steps,
                skip_backproject_append=skip_bp,
            )
        else:
            stats = scene.update(
                gs_inputs,
                steps=target_steps,
                skip_backproject_append=skip_bp,
            )
        if anysplat_meta is not None:
            stats["anysplat"] = anysplat_meta
        return stats

    def gs_update(
        self,
        scene_id: str,
        views: list[dict],
        steps: int | None = None,
        use_gs_depth: bool = True,
        async_opt: bool | None = None,
        multiview: bool | None = None,
    ) -> dict:
        target_steps = self.default_gs_steps if steps is None else int(steps)
        use_async = self.async_gs if async_opt is None else bool(async_opt)
        pred = self._predict_depth_for_scene(scene_id, views, multiview=multiview)
        gs_inputs = self._prepare_gs_inputs(views, pred)

        with self.lock:
            self._active_scene_id = scene_id
            scene = self.gs_scenes.get(scene_id)
            if scene is None:
                scene = OnlineGaussianScene(self.device)
                self.gs_scenes[scene_id] = scene

            # Deferred 3DGS cold-start: use fast VGGT depth+normals on early rounds until enough diverse views arrive
            if scene.means3D is None and self.gs_min_views > 0:
                pending = self._pending_gs_views.setdefault(scene_id, [])
                for item in gs_inputs:
                    pos = np.asarray(item["pose"], dtype=np.float64)[:3, 3]
                    if not pending:
                        pending.append(item)
                    else:
                        dists = [float(np.linalg.norm(pos - np.asarray(p["pose"], dtype=np.float64)[:3, 3])) for p in pending]
                        if min(dists) > 0.04:
                            pending.append(item)
                if len(pending) < self.gs_min_views:
                    pred["gs"] = {
                        "deferred": True,
                        "buffered_views": len(pending),
                        "min_views": self.gs_min_views,
                        "num_gaussians": 0,
                        "num_keyframes": 0,
                        "psnr": 0.0,
                        "elapsed_ms": 0.0,
                    }
                    return pred
                gs_inputs_batch = self._pending_gs_views.pop(scene_id)
            else:
                gs_inputs_batch = gs_inputs

            stats = self._ingest_scene_locked(
                scene_id,
                scene,
                gs_inputs_batch,
                use_async=use_async,
                target_steps=target_steps,
            )

            if use_gs_depth:
                for item in gs_inputs:
                    name = item["name"]
                    _, gs_d = scene.render_view(
                        item["pose"], item["fx"], item["fy"], item["cx"], item["cy"], item["W"], item["H"]
                    )
                    # Blend: use 3DGS depth where rendered coverage is valid (> 0.05m), fallback to VGGT
                    merged_d = np.where(gs_d > 0.05, gs_d, item["depth"]).astype(np.float32)
                    normals = _compute_world_normals(
                        merged_d, item["pose"], item["fx"], item["fy"], item["cx"], item["cy"]
                    )
                    pred["views"][name]["depth_b64"] = _arr_to_zb64(merged_d)
                    pred["views"][name]["normal_b64"] = _arr_to_zb64(normals)

        pred["gs"] = stats
        return pred

    def gs_stream(self, scene_id: str, views: list[dict], steps: int | None = None) -> dict:
        """Non-blocking fire-and-forget frame ingestion for mid-motion camera streaming."""
        target_steps = self.default_gs_steps if steps is None else int(steps)
        with self._stream_lock:
            self._stream_queue.append((scene_id, views, target_steps))
            qlen = len(self._stream_queue)
        return {"ok": True, "queued": True, "queue_len": qlen}

    def gs_flush(self, scene_id: str, timeout_s: float = 60.0) -> dict:
        """Wait until background optimization and queued stream frames for scene_id complete."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._stream_lock:
                has_q = any(s == scene_id for s, _, _ in self._stream_queue)
            with self.lock:
                scene = self.gs_scenes.get(scene_id)
                pending = scene.pending_opt_steps if scene is not None else 0
                num_gs = int(scene.means3D.shape[0]) if (scene is not None and scene.means3D is not None) else 0
                psnr = round(scene.last_psnr, 2) if scene is not None else 0.0
                total_steps = scene.total_opt_steps if scene is not None else 0
            if not has_q and pending == 0:
                return {"ok": True, "num_gaussians": num_gs, "psnr": psnr, "total_opt_steps": total_steps}
            time.sleep(0.05)
        return {"ok": False, "error": "flush timeout"}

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
    ) -> dict:
        with self.lock:
            self._active_scene_id = scene_id
            scene = self.gs_scenes.get(scene_id)
            if (scene is None or scene.means3D is None) and self._pending_gs_views.get(scene_id):
                if scene is None:
                    scene = OnlineGaussianScene(self.device)
                    self.gs_scenes[scene_id] = scene
                pending = self._pending_gs_views.pop(scene_id)
                self._ingest_scene_locked(
                    scene_id,
                    scene,
                    pending,
                    use_async=False,
                    target_steps=min(self.init_gs_steps, self.default_gs_steps),
                )
            if scene is None or scene.means3D is None:
                raise ValueError(f"3DGS scene {scene_id!r} not initialized")
            if pose is not None:
                pose_arr = np.asarray(pose, dtype=np.float32)
            elif pos is not None and look_at is not None:
                pose_arr = look_at_gl_pose(np.asarray(pos, dtype=np.float32), np.asarray(look_at, dtype=np.float32))
            else:
                raise ValueError("Provide either pose or (pos and look_at)")
            cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
            rgb, depth = scene.render_view(pose_arr, focal, focal, cx, cy, width, height)
            normals = _compute_world_normals(depth, pose_arr, focal, focal, cx, cy)

        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        return {
            "ok": True,
            "rgb_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
            "depth_b64": _arr_to_zb64(depth),
            "normal_b64": _arr_to_zb64(normals),
            "width": width,
            "height": height,
            "num_gaussians": int(scene.means3D.shape[0]),
            "num_keyframes": len(scene.keyframes),
            "psnr": round(scene.last_psnr, 2),
        }

    def viewer_state(self) -> dict:
        with self.lock:
            ids = list(self.gs_scenes.keys())
            active = self._active_scene_id if self._active_scene_id in self.gs_scenes else (ids[-1] if ids else None)
            info = {}
            if active is not None:
                sc = self.gs_scenes[active]
                info = {
                    "num_gaussians": int(sc.means3D.shape[0]) if sc.means3D is not None else 0,
                    "num_keyframes": len(sc.keyframes),
                    "total_opt_steps": int(sc.total_opt_steps),
                    "pending_opt_steps": int(sc.pending_opt_steps),
                    "update_count": int(sc.update_count),
                    "psnr": round(float(sc.last_psnr), 2),
                }
        return {"ok": True, "scene_ids": ids, "active_scene_id": active, "active": info}

    def viewer_render(
        self,
        *,
        scene_id: str | None = None,
        pos: list[float],
        look_at: list[float],
        focal: float = 480.0,
        width: int = 640,
        height: int = 480,
        mode: str = "rgb",
    ) -> dict:
        with self.lock:
            sid = scene_id if (scene_id and scene_id in self.gs_scenes) else self._active_scene_id
            if sid is None or sid not in self.gs_scenes:
                if self.gs_scenes:
                    sid = list(self.gs_scenes.keys())[-1]
                else:
                    return {"ok": False, "error": "no active 3DGS scene yet"}
            sc = self.gs_scenes[sid]
            if sc.means3D is None:
                return {"ok": False, "error": "scene empty"}
            pose_arr = look_at_gl_pose(np.asarray(pos, dtype=np.float32), np.asarray(look_at, dtype=np.float32))
            cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
            rgb, depth = sc.render_view(pose_arr, focal, focal, cx, cy, width, height)
            meta = {
                "scene_id": sid,
                "num_gaussians": int(sc.means3D.shape[0]),
                "num_keyframes": len(sc.keyframes),
                "total_opt_steps": int(sc.total_opt_steps),
                "pending_opt_steps": int(sc.pending_opt_steps),
                "update_count": int(sc.update_count),
                "psnr": round(float(sc.last_psnr), 2),
            }

        if mode == "depth":
            d_valid = depth > 0.05
            if np.any(d_valid):
                d_lo = float(np.percentile(depth[d_valid], 2))
                d_hi = float(np.percentile(depth[d_valid], 98))
                norm = np.clip((depth - d_lo) / max(d_hi - d_lo, 1e-4), 0.0, 1.0)
                gray = ((1.0 - norm) * 255.0).astype(np.uint8)
                vis_bgr = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
                vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
                vis_rgb[~d_valid] = 0
            else:
                vis_rgb = np.zeros_like(rgb)
            img_out = vis_rgb
        else:
            img_out = rgb

        buf = io.BytesIO()
        Image.fromarray(img_out).save(buf, format="JPEG", quality=85)
        return {"ok": True, "image_b64": base64.b64encode(buf.getvalue()).decode("ascii"), **meta}

    def gs_reset(self, scene_id: str) -> dict:
        with self.lock:
            existed = self.gs_scenes.pop(scene_id, None) is not None
            self.vggt_ref_views.pop(scene_id, None)
            self._anysplat_views.pop(scene_id, None)
            self._pending_gs_views.pop(scene_id, None)
            if self._active_scene_id == scene_id:
                self._active_scene_id = None
        return {"ok": True, "removed": existed}

    def gs_save(self, scene_id: str, path: str) -> dict:
        with self.lock:
            self._active_scene_id = scene_id
            scene = self.gs_scenes.get(scene_id)
            if scene is None:
                raise ValueError(f"3DGS scene {scene_id!r} not initialized")
            return scene.save_snapshot(path)

    def gs_load(self, scene_id: str, path: str) -> dict:
        with self.lock:
            self._active_scene_id = scene_id
            scene = self.gs_scenes.get(scene_id)
            if scene is None:
                scene = OnlineGaussianScene(self.device)
                self.gs_scenes[scene_id] = scene
            return scene.load_snapshot(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=18310)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--checkpoint", type=Path, default=Path("/pfs/slfan/SIDAZHU/models/VGGT-1B/model.pt"))
    ap.add_argument("--img-size", type=int, default=392)
    ap.add_argument("--pid-file", type=Path, default=None)
    ap.add_argument("--viewer", action="store_true", help="Enable interactive Web 3DGS viewer at /viewer")
    args = ap.parse_args()
    viewer_enabled = bool(args.viewer) or (os.environ.get("RUA_GS_VIEWER", "0") == "1")
    viewer_html_path = Path(__file__).with_name("gs_viewer.html")

    engine = Geo3DEngine(args.checkpoint, img_size=args.img_size)
    if args.pid_file is not None:
        args.pid_file.parent.mkdir(parents=True, exist_ok=True)
        args.pid_file.write_text(str(os.getpid()) + "\n")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"ok": True, "model": "VGGT-1B", "load_s": engine.load_s, "viewer": viewer_enabled})
            elif self.path in ("/viewer", "/viewer/") and viewer_enabled:
                raw = viewer_html_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/viewer/state" and viewer_enabled:
                self.reply(200, engine.viewer_state())
            else:
                self.reply(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/predict_depth":
                    res = engine.predict_depth(body["views"])
                    self.reply(200, res)
                elif self.path == "/gs_update":
                    raw_steps = body.get("steps")
                    raw_async = body.get("async_opt")
                    res = engine.gs_update(
                        body["scene_id"],
                        body["views"],
                        steps=None if raw_steps is None else int(raw_steps),
                        use_gs_depth=bool(body.get("use_gs_depth", True)),
                        async_opt=None if raw_async is None else bool(raw_async),
                    )
                    self.reply(200, res)
                elif self.path == "/gs_stream":
                    raw_steps = body.get("steps")
                    res = engine.gs_stream(
                        body["scene_id"],
                        body["views"],
                        steps=None if raw_steps is None else int(raw_steps),
                    )
                    self.reply(200, res)
                elif self.path == "/gs_flush":
                    res = engine.gs_flush(
                        body["scene_id"],
                        timeout_s=float(body.get("timeout_s", 60.0)),
                    )
                    self.reply(200, res)
                elif self.path == "/gs_render":
                    res = engine.gs_render(
                        body["scene_id"],
                        pos=body.get("pos"),
                        look_at=body.get("look_at"),
                        pose=body.get("pose"),
                        focal=float(body.get("focal", 480.0)),
                        width=int(body.get("width", 512)),
                        height=int(body.get("height", 512)),
                    )
                    self.reply(200, res)
                elif self.path == "/viewer/render" and viewer_enabled:
                    res = engine.viewer_render(
                        scene_id=body.get("scene_id"),
                        pos=body.get("pos", [0.58, 0.20, 0.55]),
                        look_at=body.get("look_at", [0.58, 0.20, 0.03]),
                        focal=float(body.get("focal", 480.0)),
                        width=int(body.get("width", 640)),
                        height=int(body.get("height", 480)),
                        mode=str(body.get("mode", "rgb")),
                    )
                    self.reply(200, res)
                elif self.path == "/gs_reset":
                    res = engine.gs_reset(body["scene_id"])
                    self.reply(200, res)
                elif self.path == "/gs_save":
                    res = engine.gs_save(body["scene_id"], body["path"])
                    self.reply(200, res)
                elif self.path == "/gs_load":
                    res = engine.gs_load(body["scene_id"], body["path"])
                    self.reply(200, res)
                else:
                    self.reply(404, {"ok": False, "error": f"unknown path {self.path}"})
            except Exception as exc:
                self.reply(500, {"ok": False, "error": str(exc)})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)

    def _stop(signum, _frame):
        print(f"[Geo3D] signal {signum}: shutting down", flush=True)
        engine._stop_event.set()
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    print(f"[Geo3D] listening on http://{args.host}:{args.port}", flush=True)
    if viewer_enabled:
        print(f"[Geo3D] Interactive 3DGS Viewer: http://{args.host}:{args.port}/viewer", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
