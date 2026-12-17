"""Feed-forward 3DGS initializer powered by AnySplat with Sim(3) robot-frame alignment."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as SciRot
import torch
import torch.nn.functional as F

SH_C0 = 0.28209479177387814


def _gl_to_cv_c2w(pose_gl: np.ndarray) -> np.ndarray:
    """Convert 4x4 OpenGL camera-to-world to OpenCV camera-to-world."""
    flip = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)
    return np.asarray(pose_gl, dtype=np.float64) @ flip


def _fit_sim3_from_poses(
    any_c2w_cv: np.ndarray,
    gt_c2w_cv: np.ndarray,
    means_any: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Fit Sim(3) (s, R_align, t_align) mapping AnySplat world -> GT robot world.

    AnySplat anchors its predicted world frame to View 0 (e.g. agentview).
    Anchoring R_align and t_align to View 0 guarantees exact pixel-level alignment
    with the primary camera even when close-up wrist views have noisy pose predictions.
    Scale `s` is estimated from multi-view camera baselines and refined using the
    dominant horizontal tabletop plane (z = 0 in robot base frame) when present.
    """
    V = len(any_c2w_cv)
    assert V >= 2, "Need at least 2 views for Sim(3) alignment"

    # 1. Exact SO(3) rotation anchored to View 0 (primary camera)
    R_align = gt_c2w_cv[0, :3, :3] @ any_c2w_cv[0, :3, :3].T
    U, _, Vt = np.linalg.svd(R_align)
    D = np.eye(3, dtype=np.float64)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1.0
    R_align = U @ D @ Vt

    # 2. Initial scale from camera baselines relative to View 0
    c_any = any_c2w_cv[:, :3, 3]  # (V, 3)
    c_gt = gt_c2w_cv[:, :3, 3]    # (V, 3)
    d_any = (c_any[1:] - c_any[0:1]) @ R_align.T  # (V-1, 3)
    d_gt = c_gt[1:] - c_gt[0:1]                   # (V-1, 3)

    ratios = []
    for i in range(len(d_any)):
        na = float(np.linalg.norm(d_any[i]))
        ng = float(np.linalg.norm(d_gt[i]))
        if na > 1e-4 and ng > 1e-2:
            ratios.append(ng / na)
    s_cam = float(np.median(ratios)) if ratios else 1.0

    # 3. Refine metric scale `s` using robot tabletop plane z = 0 if points are available
    s = s_cam
    if means_any is not None and len(means_any) > 500 and c_gt[0, 2] > 0.2:
        pts_rel = (means_any.astype(np.float64) - c_any[0:1]) @ R_align.T  # relative to View 0 in world orientation
        dz = pts_rel[:, 2]
        # Tabletop points are below View 0 camera (dz < -0.1) and roughly in front of robot
        cand = dz < -0.05
        if int(cand.sum()) > 500:
            s_per_pt = -c_gt[0, 2] / dz[cand]
            # Filter to plausible scales around s_cam (within 0.25x .. 4.0x)
            plaus = s_per_pt[(s_per_pt > 0.25 * s_cam) & (s_per_pt < 4.0 * s_cam)]
            if len(plaus) > 200:
                # Tabletop is the dominant flat surface -> histogram mode of implied scale
                hist, edges = np.histogram(plaus, bins=60)
                peak = int(np.argmax(hist))
                lo, hi = edges[peak], edges[peak + 1]
                in_peak = plaus[(plaus >= lo) & (plaus <= hi)]
                if len(in_peak) > 50:
                    s = float(np.median(in_peak))

    t_align = c_gt[0] - s * (R_align @ c_any[0])
    aligned = s * (c_any @ R_align.T) + t_align[None, :]
    rmse = float(np.sqrt(np.mean(np.sum((aligned - c_gt) ** 2, axis=-1))))
    return s, R_align, t_align, rmse


class AnySplatInitializer:
    """Wrapper around AnySplat to produce Sim(3)-aligned initial 3D Gaussians in robot frame."""

    def __init__(
        self,
        model_dir: str | Path = "/pfs/slfan/SIDAZHU/models/AnySplat",
        repo_dir: str | Path = "/pfs/slfan/SIDAZHU/AnySplat",
        device: torch.device | None = None,
        img_h: int = 280,
        img_w: int = 504,
    ):
        self.model_dir = Path(model_dir)
        self.repo_dir = Path(repo_dir)
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.img_h = int(img_h)  # multiple of 14 (20*14=280)
        self.img_w = int(img_w)  # multiple of 14 (36*14=504), ~16:9

        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))

        from src.model.model.anysplat import AnySplat

        t0 = time.monotonic()
        self.model = AnySplat.from_pretrained(str(self.model_dir))
        self.model = self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.load_s = round(time.monotonic() - t0, 2)
        print(
            f"[AnySplat] Loaded from {self.model_dir} in {self.load_s}s on {self.device} "
            f"(res={self.img_w}x{self.img_h})",
            flush=True,
        )

    @torch.no_grad()
    def predict_world_gaussians(
        self,
        views: list[dict[str, Any]],
        max_gaussians: int = 250000,
    ) -> dict[str, Any]:
        """Run single feed-forward pass on multi-view RGB images and align Gaussians to robot world frame.

        Each item in `views` must have:
          - `image`: np.ndarray (H, W, 3) uint8 RGB
          - `pose`: np.ndarray (4, 4) OpenGL camera-to-world matrix
          - optional `robot`: np.ndarray (H, W) bool mask
        """
        t0 = time.monotonic()
        if len(views) < 2:
            raise ValueError("AnySplatInitializer requires at least 2 views for metric Sim(3) alignment")

        imgs = []
        gt_c2w_cv = []
        for v in views:
            rgb = np.asarray(v["image"], dtype=np.uint8)
            t_img = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
            t_img = F.interpolate(
                t_img.unsqueeze(0),
                size=(self.img_h, self.img_w),
                mode="bilinear",
                align_corners=False,
            )[0]
            imgs.append(t_img)
            gt_c2w_cv.append(_gl_to_cv_c2w(v["pose"]))

        batch = torch.stack(imgs, dim=0).unsqueeze(0).to(self.device)  # [1, V, 3, H, W] in [0, 1]
        gt_c2w_cv_arr = np.stack(gt_c2w_cv, axis=0)  # [V, 4, 4]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gaussians, pred_context_pose = self.model.inference(batch)

        any_c2w_cv_arr = pred_context_pose["extrinsic"][0].float().cpu().numpy()  # [V, 4, 4]
        any_K_norm = pred_context_pose["intrinsic"][0].float().cpu().numpy()      # [V, 3, 3] normalized
        means_any = gaussians.means[0].float().cpu().numpy()                      # (N, 3)

        # Frustum-match View 0 focal length if GT intrinsics are provided
        v0 = views[0]
        if "fx" in v0 and "W" in v0 and "H" in v0:
            fx_gt_n = float(v0["fx"]) / float(v0["W"])
            fy_gt_n = float(v0.get("fy", v0["fx"])) / float(v0["H"])
            fx_any_n = float(any_K_norm[0, 0, 0])
            fy_any_n = float(any_K_norm[0, 1, 1])
            rx = np.clip(fx_any_n / max(fx_gt_n, 1e-4), 0.5, 2.0)
            ry = np.clip(fy_any_n / max(fy_gt_n, 1e-4), 0.5, 2.0)
            # Transform means_any into View 0 OpenCV camera space, scale (x, y), transform back
            T0 = any_c2w_cv_arr[0].astype(np.float64)
            T0_inv = np.linalg.inv(T0)
            pts_c0 = (means_any.astype(np.float64) @ T0_inv[:3, :3].T) + T0_inv[:3, 3][None, :]
            pts_c0[:, 0] *= rx
            pts_c0[:, 1] *= ry
            means_any = ((pts_c0 @ T0[:3, :3].T) + T0[:3, 3][None, :]).astype(np.float32)
            # Also adjust camera centers consistently in View 0 camera space
            c_c0 = (any_c2w_cv_arr[:, :3, 3].astype(np.float64) @ T0_inv[:3, :3].T) + T0_inv[:3, 3][None, :]
            c_c0[:, 0] *= rx
            c_c0[:, 1] *= ry
            any_c2w_cv_arr = any_c2w_cv_arr.copy()
            any_c2w_cv_arr[:, :3, 3] = (c_c0 @ T0[:3, :3].T) + T0[:3, 3][None, :]

        s, R_align, t_align, rmse = _fit_sim3_from_poses(any_c2w_cv_arr, gt_c2w_cv_arr, means_any=means_any)

        # Extract remaining raw AnySplat Gaussians (batch index 0)
        scales_any = gaussians.scales[0].float().cpu().numpy()         # (N, 3)
        rots_xyzw = gaussians.rotations[0].float().cpu().numpy()       # (N, 4) xyzw
        f_dc = gaussians.harmonics[0, :, :, 0].float().cpu().numpy()   # (N, 3)
        opacities = gaussians.opacities[0].float().cpu().numpy()       # (N,)

        # Transform means, scales, rotations to robot world frame
        means_w = (s * (means_any @ R_align.T) + t_align[None, :]).astype(np.float32)
        scales_w = np.clip(s * scales_any, 0.0004, 0.020).astype(np.float32)

        # Normalize xyzw quaternions, rotate by R_align, convert to wxyz for diff_gaussian_rasterization
        q_norm = np.linalg.norm(rots_xyzw, axis=-1, keepdims=True)
        rots_xyzw = np.where(q_norm > 1e-6, rots_xyzw / np.maximum(q_norm, 1e-6), np.array([0, 0, 0, 1], dtype=np.float32))
        R_gs_any = SciRot.from_quat(rots_xyzw).as_matrix()  # (N, 3, 3)
        R_gs_w = np.einsum("ij,njk->nik", R_align, R_gs_any)
        q_w_xyzw = SciRot.from_matrix(R_gs_w).as_quat()     # (N, 4) xyzw
        quats_wxyz = np.stack([q_w_xyzw[:, 3], q_w_xyzw[:, 0], q_w_xyzw[:, 1], q_w_xyzw[:, 2]], axis=-1).astype(np.float32)

        rgb_w = np.clip(f_dc * SH_C0 + 0.5, 0.01, 0.99).astype(np.float32)
        op_w = np.clip(opacities, 0.01, 0.99).astype(np.float32)

        # Filter finite, non-transparent, reasonable-bounds Gaussians
        valid = (
            np.isfinite(means_w).all(axis=-1)
            & np.isfinite(scales_w).all(axis=-1)
            & np.isfinite(rgb_w).all(axis=-1)
            & (op_w > 0.03)
            & (np.linalg.norm(means_w, axis=-1) < 5.0)
            & (means_w[:, 2] > -0.5)
            & (means_w[:, 2] < 2.0)
        )
        means_w = means_w[valid]
        scales_w = scales_w[valid]
        quats_wxyz = quats_wxyz[valid]
        rgb_w = rgb_w[valid]
        op_w = op_w[valid]

        # Cap count by keeping highest-opacity Gaussians if above max_gaussians
        if len(means_w) > max_gaussians:
            top_idx = np.argpartition(op_w, -max_gaussians)[-max_gaussians:]
            means_w = means_w[top_idx]
            scales_w = scales_w[top_idx]
            quats_wxyz = quats_wxyz[top_idx]
            rgb_w = rgb_w[top_idx]
            op_w = op_w[top_idx]

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return {
            "means3D": means_w,
            "scales": scales_w,
            "quats_wxyz": quats_wxyz,
            "rgb": rgb_w,
            "opacities": op_w,
            "sim3_scale": round(float(s), 5),
            "sim3_rmse_m": round(float(rmse), 5),
            "num_views": len(views),
            "num_gaussians": int(len(means_w)),
            "elapsed_ms": elapsed_ms,
        }
