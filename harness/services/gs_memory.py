"""Online Incremental 3D Gaussian Splatting (3DGS) Scene Memory for MiniRUA (Stage 2)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import time
from typing import Any

from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
import numpy as np
import torch
import torch.nn.functional as F


def _logit(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    x = x.clamp(eps, 1.0 - eps)
    return torch.log(x / (1.0 - x))


def _normals_to_quats(normals: np.ndarray) -> np.ndarray:
    """Convert (N, 3) unit world normals to (N, 4) [qw, qx, qy, qz] aligning local +z with normal."""
    n = np.asarray(normals, dtype=np.float32)
    n_len = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(n_len > 1e-5, n / np.maximum(n_len, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))

    # Pick reference vector not parallel to n
    ref = np.zeros_like(n)
    use_x = np.abs(n[:, 0]) < 0.9
    ref[use_x, 0] = 1.0
    ref[~use_x, 1] = 1.0

    t1 = np.cross(ref, n)
    t1 = t1 / np.maximum(np.linalg.norm(t1, axis=-1, keepdims=True), 1e-6)
    t2 = np.cross(n, t1)

    # Rotation matrix R = [t1, t2, n] (columns)
    m00, m01, m02 = t1[:, 0], t2[:, 0], n[:, 0]
    m10, m11, m12 = t1[:, 1], t2[:, 1], n[:, 1]
    m20, m21, m22 = t1[:, 2], t2[:, 2], n[:, 2]

    qw = np.sqrt(np.maximum(1.0 + m00 + m11 + m22, 1e-6)) * 0.5
    qx = (m21 - m12) / (4.0 * qw)
    qy = (m02 - m20) / (4.0 * qw)
    qz = (m10 - m01) / (4.0 * qw)
    q = np.stack([qw, qx, qy, qz], axis=-1).astype(np.float32)
    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-6)
    return q


def _masked_ssim(img1: torch.Tensor, img2: torch.Tensor, mask: torch.Tensor, win: int = 11) -> torch.Tensor:
    """Fast pure-PyTorch masked SSIM on (3, H, W) tensors."""
    pad = win // 2
    mf = mask.float()
    x = (img1 * mf).unsqueeze(0)
    y = (img2 * mf).unsqueeze(0)
    mu_x = F.avg_pool2d(x, win, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, win, stride=1, padding=pad)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sig_x2 = F.avg_pool2d(x * x, win, stride=1, padding=pad) - mu_x2
    sig_y2 = F.avg_pool2d(y * y, win, stride=1, padding=pad) - mu_y2
    sig_xy = F.avg_pool2d(x * y, win, stride=1, padding=pad) - mu_xy

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    ssim_map = ((2.0 * mu_xy + C1) * (2.0 * sig_xy + C2)) / (
        (mu_x2 + mu_y2 + C1) * (sig_x2 + sig_y2 + C2) + 1e-6
    )
    m_pool = F.avg_pool2d(mf.unsqueeze(0), win, stride=1, padding=pad) > 0.5
    if bool(m_pool.any()):
        return ssim_map[:, :, m_pool[0, 0]].mean()
    return ssim_map.mean()


def _build_proj_matrix(
    fx: float, fy: float, cx: float, cy: float, W: int, H: int, znear: float = 0.01, zfar: float = 100.0
) -> torch.Tensor:
    """Standard 3DGS perspective projection matrix (4x4) matching OpenCV intrinsics."""
    P = torch.zeros(4, 4, dtype=torch.float32)
    P[0, 0] = 2.0 * fx / W
    P[1, 1] = 2.0 * fy / H
    P[0, 2] = (2.0 * cx - W) / W
    P[1, 2] = (2.0 * cy - H) / H
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    P[3, 2] = 1.0
    return P


def _gl_pose_to_cv_w2c(pose_c2w_gl: np.ndarray) -> np.ndarray:
    """Convert OpenGL camera-to-world (x right, y up, -z forward) to OpenCV world-to-camera."""
    T_c2w_cv = np.asarray(pose_c2w_gl, dtype=np.float32) @ np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    return np.linalg.inv(T_c2w_cv).astype(np.float32)


def look_at_gl_pose(pos: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    """Build an OpenGL camera-to-world 4x4 pose looking from `pos` toward `target`."""
    pos = np.asarray(pos, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    up = np.asarray(up, dtype=np.float32)
    fwd = target - pos
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-6)
    if abs(float(np.dot(fwd, up))) > 0.99:
        up = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, up)
    right = right / max(float(np.linalg.norm(right)), 1e-6)
    cam_up = np.cross(right, fwd)
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 0] = right
    pose[:3, 1] = cam_up
    pose[:3, 2] = -fwd
    pose[:3, 3] = pos
    return pose


class OnlineGaussianScene:
    """Incremental Surfel-3DGS memory with 16:9 training, SSIM + Depth loss, ROI stride=1, and residual pruning."""

    def __init__(
        self,
        device: torch.device,
        max_gaussians: int | None = None,
        train_w: int | None = None,
        train_h: int | None = None,
        high_resolution: bool | None = None,
    ):
        self.device = device
        self.high_resolution = (
            os.environ.get("RUA_GS_HIGH_RES", "0") == "1"
            if high_resolution is None
            else bool(high_resolution)
        )
        self.max_gaussians = (
            int(os.environ.get("RUA_GS_MAX_GAUSSIANS", "300000"))
            if max_gaussians is None
            else int(max_gaussians)
        )
        default_w, default_h = (1280, 720) if self.high_resolution else (640, 360)
        self.train_w = default_w if train_w is None else int(train_w)
        self.train_h = default_h if train_h is None else int(train_h)
        self.means3D: torch.Tensor | None = None
        self.rgb_logits: torch.Tensor | None = None
        self.log_scales: torch.Tensor | None = None
        self.quats: torch.Tensor | None = None
        self.opacity_logits: torch.Tensor | None = None
        self.optimizer: torch.optim.Adam | None = None
        self.keyframes: list[dict[str, Any]] = []
        self.last_psnr: float = 0.0
        self.pending_opt_steps: int = 0
        self.total_opt_steps: int = 0
        self.update_count: int = 0
        self.use_depth_loss: bool = True
        self._recent_kfs: list[dict[str, Any]] = []
        self._recent_steps_left: int = 0
        self._grad_accum: torch.Tensor | None = None
        self._grad_steps: int = 0
        self._rng = np.random.default_rng(42)

    def _init_optimizer(self) -> None:
        self.optimizer = torch.optim.Adam([
            {"params": [self.means3D], "lr": 0.0012},
            {"params": [self.rgb_logits], "lr": 0.020},
            {"params": [self.log_scales], "lr": 0.006},
            {"params": [self.quats], "lr": 0.0025},
            {"params": [self.opacity_logits], "lr": 0.025},
        ])

    def _rasterize(
        self,
        pose_c2w_gl: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        W: int,
        H: int,
        colors_precomp: torch.Tensor,
        bg: torch.Tensor,
        return_means2d: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        w2c = _gl_pose_to_cv_w2c(pose_c2w_gl)
        view_t = torch.from_numpy(w2c).to(self.device)
        proj_t = _build_proj_matrix(fx, fy, cx, cy, W, H).to(self.device)
        full_proj = (proj_t @ view_t).T.contiguous()
        view_mat = view_t.T.contiguous()
        campos = torch.from_numpy(np.asarray(pose_c2w_gl[:3, 3], dtype=np.float32)).to(self.device)

        rs = GaussianRasterizationSettings(
            image_height=H,
            image_width=W,
            tanfovx=W / (2.0 * fx),
            tanfovy=H / (2.0 * fy),
            bg=bg,
            scale_modifier=1.0,
            viewmatrix=view_mat,
            projmatrix=full_proj,
            sh_degree=0,
            campos=campos,
            prefiltered=False,
            debug=False,
        )
        means2D = torch.zeros_like(self.means3D, requires_grad=True, device=self.device)
        if return_means2d and self.means3D.requires_grad:
            means2D.retain_grad()
        scales = torch.exp(self.log_scales).clamp(0.0004, 0.015)
        rots = F.normalize(self.quats, dim=-1)
        opacities = torch.sigmoid(self.opacity_logits)

        rendered, _ = GaussianRasterizer(rs)(
            means3D=self.means3D,
            means2D=means2D,
            opacities=opacities,
            colors_precomp=colors_precomp,
            scales=scales,
            rotations=rots,
        )
        if return_means2d:
            return rendered, means2D
        return rendered  # (3, H, W)

    def _backproject_points(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        normal: np.ndarray | None,
        pose_c2w_gl: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        valid_mask: np.ndarray,
        max_pts: int = 38000,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Backproject with flying-pixel filtering, ROI stride=1 foreground focus, and Surfel alignment."""
        H, W = depth.shape

        # Flying-pixel filter: reject silhouette pixels with sharp depth discontinuities (> 3.5 cm)
        grad_x = np.abs(np.diff(depth, axis=1, prepend=depth[:, :1]))
        grad_y = np.abs(np.diff(depth, axis=0, prepend=depth[:1, :]))
        smooth_depth = (grad_x < 0.035) & (grad_y < 0.035)

        # Sample at stride=1 first so foreground tabletop gets full pixel density
        ys, xs = np.mgrid[0:H, 0:W]
        m = valid_mask & smooth_depth & (depth > 0.05) & (depth < 2.5)
        u_v = xs[m].astype(np.float32)
        v_v = ys[m].astype(np.float32)
        d_v = depth[m].astype(np.float32)
        c_v = rgb[m].astype(np.float32) / 255.0
        n_v = normal[m].astype(np.float32) if normal is not None else np.broadcast_to([0.0, 0.0, 1.0], (len(d_v), 3)).copy()

        if len(d_v) == 0:
            empty = torch.empty((0, 3), device=self.device)
            return empty, empty, empty, torch.empty((0, 4), device=self.device)

        xc = (u_v - cx) / fx * d_v
        yc = -(v_v - cy) / fy * d_v
        zc = -d_v
        pts_cam = np.stack([xc, yc, zc], axis=-1)
        R = pose_c2w_gl[:3, :3].astype(np.float32)
        t = pose_c2w_gl[:3, 3].astype(np.float32)
        pts_w = pts_cam @ R.T + t

        # Separate workspace ROI (tabletop + manipulated objects) from background (walls/floor)
        roi = (
            (pts_w[:, 0] >= 0.15) & (pts_w[:, 0] <= 0.90)
            & (pts_w[:, 1] >= -0.45) & (pts_w[:, 1] <= 0.45)
            & (pts_w[:, 2] >= -0.02) & (pts_w[:, 2] <= 0.45)
        )
        fg_idx = np.where(roi)[0]
        bg_idx = np.where(~roi)[0]

        fg_cap = int(max_pts * 0.85)
        bg_cap = max_pts - min(len(fg_idx), fg_cap)
        if len(fg_idx) > fg_cap:
            step_fg = max(1, len(fg_idx) // fg_cap)
            fg_idx = fg_idx[::step_fg][:fg_cap]
        if len(bg_idx) > bg_cap:
            step_bg = max(1, len(bg_idx) // max(1, bg_cap))
            bg_idx = bg_idx[::step_bg][:bg_cap]

        sel = np.concatenate([fg_idx, bg_idx])
        pts_w = pts_w[sel]
        d_sel = d_v[sel]
        c_sel = c_v[sel]
        n_sel = n_v[sel]

        # Surfel scales: tangent overlap 1.6x pixel footprint, normal thickness 0.25x tangent
        is_fg = np.zeros(len(sel), dtype=bool)
        is_fg[: len(fg_idx)] = True
        stride_eff = np.where(is_fg, 1.5, 4.0).astype(np.float32)
        s_t = np.clip(d_sel / max(float(fx), 1.0) * stride_eff, 0.0016, 0.0085).astype(np.float32)
        s_n = np.clip(s_t * 0.25, 0.0005, 0.0025).astype(np.float32)
        log_s = np.log(np.stack([s_t, s_t, s_n], axis=-1)).astype(np.float32)
        quats = _normals_to_quats(n_sel)

        return (
            torch.from_numpy(pts_w).to(self.device),
            torch.from_numpy(c_sel).to(self.device),
            torch.from_numpy(log_s).to(self.device),
            torch.from_numpy(quats).to(self.device),
        )

    def _keep_mask(self, keep: torch.Tensor) -> None:
        self.means3D = self.means3D.detach()[keep].requires_grad_(True)
        self.rgb_logits = self.rgb_logits.detach()[keep].requires_grad_(True)
        self.log_scales = self.log_scales.detach()[keep].requires_grad_(True)
        self.quats = self.quats.detach()[keep].requires_grad_(True)
        self.opacity_logits = self.opacity_logits.detach()[keep].requires_grad_(True)
        self._init_optimizer()

    def _append_gaussians(
        self,
        pts_w: torch.Tensor,
        cols: torch.Tensor,
        log_s_new: torch.Tensor,
        q_new: torch.Tensor,
    ) -> None:
        if pts_w.shape[0] == 0:
            return
        n_new = pts_w.shape[0]
        if self.means3D is None:
            self.means3D = pts_w.clone().detach().requires_grad_(True)
            self.rgb_logits = _logit(cols).detach().requires_grad_(True)
            self.log_scales = log_s_new.clone().detach().requires_grad_(True)
            self.quats = q_new.clone().detach().requires_grad_(True)
            self.opacity_logits = _logit(torch.full((n_new, 1), 0.80, device=self.device)).requires_grad_(True)
        else:
            cur_n = self.means3D.shape[0]
            if cur_n + n_new > self.max_gaussians:
                keep = max(2000, self.max_gaussians - n_new)
                with torch.no_grad():
                    idx = torch.topk(self.opacity_logits[:, 0], k=min(keep, cur_n)).indices
                self.means3D = self.means3D.detach()[idx]
                self.rgb_logits = self.rgb_logits.detach()[idx]
                self.log_scales = self.log_scales.detach()[idx]
                self.quats = self.quats.detach()[idx]
                self.opacity_logits = self.opacity_logits.detach()[idx]

            self.means3D = torch.cat([self.means3D.detach(), pts_w], dim=0).requires_grad_(True)
            self.rgb_logits = torch.cat([self.rgb_logits.detach(), _logit(cols)], dim=0).requires_grad_(True)
            self.log_scales = torch.cat([self.log_scales.detach(), log_s_new], dim=0).requires_grad_(True)
            self.quats = torch.cat([self.quats.detach(), q_new], dim=0).requires_grad_(True)
            self.opacity_logits = torch.cat(
                [self.opacity_logits.detach(), _logit(torch.full((n_new, 1), 0.80, device=self.device))], dim=0
            ).requires_grad_(True)
        self._init_optimizer()

    def _prune_stale_gaussians(
        self,
        pose_c2w_gl: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        tw: int,
        th: int,
        high_err_mask: torch.Tensor,
        gs_depth_t: torch.Tensor,
        obs_depth_t: torch.Tensor | None = None,
    ) -> int:
        """Prune old Gaussians only when a new view sees physically BEHIND them (free-space violation)."""
        if self.means3D is None or self.means3D.shape[0] < 100 or int(high_err_mask.sum()) < 25:
            return 0
        with torch.no_grad():
            w2c = torch.from_numpy(_gl_pose_to_cv_w2c(pose_c2w_gl)).to(self.device)
            pts_h = torch.cat(
                [self.means3D.detach(), torch.ones((self.means3D.shape[0], 1), device=self.device)], dim=-1
            )
            cam_pts = pts_h @ w2c.T
            z = cam_pts[:, 2]
            in_front = z > 0.05
            u = torch.round(fx * cam_pts[:, 0] / z.clamp(min=1e-4) + cx).long()
            v = torch.round(fy * cam_pts[:, 1] / z.clamp(min=1e-4) + cy).long()
            in_bounds = in_front & (u >= 0) & (u < tw) & (v >= 0) & (v < th)

            stale = torch.zeros(self.means3D.shape[0], dtype=torch.bool, device=self.device)
            if bool(in_bounds.any()):
                ui = u[in_bounds]
                vi = v[in_bounds]
                zi = z[in_bounds]
                is_err = high_err_mask[vi, ui]
                if obs_depth_t is not None:
                    # Free-space violation: ray now hits a surface > 3.5 cm BEHIND this Gaussian
                    d_obs = obs_depth_t[vi, ui]
                    free_space = (d_obs > 0.05) & (zi < d_obs - 0.035)
                    stale[in_bounds] = is_err & free_space
                else:
                    d_surf = gs_depth_t[vi, ui]
                    near_surface = (d_surf <= 0.05) | (torch.abs(zi - d_surf) < 0.08)
                    stale[in_bounds] = is_err & near_surface

            n_pruned = int(stale.sum())
            if n_pruned > 0 and n_pruned < self.means3D.shape[0] - 500:
                self._keep_mask(~stale)
                return n_pruned
        return 0

    def _densify_and_prune(self, grad_accum: torch.Tensor, grad_steps: int, max_add: int = 12000) -> int:
        """Split/clone high-gradient Gaussians and remove near-transparent floaters."""
        if self.means3D is None or grad_steps <= 0:
            return 0
        with torch.no_grad():
            op = torch.sigmoid(self.opacity_logits[:, 0])
            sc = torch.exp(self.log_scales).clamp(0.0004, 0.015)
            s_sorted = torch.sort(sc, dim=-1).values  # [thin, mid, max]
            st_max = s_sorted[:, 2]
            st_mid = s_sorted[:, 1].clamp(min=1e-4)
            aspect = st_max / st_mid
            pts = self.means3D.detach()
            in_ws = (
                (pts[:, 0] >= 0.10) & (pts[:, 0] <= 0.95)
                & (pts[:, 1] >= -0.50) & (pts[:, 1] <= 0.50)
                & (pts[:, 2] >= -0.05) & (pts[:, 2] <= 0.45)
            )
            bad_needle = (aspect > 6.0) | (in_ws & ((st_max > 0.014) | (aspect > 5.0)))
            keep_op = (op > 0.04) & (~bad_needle)
            if int((~keep_op).sum()) > 0 and int(keep_op.sum()) > 500:
                grad_accum = grad_accum[keep_op]
                self._keep_mask(keep_op)

            cur_n = self.means3D.shape[0]
            budget = min(max_add, max(0, self.max_gaussians - cur_n))
            if budget < 64:
                return 0

            avg_grad = grad_accum / float(grad_steps)
            high_grad = avg_grad > 0.0003
            n_cand = int(high_grad.sum())
            if n_cand == 0:
                return 0

            idx = torch.nonzero(high_grad, as_tuple=False).squeeze(-1)
            if idx.numel() > budget:
                top_k = torch.topk(avg_grad[idx], k=budget).indices
                idx = idx[top_k]

            scales = torch.exp(self.log_scales[idx])
            max_scale = scales.max(dim=-1).values
            is_large = max_scale > 0.006

            jitter = torch.randn_like(self.means3D[idx]) * scales.clamp(max=0.008) * 0.5
            new_pts = self.means3D.detach()[idx] + jitter
            new_rgb = self.rgb_logits.detach()[idx]
            new_log_s = self.log_scales.detach()[idx]
            new_log_s[is_large] -= math.log(1.6)
            self.log_scales.data[idx[is_large]] -= math.log(1.6)
            new_quats = self.quats.detach()[idx]
            new_op = self.opacity_logits.detach()[idx]

            self.means3D = torch.cat([self.means3D.detach(), new_pts], dim=0).requires_grad_(True)
            self.rgb_logits = torch.cat([self.rgb_logits.detach(), new_rgb], dim=0).requires_grad_(True)
            self.log_scales = torch.cat([self.log_scales.detach(), new_log_s], dim=0).requires_grad_(True)
            self.quats = torch.cat([self.quats.detach(), new_quats], dim=0).requires_grad_(True)
            self.opacity_logits = torch.cat([self.opacity_logits.detach(), new_op], dim=0).requires_grad_(True)
            self._init_optimizer()
            return int(idx.numel())

    def set_gaussians_from_feedforward(
        self,
        means3D: np.ndarray,
        scales: np.ndarray,
        quats_wxyz: np.ndarray,
        rgb: np.ndarray,
        opacities: np.ndarray,
    ) -> None:
        """Initialize or replace the 3DGS field directly from a feed-forward 3DGS model (e.g. AnySplat)."""
        pts = torch.from_numpy(np.asarray(means3D, dtype=np.float32)).to(self.device)
        sc = torch.from_numpy(np.asarray(scales, dtype=np.float32)).to(self.device).clamp(0.0004, 0.020)
        q = torch.from_numpy(np.asarray(quats_wxyz, dtype=np.float32)).to(self.device)
        q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        cols = torch.from_numpy(np.asarray(rgb, dtype=np.float32)).to(self.device).clamp(0.01, 0.99)
        op = torch.from_numpy(np.asarray(opacities, dtype=np.float32)).to(self.device).clamp(0.01, 0.99)
        if op.ndim == 1:
            op = op.unsqueeze(-1)

        self.means3D = pts.detach().requires_grad_(True)
        self.rgb_logits = _logit(cols).detach().requires_grad_(True)
        self.log_scales = torch.log(sc).detach().requires_grad_(True)
        self.quats = q.detach().requires_grad_(True)
        self.opacity_logits = _logit(op).detach().requires_grad_(True)
        self.use_depth_loss = False
        self._init_optimizer()

    def ingest_views(
        self,
        views_data: list[dict[str, Any]],
        init_steps: int = 24,
        target_steps: int = 240,
        skip_backproject_append: bool = False,
    ) -> dict[str, Any]:
        """Fast foreground ingest: add keyframes/points, prune stale splats, run brief init burst, queue rest."""
        t0 = time.monotonic()
        bg = torch.zeros(3, device=self.device)
        pruned_total = 0

        new_kfs = []
        for v in views_data:
            rgb = v["image"]
            depth = v["depth"]
            normal = v.get("normal")
            pose = np.asarray(v["pose"], dtype=np.float32)
            robot = np.asarray(v.get("robot", np.zeros(depth.shape, dtype=bool)), dtype=bool)
            H, W = depth.shape
            fx, fy, cx, cy = float(v["fx"]), float(v["fy"]), float(v["cx"]), float(v["cy"])

            tw, th = self.train_w, self.train_h
            sx, sy = tw / W, th / H
            rgb_t = F.interpolate(
                torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0,
                size=(th, tw), mode="bilinear", align_corners=False,
            )[0].to(self.device)
            depth_t = F.interpolate(
                torch.from_numpy(depth.astype(np.float32)).unsqueeze(0).unsqueeze(0),
                size=(th, tw), mode="nearest",
            )[0, 0].to(self.device)

            robot_t = F.interpolate(
                torch.from_numpy(robot.astype(np.float32)).unsqueeze(0).unsqueeze(0),
                size=(th, tw), mode="nearest",
            ).to(self.device)
            dil_k = 21 if tw >= 1000 else 11
            robot_dilated_t = F.max_pool2d(robot_t, kernel_size=dil_k, stride=1, padding=dil_k // 2)[0, 0] > 0.5
            mask_t = ~robot_dilated_t

            valid_hw = F.interpolate(
                mask_t.float().unsqueeze(0).unsqueeze(0), size=(H, W), mode="nearest"
            )[0, 0].cpu().numpy() > 0.5

            w2c_t = torch.from_numpy(_gl_pose_to_cv_w2c(pose)).to(self.device)
            kf = {
                "rgb_t": rgb_t,
                "depth_t": depth_t,
                "mask_t": mask_t,
                "pose": pose,
                "w2c_row2": w2c_t[2],  # (4,) for fast differentiable z_cam
                "fx_t": fx * sx, "fy_t": fy * sy, "cx_t": cx * sx, "cy_t": cy * sy,
                "tw": tw, "th": th,
            }
            new_kfs.append(kf)

            if self.means3D is None:
                pts_w, cols, log_s, quats = self._backproject_points(
                    rgb, depth, normal, pose, fx, fy, cx, cy, valid_hw, max_pts=38000
                )
                self._append_gaussians(pts_w, cols, log_s, quats)
            else:
                with torch.no_grad():
                    rend = self._rasterize(
                        pose, kf["fx_t"], kf["fy_t"], kf["cx_t"], kf["cy_t"], tw, th,
                        torch.sigmoid(self.rgb_logits), bg,
                    )
                    err = (rend - rgb_t).abs().mean(dim=0)
                    _, gs_d_np = self.render_view(pose, kf["fx_t"], kf["fy_t"], kf["cx_t"], kf["cy_t"], tw, th)
                    gs_d_t = torch.from_numpy(gs_d_np).to(self.device)

                    high_err = (err > 0.18) & mask_t
                    if (not skip_backproject_append) and int(high_err.sum()) >= 25:
                        pruned_total += self._prune_stale_gaussians(
                            pose, kf["fx_t"], kf["fy_t"], kf["cx_t"], kf["cy_t"], tw, th,
                            high_err, gs_d_t, obs_depth_t=depth_t,
                        )

                    need_up_mask = ((gs_d_t <= 0.05) if skip_backproject_append else ((gs_d_t <= 0.05) | (err > 0.18))) & mask_t
                    need_up = F.interpolate(
                        need_up_mask.float().unsqueeze(0).unsqueeze(0),
                        size=(H, W), mode="nearest",
                    )[0, 0].cpu().numpy() > 0.5

                if (not skip_backproject_append) and int(need_up.sum()) > 80:
                    pts_w, cols, log_s, quats = self._backproject_points(
                        rgb, depth, normal, pose, fx, fy, cx, cy, need_up, max_pts=10000
                    )
                    self._append_gaussians(pts_w, cols, log_s, quats)

        self.keyframes.extend(new_kfs)
        self.update_count += 1
        max_kfs = int(os.environ.get("RUA_GS_MAX_KFS", "48"))
        if len(self.keyframes) > max_kfs:
            self.keyframes = [self.keyframes[0], self.keyframes[1]] + self.keyframes[-(max_kfs - 2) :]

        self._recent_kfs = new_kfs
        self._recent_steps_left = len(new_kfs) * 4
        self._grad_accum = torch.zeros(self.means3D.shape[0], device=self.device)
        self._grad_steps = 0
        self.pending_opt_steps = max(self.pending_opt_steps, int(target_steps))

        chunk_res = {"loss": 0.0, "densified": 0}
        if init_steps > 0:
            chunk_res = self.optimize_chunk(min(init_steps, self.pending_opt_steps))

        return {
            "num_gaussians": int(self.means3D.shape[0]) if self.means3D is not None else 0,
            "num_keyframes": len(self.keyframes),
            "psnr": round(self.last_psnr, 2),
            "loss": chunk_res["loss"],
            "pruned": pruned_total,
            "densified": chunk_res["densified"],
            "pending_steps": int(self.pending_opt_steps),
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

    def optimize_chunk(self, chunk_steps: int = 20) -> dict[str, Any]:
        """Run a short optimization chunk (safe for background worker between foreground renders)."""
        if self.means3D is None or not self.keyframes or chunk_steps <= 0:
            return {"loss": 0.0, "densified": 0, "steps_run": 0}
        bg = torch.zeros(3, device=self.device)
        if self._grad_accum is None or self._grad_accum.shape[0] != self.means3D.shape[0]:
            self._grad_accum = torch.zeros(self.means3D.shape[0], device=self.device)
            self._grad_steps = 0

        losses = []
        for _ in range(chunk_steps):
            if self._recent_steps_left > 0 and self._recent_kfs:
                kf = self._recent_kfs[(self._recent_steps_left - 1) % len(self._recent_kfs)]
                self._recent_steps_left -= 1
            else:
                kf = self.keyframes[int(self._rng.integers(0, len(self.keyframes)))]
            self.optimizer.zero_grad(set_to_none=True)
            rend, means2D = self._rasterize(
                kf["pose"], kf["fx_t"], kf["fy_t"], kf["cx_t"], kf["cy_t"], kf["tw"], kf["th"],
                torch.sigmoid(self.rgb_logits), bg, return_means2d=True,
            )
            m = kf["mask_t"].unsqueeze(0)
            l1 = ((rend - kf["rgb_t"]).abs() * m).sum() / (m.sum() * 3.0 + 1e-6)
            ssim_val = _masked_ssim(rend, kf["rgb_t"], m)

            if self.use_depth_loss:
                xyz_t = self._rasterize(
                    kf["pose"], kf["fx_t"], kf["fy_t"], kf["cx_t"], kf["cy_t"], kf["tw"], kf["th"],
                    self.means3D, bg,
                )
                r2 = kf["w2c_row2"]
                z_pred = r2[0] * xyz_t[0] + r2[1] * xyz_t[1] + r2[2] * xyz_t[2] + r2[3]
                d_valid = (
                    kf["mask_t"]
                    & (kf["depth_t"] > 0.05)
                    & (kf["depth_t"] < 2.2)
                    & (xyz_t.abs().sum(dim=0) > 1e-4)
                    & (z_pred > 0.05)
                )
                if bool(d_valid.any()):
                    l1_depth = (z_pred[d_valid] - kf["depth_t"][d_valid]).abs().mean()
                else:
                    l1_depth = l1.new_tensor(0.0)
            else:
                l1_depth = l1.new_tensor(0.0)
            scales_cur = torch.exp(self.log_scales).clamp(0.0004, 0.015)
            s_sorted = torch.sort(scales_cur, dim=-1).values
            flatten_reg = s_sorted[:, 0].mean()
            iso_reg = (s_sorted[:, 2] - s_sorted[:, 1]).abs().mean()

            depth_w = 0.15 if self.use_depth_loss else 0.0
            loss = 0.8 * l1 + 0.2 * (1.0 - ssim_val) + depth_w * l1_depth + 0.05 * flatten_reg + 0.05 * iso_reg
            loss.backward()
            if means2D.grad is not None:
                self._grad_accum += means2D.grad.detach().norm(dim=-1)
                self._grad_steps += 1
            self.optimizer.step()
            losses.append(float(loss.item()))

        self.total_opt_steps += chunk_steps
        prev_pending = self.pending_opt_steps
        self.pending_opt_steps = max(0, self.pending_opt_steps - chunk_steps)

        densified = 0
        just_finished = prev_pending > 0 and self.pending_opt_steps == 0
        if (just_finished and self._grad_steps >= 20) or self._grad_steps >= 240:
            densified = self._densify_and_prune(self._grad_accum, self._grad_steps)
            self._grad_accum = None
            self._grad_steps = 0

        with torch.no_grad():
            kf0 = self._recent_kfs[0] if self._recent_kfs else self.keyframes[-1]
            rend0 = self._rasterize(
                kf0["pose"], kf0["fx_t"], kf0["fy_t"], kf0["cx_t"], kf0["cy_t"], kf0["tw"], kf0["th"],
                torch.sigmoid(self.rgb_logits), bg,
            )
            mse = ((rend0 - kf0["rgb_t"]) ** 2 * kf0["mask_t"].unsqueeze(0)).sum() / (kf0["mask_t"].sum() * 3.0 + 1e-6)
            self.last_psnr = float(-10.0 * math.log10(max(float(mse.item()), 1e-8)))

        return {
            "loss": round(float(np.mean(losses)) if losses else 0.0, 4),
            "densified": densified,
            "steps_run": chunk_steps,
            "psnr": round(self.last_psnr, 2),
        }

    def update(
        self,
        views_data: list[dict[str, Any]],
        steps: int = 240,
        skip_backproject_append: bool = False,
    ) -> dict[str, Any]:
        """Synchronous update: ingest views and run all `steps` immediately."""
        return self.ingest_views(
            views_data,
            init_steps=steps,
            target_steps=steps,
            skip_backproject_append=skip_backproject_append,
        )

    def save_snapshot(self, path: str | Path) -> dict[str, Any]:
        """Save current Gaussian splats to a .pt checkpoint file."""
        if self.means3D is None:
            raise RuntimeError("Cannot save empty OnlineGaussianScene")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "means3D": self.means3D.detach().cpu(),
            "rgb_logits": self.rgb_logits.detach().cpu(),
            "log_scales": self.log_scales.detach().cpu(),
            "quats": self.quats.detach().cpu(),
            "opacity_logits": self.opacity_logits.detach().cpu(),
            "num_keyframes": len(self.keyframes),
            "last_psnr": self.last_psnr,
        }
        torch.save(payload, p)
        return {"ok": True, "path": str(p), "num_gaussians": int(self.means3D.shape[0])}

    def load_snapshot(self, path: str | Path) -> dict[str, Any]:
        """Load Gaussian splats from a .pt checkpoint file for rendering."""
        payload = torch.load(Path(path), map_location=self.device, weights_only=True)
        self.means3D = payload["means3D"].to(self.device).detach().requires_grad_(True)
        self.rgb_logits = payload["rgb_logits"].to(self.device).detach().requires_grad_(True)
        self.log_scales = payload["log_scales"].to(self.device).detach().requires_grad_(True)
        self.quats = payload["quats"].to(self.device).detach().requires_grad_(True)
        self.opacity_logits = payload["opacity_logits"].to(self.device).detach().requires_grad_(True)
        self.last_psnr = float(payload.get("last_psnr", 0.0))
        self._init_optimizer()
        return {"ok": True, "num_gaussians": int(self.means3D.shape[0]), "psnr": self.last_psnr}

    def render_view(
        self, pose_c2w_gl: np.ndarray, fx: float, fy: float, cx: float, cy: float, W: int, H: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Render (rgb_uint8 (H,W,3), depth_m (H,W)) from any camera pose using 3DGS."""
        if self.means3D is None:
            raise RuntimeError("OnlineGaussianScene is empty")
        bg_rgb = torch.zeros(3, device=self.device)
        bg_xyz = torch.zeros(3, device=self.device)
        with torch.no_grad():
            rgb_t = self._rasterize(pose_c2w_gl, fx, fy, cx, cy, W, H, torch.sigmoid(self.rgb_logits), bg_rgb)
            xyz_t = self._rasterize(pose_c2w_gl, fx, fy, cx, cy, W, H, self.means3D.detach(), bg_xyz)

        rgb_np = (rgb_t.permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
        xyz_np = xyz_t.permute(1, 2, 0).cpu().numpy()  # (H, W, 3) world coords
        T_w2c_gl = np.linalg.inv(np.asarray(pose_c2w_gl, dtype=np.float32))
        z_cam = (
            T_w2c_gl[2, 0] * xyz_np[..., 0]
            + T_w2c_gl[2, 1] * xyz_np[..., 1]
            + T_w2c_gl[2, 2] * xyz_np[..., 2]
            + T_w2c_gl[2, 3]
        )
        depth_np = np.where((np.linalg.norm(xyz_np, axis=-1) > 1e-4) & (-z_cam > 0.02), -z_cam, 0.0).astype(np.float32)
        return rgb_np, depth_np
