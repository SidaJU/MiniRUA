"""Persistent Dual Spatial-Episodic 3D Scene Memory for RGB-Only VLM Robot Agents.

Maintains three synchronized, perception-driven memory stores with zero simulator cheating:
  1. Object-Centric 3D Spatial Memory: open-vocabulary objects with 3D centroids, top_z, sizes,
     initial positions, and dynamic status (visible / occluded / moved / held) updated via
     Free-Space Visibility Checks against incoming metric depth maps (VGGT-1B or RGB-D).
  2. Posed Real Keyframe Bank: diverse real RGB frames with exact camera poses for zero-artifact
     viewpoint retrieval (look_memory).
  3. Episodic Action-Progress Memory: structured chronological log of verified grasps, placements,
     and object discoveries so long-horizon agents never repeat completed sub-tasks under truncated
     conversation windows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np


def _gl_pose_to_cv_w2c(pose_c2w_gl: np.ndarray) -> np.ndarray:
    T_c2w_cv = np.asarray(pose_c2w_gl, dtype=np.float64) @ np.diag([1.0, -1.0, -1.0, 1.0])
    return np.linalg.inv(T_c2w_cv)


def _dist3(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    return float(math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b))))


def _norm_label(name: str) -> str:
    return " ".join(str(name).strip().lower().replace("_", " ").split())


@dataclass
class ObjectRecord:
    obj_id: str
    label: str
    xyz: list[float]
    start_xyz: list[float]
    top_z: float | None = None
    size: list[float] | None = None
    status: str = "visible"  # visible | occluded | moved | held | gone
    last_seen_turn: int = 0
    last_seen_step: int = 0
    obs_count: int = 1
    best_kf_id: int | None = None


@dataclass
class KeyframeRecord:
    kf_id: int
    cam: str
    pose: np.ndarray  # (4, 4) OpenGL c2w
    focal: float
    image: np.ndarray  # (H, W, 3) uint8
    turn: int
    step: int
    depth_small: np.ndarray | None = None  # (h_s, w_s) float16 for fast BEV projection
    rgb_small: np.ndarray | None = None    # (h_s, w_s, 3) uint8
    robot_small: np.ndarray | None = None  # (h_s, w_s) bool


@dataclass
class EpisodicEvent:
    turn: int
    step: int
    kind: str  # grasp | release | locate | move
    text: str


class SceneMemory:
    """Perception-driven persistent Dual 3D Spatial + Episodic Memory."""

    def __init__(self, max_keyframes: int = 32, max_events: int = 24):
        self.max_keyframes = int(max_keyframes)
        self.max_events = int(max_events)
        self.objects: dict[str, ObjectRecord] = {}
        self.keyframes: list[KeyframeRecord] = []
        self.events: list[EpisodicEvent] = []
        self._next_kf_id: int = 1
        self._label_counts: dict[str, int] = {}
        self.held_obj_id: str | None = None
        self.current_turn: int = 0

    def set_turn(self, turn: int) -> None:
        self.current_turn = int(turn)

    # ------------------------------------------------------------------
    # 1. Posed Real Keyframe Bank
    # ------------------------------------------------------------------
    def add_keyframe(
        self,
        cam: str,
        pose: np.ndarray,
        focal: float,
        image: np.ndarray,
        step: int,
        depth: np.ndarray | None = None,
        robot_mask: np.ndarray | None = None,
        min_pos_dist: float = 0.04,
    ) -> int:
        pose_arr = np.asarray(pose, dtype=np.float32)
        pos = pose_arr[:3, 3]
        # Downsample depth/rgb for fast <15ms CPU orthographic BEV fusion (~30 KB per keyframe)
        depth_s, rgb_s, robot_s = None, None, None
        if depth is not None and depth.size > 0:
            H, W = depth.shape[:2]
            stride = max(1, min(H, W) // 90)
            depth_s = depth[::stride, ::stride].astype(np.float16)
            rgb_s = image[::stride, ::stride].copy()
            if robot_mask is not None:
                robot_s = np.asarray(robot_mask[::stride, ::stride], dtype=bool)
        # Deduplicate close poses of the same camera (replace latest if static agentview)
        for kf in reversed(self.keyframes):
            if kf.cam == cam and _dist3(pos, kf.pose[:3, 3]) < min_pos_dist:
                kf.image = image.copy()
                kf.pose = pose_arr.copy()
                kf.turn = self.current_turn
                kf.step = int(step)
                if depth_s is not None:
                    kf.depth_small = depth_s
                    kf.rgb_small = rgb_s
                    kf.robot_small = robot_s
                return kf.kf_id

        kf_id = self._next_kf_id
        self._next_kf_id += 1
        self.keyframes.append(
            KeyframeRecord(
                kf_id=kf_id,
                cam=cam,
                pose=pose_arr.copy(),
                focal=float(focal),
                image=image.copy(),
                turn=self.current_turn,
                step=int(step),
                depth_small=depth_s,
                rgb_small=rgb_s,
                robot_small=robot_s,
            )
        )
        if len(self.keyframes) > self.max_keyframes:
            # Keep earliest anchor frame + most recent diverse frames
            self.keyframes = [self.keyframes[0]] + self.keyframes[-(self.max_keyframes - 1) :]
        return kf_id

    def retrieve_keyframe(
        self,
        pos: list[float] | np.ndarray,
        look_at: list[float] | np.ndarray | None = None,
    ) -> KeyframeRecord | None:
        """Retrieve the real historical keyframe closest in viewpoint to (pos, look_at)."""
        if not self.keyframes:
            return None
        q_pos = np.asarray(pos, dtype=np.float64)
        q_dir = None
        if look_at is not None:
            v = np.asarray(look_at, dtype=np.float64) - q_pos
            n = float(np.linalg.norm(v))
            if n > 1e-6:
                q_dir = v / n

        best_kf = None
        best_score = float("inf")
        for kf in self.keyframes:
            kf_pos = kf.pose[:3, 3].astype(np.float64)
            d_pos = float(np.linalg.norm(kf_pos - q_pos))
            # OpenGL camera forward is -Z column
            kf_fwd = -kf.pose[:3, 2].astype(np.float64)
            kf_fwd /= max(float(np.linalg.norm(kf_fwd)), 1e-6)
            d_ang = (1.0 - float(np.dot(kf_fwd, q_dir))) if q_dir is not None else 0.0
            score = d_pos + 0.35 * d_ang
            if score < best_score:
                best_score = score
                best_kf = kf
        return best_kf

    # ------------------------------------------------------------------
    # 2. Object-Centric 3D Spatial Memory + Free-Space Visibility Check
    # ------------------------------------------------------------------
    def _match_object(self, label: str, xyz: list[float]) -> ObjectRecord | None:
        norm = _norm_label(label)
        # Skip generic pixel-point labels like "at (144, 285)" from matching by name alone
        is_generic = norm.startswith("at (") or norm in ("object", "thing", "")
        best: ObjectRecord | None = None
        best_d = 999.0
        for rec in self.objects.values():
            d = _dist3(rec.xyz, xyz)
            same_label = (not is_generic) and (_norm_label(rec.label) == norm)
            # Match if same label within 12 cm, OR any object within 5.5 cm
            if (same_label and d < 0.12) or (d < 0.055):
                if d < best_d:
                    best_d = d
                    best = rec
        # If same non-generic label exists and was recently moved/gone, reuse it
        if best is None and not is_generic:
            for rec in self.objects.values():
                if _norm_label(rec.label) == norm and rec.status in ("moved", "gone", "held"):
                    return rec
        return best

    def observe_object(
        self,
        label: str,
        xyz: list[float] | tuple[float, float, float] | np.ndarray,
        *,
        top_z: float | None = None,
        size: list[float] | tuple[float, float, float] | np.ndarray | None = None,
        step: int = 0,
        kf_id: int | None = None,
    ) -> ObjectRecord:
        pos = [round(float(v), 4) for v in xyz[:3]]
        sz = [round(float(v), 4) for v in size[:3]] if size is not None else None
        tz = round(float(top_z), 4) if top_z is not None else None

        rec = self._match_object(label, pos)
        if rec is None:
            norm = _norm_label(label) or "object"
            if norm.startswith("at ("):
                norm = "object"
            cnt = self._label_counts.get(norm, 0) + 1
            self._label_counts[norm] = cnt
            obj_id = norm if cnt == 1 else f"{norm} #{cnt}"
            rec = ObjectRecord(
                obj_id=obj_id,
                label=label,
                xyz=pos,
                start_xyz=list(pos),
                top_z=tz,
                size=sz,
                status="visible",
                last_seen_turn=self.current_turn,
                last_seen_step=int(step),
                obs_count=1,
                best_kf_id=kf_id,
            )
            self.objects[obj_id] = rec
        else:
            # Upgrade generic label if a semantic name is now known
            if _norm_label(rec.label).startswith("at (") and not _norm_label(label).startswith("at ("):
                rec.label = label
            # Smooth update if close, snap if moved > 4 cm
            if _dist3(rec.xyz, pos) > 0.04:
                rec.xyz = pos
            else:
                rec.xyz = [round(0.35 * old + 0.65 * new, 4) for old, new in zip(rec.xyz, pos)]
            if tz is not None:
                rec.top_z = tz
            if sz is not None:
                rec.size = sz
            rec.last_seen_turn = self.current_turn
            rec.last_seen_step = int(step)
            rec.obs_count += 1
            if kf_id is not None:
                rec.best_kf_id = kf_id
            if rec.obj_id != self.held_obj_id:
                rec.status = "moved" if _dist3(rec.xyz, rec.start_xyz) > 0.03 else "visible"
        return rec

    def update_visibility_from_depth(
        self,
        pose_c2w_gl: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        depth: np.ndarray,
        robot_mask: np.ndarray | None,
        step: int,
    ) -> None:
        """Object-level Free-Space Visibility Check: detect moved/gone or occluded objects."""
        if not self.objects or depth is None or depth.size == 0:
            return
        H, W = depth.shape[:2]
        w2c = _gl_pose_to_cv_w2c(pose_c2w_gl)
        for rec in self.objects.values():
            if rec.obj_id == self.held_obj_id:
                rec.status = "held"
                continue
            p_h = np.array([rec.xyz[0], rec.xyz[1], rec.xyz[2], 1.0], dtype=np.float64)
            pc = w2c @ p_h
            z = float(pc[2])
            if z <= 0.06:
                continue
            u = int(round(fx * pc[0] / z + cx))
            v = int(round(fy * pc[1] / z + cy))
            if not (4 <= u < W - 4 and 4 <= v < H - 4):
                continue
            if robot_mask is not None and bool(robot_mask[v, u]):
                if rec.status == "visible":
                    rec.status = "occluded"
                continue
            patch = depth[v - 2 : v + 3, u - 2 : u + 3]
            valid_d = patch[np.isfinite(patch) & (patch > 0.05)]
            if valid_d.size == 0:
                continue
            d_obs = float(np.median(valid_d))
            # Free-space violation: camera ray now passes > 4.5 cm BEHIND stored object center
            if z < d_obs - 0.045:
                rec.status = "gone"
            elif z > d_obs + 0.045:
                rec.status = "occluded"
            else:
                rec.status = "moved" if _dist3(rec.xyz, rec.start_xyz) > 0.03 else "visible"
                rec.last_seen_step = int(step)

    # ------------------------------------------------------------------
    # 3. Episodic Action-Progress Memory
    # ------------------------------------------------------------------
    def _nearest_object(self, xyz: list[float] | np.ndarray, max_dist: float = 0.14) -> ObjectRecord | None:
        best, best_d = None, max_dist
        for rec in self.objects.values():
            d = _dist3(rec.xyz, xyz)
            if d < best_d:
                best_d = d
                best = rec
        return best

    def record_grasp(self, tcp_xyz: list[float] | np.ndarray, step: int, holding: bool) -> None:
        pos = [round(float(v), 3) for v in tcp_xyz[:3]]
        if holding:
            near = self._nearest_object(pos, max_dist=0.15)
            if near is not None:
                self.held_obj_id = near.obj_id
                near.status = "held"
                near.xyz = list(pos)
                label = near.obj_id
            else:
                label = "object"
            self._append_event(step, "grasp", f"grasped {label} at ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")
        else:
            self._append_event(step, "grasp", f"closed gripper at ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}) (holding nothing)")

    def record_release(self, tcp_xyz: list[float] | np.ndarray, step: int, was_holding: bool) -> None:
        pos = [round(float(v), 3) for v in tcp_xyz[:3]]
        if not was_holding:
            return
        if self.held_obj_id and self.held_obj_id in self.objects:
            rec = self.objects[self.held_obj_id]
            rec.xyz = list(pos)
            rec.status = "moved" if _dist3(rec.xyz, rec.start_xyz) > 0.03 else "visible"
            rec.last_seen_turn = self.current_turn
            rec.last_seen_step = int(step)
            label = rec.obj_id
            # Check if placed near a container/target object
            dest = None
            best_d = 0.16
            for other in self.objects.values():
                if other.obj_id == rec.obj_id:
                    continue
                d_xy = math.hypot(other.xyz[0] - pos[0], other.xyz[1] - pos[1])
                if d_xy < best_d:
                    best_d = d_xy
                    dest = other.obj_id
            self.held_obj_id = None
            dest_str = f" on/in {dest}" if dest else ""
            self._append_event(
                step, "release", f"placed {label}{dest_str} at ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})"
            )
        else:
            self.held_obj_id = None
            self._append_event(step, "release", f"placed held object at ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")

    def _append_event(self, step: int, kind: str, text: str) -> None:
        self.events.append(EpisodicEvent(turn=self.current_turn, step=int(step), kind=kind, text=text))
        if len(self.events) > self.max_events:
            self.events = self.events[-self.max_events :]

    # ------------------------------------------------------------------
    # 4. Formatting for VLM Injection & robot.recall()
    # ------------------------------------------------------------------
    def spatial_lines(self, name: str | None = None) -> list[str]:
        recs = list(self.objects.values())
        if name:
            key = _norm_label(name)
            matched = [r for r in recs if key in _norm_label(r.obj_id) or key in _norm_label(r.label)]
            recs = matched or recs
        lines = []
        for r in recs:
            x, y, z = r.xyz
            parts = [f"{r.obj_id} at ({x:.3f}, {y:.3f}, {z:.3f})"]
            if r.top_z is not None:
                parts.append(f"top={r.top_z:.3f}")
            parts.append(f"status={r.status}")
            if _dist3(r.xyz, r.start_xyz) > 0.03:
                sx, sy, sz = r.start_xyz
                parts.append(f"moved from ({sx:.3f}, {sy:.3f}, {sz:.3f})")
            parts.append(f"t={r.last_seen_turn}")
            lines.append(", ".join(parts))
        return lines

    def episodic_lines(self) -> list[str]:
        lines = [f"Turn {e.turn}: {e.text}" for e in self.events]
        if self.held_obj_id:
            lines.append(f"Currently holding: {self.held_obj_id}")
        return lines

    def format_spatial_note(self) -> str | None:
        lines = self.spatial_lines()
        if not lines:
            return None
        return (
            "[3D Spatial Memory] Tracked objects from prior observations (arm frame, metres; "
            "persists even when occluded or out of history):\n- "
            + "\n- ".join(lines)
        )

    def format_episodic_note(self) -> str | None:
        lines = self.episodic_lines()
        if not lines:
            return None
        return (
            "[Episodic Action Memory] Completed grasps/placements so far (do NOT redo completed sub-tasks):\n- "
            + "\n- ".join(lines)
        )

    def format_dual_note(self) -> str | None:
        parts = [p for p in (self.format_spatial_note(), self.format_episodic_note()) if p]
        return "\n\n".join(parts) if parts else None

    # ------------------------------------------------------------------
    # 5. Visual Memory Rendering: Annotated Keyframe + Top-Down BEV (Set-of-Mark)
    # ------------------------------------------------------------------
    def annotate_keyframe(self, kf: KeyframeRecord) -> tuple[np.ndarray, list[str]]:
        """Project tracked 3D objects onto a real historical keyframe with Set-of-Mark badges."""
        from PIL import Image, ImageDraw

        im = Image.fromarray(kf.image.copy())
        draw = ImageDraw.Draw(im)
        H, W = kf.image.shape[:2]
        fx = fy = float(kf.focal)
        cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
        w2c = _gl_pose_to_cv_w2c(kf.pose)

        status_colors = {
            "visible": (46, 204, 113),
            "moved": (52, 199, 235),
            "occluded": (241, 196, 15),
            "held": (214, 93, 177),
            "gone": (231, 76, 60),
        }
        legend: list[str] = []
        for idx, rec in enumerate(self.objects.values(), start=1):
            p_h = np.array([rec.xyz[0], rec.xyz[1], rec.xyz[2], 1.0], dtype=np.float64)
            pc = w2c @ p_h
            z = float(pc[2])
            if z <= 0.05:
                continue
            u = int(round(fx * pc[0] / z + cx))
            v = int(round(fy * pc[1] / z + cy))
            if not (8 <= u < W - 8 and 8 <= v < H - 8):
                continue
            col = status_colors.get(rec.status, (255, 255, 255))
            r = 12
            draw.ellipse([u - r, v - r, u + r, v + r], fill=col, outline=(10, 10, 10), width=2)
            draw.text((u - 4, v - 6), str(idx), fill=(10, 10, 10))
            tag = f"[{idx}] {rec.obj_id} ({rec.status})"
            draw.rectangle([u + 14, v - 9, u + 18 + 6 * len(tag), v + 9], fill=(15, 18, 26))
            draw.text((u + 16, v - 6), tag, fill=(240, 248, 255))
            legend.append(f"[{idx}] {rec.obj_id} at ({rec.xyz[0]:.3f}, {rec.xyz[1]:.3f}, {rec.xyz[2]:.3f}) [{rec.status}]")
        return np.asarray(im, dtype=np.uint8), legend

    def render_bev(
        self,
        *,
        x_range: tuple[float, float] = (0.15, 0.90),
        y_range: tuple[float, float] = (-0.45, 0.45),
        size: int = 512,
        annotate: bool = True,
    ) -> tuple[np.ndarray, list[str]]:
        """Fuse multi-view keyframe point clouds into an orthographic Top-Down BEV map + Set-of-Mark IDs."""
        from PIL import Image, ImageDraw

        x0, x1 = x_range
        y0, y1 = y_range
        canvas = np.full((size, size, 3), 18, dtype=np.uint8)
        z_buf = np.full((size, size), -1e9, dtype=np.float32)

        for kf in self.keyframes:
            if kf.depth_small is None or kf.rgb_small is None:
                continue
            d = kf.depth_small.astype(np.float32)
            rgb = kf.rgb_small
            hs, ws = d.shape[:2]
            H, W = kf.image.shape[:2]
            sx, sy = ws / float(W), hs / float(H)
            fx, fy = float(kf.focal) * sx, float(kf.focal) * sy
            cx, cy = (ws - 1) / 2.0, (hs - 1) / 2.0

            valid = np.isfinite(d) & (d > 0.05) & (d < 2.2)
            if kf.robot_small is not None:
                valid &= ~kf.robot_small
            if not np.any(valid):
                continue

            vv, uu = np.where(valid)
            zv = d[vv, uu]
            # OpenGL camera coordinates: x right, y up, -z forward
            xc = (uu.astype(np.float32) - cx) / fx * zv
            yc = -(vv.astype(np.float32) - cy) / fy * zv
            zc = -zv
            pts_c = np.stack([xc, yc, zc], axis=-1)
            R = kf.pose[:3, :3].astype(np.float32)
            t = kf.pose[:3, 3].astype(np.float32)
            pts_w = pts_c @ R.T + t[None, :]

            in_box = (
                (pts_w[:, 0] >= x0) & (pts_w[:, 0] < x1)
                & (pts_w[:, 1] >= y0) & (pts_w[:, 1] < y1)
                & (pts_w[:, 2] >= -0.05) & (pts_w[:, 2] <= 0.45)
            )
            if not np.any(in_box):
                continue
            pw = pts_w[in_box]
            cols = rgb[vv[in_box], uu[in_box]]
            # Map world (x forward -> row top-to-bottom reversed so +x is up; y left-to-right -> col)
            gx = ((x1 - pw[:, 0]) / (x1 - x0) * (size - 1)).astype(np.int32)
            gy = ((y1 - pw[:, 1]) / (y1 - y0) * (size - 1)).astype(np.int32)
            # Painter's algorithm sorted by ascending z so top-most surface wins
            order = np.argsort(pw[:, 2])
            gx, gy, pz, cols = gx[order], gy[order], pw[order, 2], cols[order]
            # Splat 3x3 pixel footprint to fill sparse gaps cleanly
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    rx = np.clip(gx + dx, 0, size - 1)
                    ry = np.clip(gy + dy, 0, size - 1)
                    better = pz > z_buf[rx, ry]
                    z_buf[rx[better], ry[better]] = pz[better]
                    canvas[rx[better], ry[better]] = cols[better]

        im = Image.fromarray(canvas)
        draw = ImageDraw.Draw(im)
        # Subtle metric grid every 0.15 m
        for xv in np.arange(0.20, 0.90, 0.15):
            r_px = int((x1 - xv) / (x1 - x0) * (size - 1))
            draw.line([(0, r_px), (size, r_px)], fill=(45, 50, 62), width=1)
            draw.text((4, max(2, r_px - 11)), f"x={xv:.2f}", fill=(140, 155, 175))
        for yv in np.arange(-0.30, 0.45, 0.15):
            c_px = int((y1 - yv) / (y1 - y0) * (size - 1))
            draw.line([(c_px, 0), (c_px, size)], fill=(45, 50, 62), width=1)
            draw.text((min(size - 48, c_px + 3), size - 14), f"y={yv:+.2f}", fill=(140, 155, 175))

        legend: list[str] = []
        if annotate:
            status_colors = {
                "visible": (46, 204, 113),
                "moved": (52, 199, 235),
                "occluded": (241, 196, 15),
                "held": (214, 93, 177),
                "gone": (231, 76, 60),
            }
            for idx, rec in enumerate(self.objects.values(), start=1):
                ox, oy, oz = rec.xyz
                if not (x0 <= ox <= x1 and y0 <= oy <= y1):
                    continue
                r_px = int((x1 - ox) / (x1 - x0) * (size - 1))
                c_px = int((y1 - oy) / (y1 - y0) * (size - 1))
                col = status_colors.get(rec.status, (255, 255, 255))
                rad = 11
                draw.ellipse([c_px - rad, r_px - rad, c_px + rad, r_px + rad], fill=col, outline=(10, 10, 10), width=2)
                draw.text((c_px - 3, r_px - 5), str(idx), fill=(10, 10, 10))
                tag = f"[{idx}] {rec.obj_id}"
                tx = min(size - 6 * len(tag) - 6, c_px + 13)
                ty = max(4, r_px - 8)
                draw.rectangle([tx - 2, ty - 1, tx + 6 * len(tag) + 2, ty + 11], fill=(15, 18, 26))
                draw.text((tx, ty), tag, fill=(240, 248, 255))
                legend.append(f"[{idx}] {rec.obj_id} at ({ox:.3f}, {oy:.3f}, {oz:.3f}) [{rec.status}]")
        return np.asarray(im, dtype=np.uint8), legend
