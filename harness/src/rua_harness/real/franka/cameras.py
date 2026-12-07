"""Isolated ZED SDK process and calibrated RGB-D observations."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from multiprocessing.connection import Connection

import numpy as np
from scipy.spatial.transform import Rotation

from ...vision.cameras import Camera
from ...vision.rgbd import DepthView
from ...vision.wrist_image import rotate_rgbd_180
from .controller import transform
from ...runtime.timing import timed, timed_method


class ZedSource:
    def __init__(self, config, *, log_dir, rgb_only=False, wrist_rotate_180=False):
        self.config = config
        self.proc = self.conn = self.logfile = None
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.logfile = (log_dir / "zed-worker.log").open("ab")
        a, b = socket.socketpair()
        self.conn = Connection(a.detach())
        record_video = (not rgb_only) and os.environ.get("RUA_HARNESS_FRANKA_RECORD_VIDEO", "0").lower() in ("1", "true", "yes")
        self.recording_video = record_video
        record_args = []
        if record_video:
            record_fps = str(int(os.environ.get("RUA_HARNESS_FRANKA_RECORD_FPS", "15")))
            record_args = [
                "--record-dir", str(log_dir / "videos"),
                "--record-fps", record_fps,
                *(["--wrist-rotate-180"] if wrist_rotate_180 else []),
                "--roles", *[f"{c['serial']}:{c['role']}" for c in config["cameras"]],
            ]
        try:
            self.proc = subprocess.Popen(
                [config["camera_python"], str(Path(__file__).with_name("zed_worker.py")),
                 "--depth-mode", config.get("camera_depth_mode", "PERFORMANCE"),
                 "--confidence-threshold", str(config.get("camera_confidence_threshold", 50)),
                 *(["--rgb-only"] if rgb_only else []),
                 *record_args,
                 "--fd", str(b.fileno()), "--serials", *[str(c["serial"]) for c in config["cameras"]]],
                pass_fds=[b.fileno()], stdin=subprocess.DEVNULL, stdout=self.logfile, stderr=self.logfile)
        except BaseException:
            self.close()
            raise
        finally:
            b.close()

    def capture(self, serial):
        self.conn.send_bytes(json.dumps({"serial": int(serial)}).encode())
        if not self.conn.poll(30):
            self.close()
            raise TimeoutError("ZED worker timed out; inspect zed-worker.log")
        message = self.conn.recv_bytes(20 << 20)
        if message[:1] == b"E":
            raise RuntimeError(message[1:].decode())
        if message[:1] != b"N":
            raise RuntimeError("Invalid ZED worker packet")
        with np.load(io.BytesIO(message[1:]), allow_pickle=False) as packet:
            return {k: packet[k].copy() for k in packet.files}

    def close(self):
        if self.conn is not None:
            try:
                self.conn.send_bytes(b'{"close":true}')
            except (OSError, EOFError):
                pass
            self.conn.close()
            self.conn = None
        if self.proc is not None:
            try:
                self.proc.wait(timeout=12 if getattr(self, "recording_video", False) else 3)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=3)
            self.proc = None
        if self.logfile is not None:
            self.logfile.close()
            self.logfile = None


class CalibratedCameras:
    def __init__(self, config, source, controller, *, log=lambda e: None, sim2real=False, wrist_rotate_180=False):
        self.source, self.controller, self.log = source, controller, log
        self.external = 'over_shoulder' if sim2real else 'head'
        self.sim2real = sim2real
        self.wrist_rotate_180 = bool(wrist_rotate_180)
        self.expected_depth_mode = config.get('camera_depth_mode')
        self.models = {(self.external if c["role"] == "external" else "wrist"): c for c in config["cameras"]}
        if set(self.models) != {self.external, "wrist"} or len(config["cameras"]) != 2:
            raise ValueError("Provide exactly one external and one wrist camera")
        self.cache, self.meta = {}, {}
        self.last_timestamp = {}
        for name, c in self.models.items():
            if c["view"] != "LEFT rectified" or c["translation_units"] != "meters":
                raise ValueError("This adapter requires rectified left-eye calibration in metres")
            transform(c["transform"])
            expected = "T_base_camera" if name == self.external else "T_flange_camera"
            if c["transform_name"] != expected:
                raise ValueError(f"{name} requires {expected}")

    def name(self, name):
        aliases = {"head": self.external, "external": self.external, "third_person": self.external, "hand": "wrist"}
        name = aliases.get(name, name)
        if name not in self.models:
            raise ValueError("Camera must be head/external or wrist")
        return name

    @timed_method("camera_refresh")
    def refresh(self, names, *, step=0):
        for requested in dict.fromkeys(names):
            name = self.name(requested)
            c = self.models[name]
            before = self.controller.snapshot(idle=True)
            with timed(self.log, "camera_capture", name, cam=name):
                packet = self.source.capture(c["serial"])
            depth_mode = str(np.asarray(packet.get('depth_mode', 'unknown')).item())
            if self.expected_depth_mode is not None and depth_mode != self.expected_depth_mode:
                raise ValueError('Live ZED depth mode differs from configured mode; no geometry accepted')
            after = self.controller.snapshot(idle=True)
            delta = np.linalg.norm(before["base_T_flange"][:3, 3] - after["base_T_flange"][:3, 3])
            angle = (Rotation.from_matrix(before["base_T_flange"][:3, :3]) *
                     Rotation.from_matrix(after["base_T_flange"][:3, :3]).inv()).magnitude()
            if delta > .0005 or angle > .003:
                raise RuntimeError("Arm moved during camera capture; no synchronized pose available")
            rgb, depth, k = packet["rgb"], packet["depth"], np.asarray(packet["K"], float)
            width, height = c["image_size"]
            if rgb.shape != (height, width, 3) or depth.shape != (height, width) or rgb.dtype != np.uint8:
                raise ValueError("Unexpected RGB-D image shape or type")
            if not np.allclose(k, c["K"], atol=.05, rtol=0):
                raise ValueError("Live SDK intrinsics differ from saved calibration; revalidate calibration")
            timestamp = int(packet["timestamp_ns"])
            if timestamp <= self.last_timestamp.get(name, 0):
                raise RuntimeError("ZED returned a repeated/old frame")
            self.last_timestamp[name] = timestamp
            pose = transform(c["transform"])
            if name == "wrist":
                pose = after["base_T_flange"] @ pose
            if self.sim2real:
                rgb, depth, k = resize_observation(rgb, depth, k)
                height, width = depth.shape
            if name == "wrist" and self.wrist_rotate_180:
                rgb, depth, k, pose = rotate_rgbd_180(rgb, depth, k, pose)
            camera = Camera.from_cv(name, k, pose, width, height)
            self.cache[name] = DepthView(name, rgb, depth.astype(np.float32), camera,
                                         np.zeros(depth.shape, bool), step=step, frame_id=f"{c['serial']}:{timestamp}")
            self.meta[name] = {"serial": c["serial"], "frame_id": self.cache[name].frame_id,
                               "timestamp_ns": timestamp, "K": k.tolist(), "T_base_camera_cv": pose.tolist(),
                               "robot_sequence_before": before["packet"]["robot"]["timestamps"]["sequence"],
                               "robot_sequence_after": after["packet"]["robot"]["timestamps"]["sequence"],
                               "capture_pose_delta_m": float(delta), "captured_monotonic": time.monotonic(),
                               "depth_valid_fraction": float(np.mean(np.isfinite(depth) & (depth > 0))),
                               "depth_mode": depth_mode,
                               "confidence_threshold": (int(packet['confidence_threshold'])
                                                        if 'confidence_threshold' in packet else None),
                               "observation_rotation_degrees": 180 if (name == "wrist" and self.wrist_rotate_180) else 0,
                               "synchronization": "Stationary before/after pose check; not hardware synchronized",
                               "robot_mask_available": False}
            self.log({"kind": "franka_camera", "camera": name, **self.meta[name]})
        return {self.name(n): self.cache[self.name(n)] for n in names}

    def cached(self, names):
        names = [self.name(n) for n in names]
        missing = [n for n in names if n not in self.cache]
        if missing:
            self.refresh(missing)
        return {n: self.cache[n] for n in names}

    def invalidate(self):
        self.cache.clear()
        self.meta.clear()

    def close(self):
        self.source.close()


def resize_observation(rgb, depth, k):
    """Match RoboLab's 640x360 images and half-pixel projection convention."""
    from PIL import Image

    size = (640, 360)
    h, w = depth.shape
    sx, sy = size[0] / w, size[1] / h
    scaled = np.asarray(k, float).copy()
    scaled[0, 0] *= sx
    scaled[1, 1] *= sy
    scaled[0, 2] = (scaled[0, 2] + .5) * sx - .5
    scaled[1, 2] = (scaled[1, 2] + .5) * sy - .5
    rgb = np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR))
    depth = np.asarray(Image.fromarray(depth.astype(np.float32)).resize(size, Image.Resampling.NEAREST)).copy()
    depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
    return rgb, depth, scaled
