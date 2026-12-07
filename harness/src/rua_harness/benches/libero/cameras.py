"""Calibrated FR3 optics in LIBERO. CV extrinsics, exact K, native image size."""
from __future__ import annotations

import hashlib
import copy
import json
import os
from pathlib import Path
import numpy as np

DEFAULT_CONFIG = Path(__file__).resolve().parents[4] / "config/libero.fr3.cameras.json"
CV_TO_GL = np.diag([1., -1., -1., 1.])


def mirror_external(pose):
    """Mirror the mount across base x-z, retaining a proper optical rotation."""
    reflection = np.diag([1., -1., 1., 1.])
    optical_horizontal = np.diag([-1., 1., 1., 1.])
    return reflection @ np.asarray(pose, float) @ optical_horizontal


def select_view(task, seed, mode, camera_seed):
    if mode in ("front", "right", "left"):
        return mode
    if mode != "random":
        raise ValueError("RUA_HARNESS_LIBERO_CAMERA_VIEW must be front, right, left or random")
    # Separate stream: no effect on object placement or the global numpy RNG.
    # Equal task/trial/camera seeds give matched views across embodiments and GRPO siblings.
    digest = hashlib.sha256(f"{camera_seed}:{task}:{seed}".encode()).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest[:16], "little")))
    return rng.choice(("front", "right", "left")).item()


def load_calibration(path=None):
    path = path if path is not None else os.environ.get("RUA_HARNESS_LIBERO_CAMERA_CONFIG", str(DEFAULT_CONFIG))
    if path == "native":
        return None
    raw = Path(path).read_bytes()
    config = json.loads(raw)
    records = {c["role"]: c for c in config["cameras"]}
    if set(records) != {"external", "wrist"} or len(config["cameras"]) != 2:
        raise ValueError("Expected exactly external and wrist camera calibration")
    for role, c in records.items():
        t, k = np.asarray(c["transform"], float), np.asarray(c["K"], float)
        if c["transform_name"] != ("T_base_camera" if role == "external" else "T_flange_camera"):
            raise ValueError("Camera calibration reference frame mismatch")
        if c["view"] != "LEFT rectified" or c["translation_units"] != "meters":
            raise ValueError("Expected rectified optical calibration in meters")
        if t.shape != (4, 4) or k.shape != (3, 3) or not np.isfinite(t).all() or not np.isfinite(k).all():
            raise ValueError("Invalid camera matrix")
        if not (np.allclose(t[3], [0, 0, 0, 1]) and np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
                and np.isclose(np.linalg.det(t[:3, :3]), 1)):
            raise ValueError("Extrinsics must be rigid camera-to-mount transforms")
        if k[0, 0] <= 0 or k[1, 1] <= 0 or k[0, 1] != 0 or k[1, 0] != 0 or not np.allclose(k[2], [0, 0, 1]):
            raise ValueError("Expected positive focal lengths and zero skew")
        if len(c["image_size"]) != 2 or any(int(v) != v or v < 1 for v in c["image_size"]):
            raise ValueError("Invalid width/height")
    return {"path": str(Path(path).resolve()), "sha256": hashlib.sha256(raw).hexdigest(),
            "cameras": {"agentview": records["external"], "wrist": records["wrist"]}}


def flange_world(sim):
    # The hand body contains the fixed hand/gripper rotation. Flange axes are
    # link7 axes at the hand's mounting-plane origin, before that rotation.
    hand = sim.model.body("robot0_right_hand").id
    parent = int(sim.model.body_parentid[hand])
    if sim.model.body(parent).name != "robot0_link7":
        raise ValueError("Unexpected Panda flange hierarchy")
    pose = np.eye(4)
    pose[:3, :3] = sim.data.xmat[parent].reshape(3, 3)
    pose[:3, 3] = sim.data.xpos[parent] + pose[:3, :3] @ sim.model.body_pos[hand]
    return pose


def set_gl_camera(renderer, pose_cv, k, width, height):
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    for gl in renderer.scene.camera:
        gl.pos[:] = pose_cv[:3, 3]
        gl.forward[:] = pose_cv[:3, 2]
        gl.up[:] = -pose_cv[:3, 1]
        near = float(gl.frustum_near)
        gl.frustum_center = ((width - 1) / 2 - cx) * near / fx
        gl.frustum_bottom = -(height - .5 - cy) * near / fy
        gl.frustum_top = (cy + .5) * near / fy
        # MuJoCo 3.3 uses half-width here; pixel centres have integer coordinates.
        gl.frustum_width = .5 * width * near / fx


class CalibratedCameras:
    def __init__(self, sim, calibration, seed=0, mode=None, camera_seed=None):
        self.sim, self.calibration = sim, copy.deepcopy(calibration)
        self.renderers = {}
        mode = mode if mode is not None else os.environ.get("RUA_HARNESS_LIBERO_CAMERA_VIEW", "right")
        camera_seed = int(camera_seed if camera_seed is not None else os.environ.get("RUA_HARNESS_LIBERO_CAMERA_SEED", "0"))
        selected = select_view(sim.task, seed, mode, camera_seed)
        external = self.calibration["cameras"]["agentview"]
        if selected == "left":
            external["transform"] = mirror_external(external["transform"]).tolist()
        elif selected == "front":
            # Preserve the benchmark's external camera pose, but use calibrated K and size.
            idx = sim.cam_ids["agentview"]
            native = np.eye(4)
            native[:3, :3] = sim.data.cam_xmat[idx].reshape(3, 3)
            native[:3, 3] = sim.data.cam_xpos[idx]
            external["transform"] = (np.linalg.inv(sim.body_world("robot0_link0")) @ native @ CV_TO_GL).tolist()
        if sim.profile == "libero_robotiq" and sim.embodiment == "panda":
            # The standard Panda's hand-mounted camera already looks along its fingers.
            # Move the mounting to the opposite side of the hand (180 degrees about
            # flange z), including its position. Keep the supplied K and resolution.
            # This is a rigid mount, NOT an image flip or a world-stabilized camera.
            wrist = self.calibration["cameras"]["wrist"]
            idx = sim.cam_ids["wrist"]
            native = np.eye(4)
            native[:3, :3] = sim.data.cam_xmat[idx].reshape(3, 3)
            native[:3, 3] = sim.data.cam_xpos[idx]
            opposite = np.diag([-1., -1., 1., 1.])
            mount = opposite @ np.linalg.inv(flange_world(sim)) @ native @ CV_TO_GL
            wrist["source_transform"] = wrist["transform"]
            wrist["transform"] = mount.tolist()
            wrist["pose_source"] = "Panda native hand camera mount rotated 180 degrees about flange z"
            wrist["mount_variant"] = "panda_hand_parallel_v1"
        self.calibration["selection"] = {"mode": mode, "view": selected, "camera_seed": camera_seed,
                                         "task": sim.task, "trial_seed": int(seed),
                                         "algorithm": "sha256-task-trial-pcg64-v1"}
        external["pose_source"] = {"front": "native LIBERO agentview pose", "right": "supplied FR3 extrinsics",
                                   "left": "base x-z reflection of supplied right camera"}[selected]

    def pose_cv(self, cam):
        c = self.calibration["cameras"][cam]
        mount = self.sim.body_world("robot0_link0") if cam == "agentview" else flange_world(self.sim)
        return mount @ np.asarray(c["transform"], float)

    def camera(self, cam):
        c = self.calibration["cameras"][cam]
        w, h = c["image_size"]
        k = np.asarray(c["K"], float)
        return {"pose": self.sim.to_start @ self.pose_cv(cam) @ CV_TO_GL,
                "k": k.copy(), "focal": float(k[0, 0]), "width": w, "height": h}

    def scene(self, cam):
        import mujoco
        w, h = self.calibration["cameras"][cam]["image_size"]
        if (w, h) not in self.renderers:
            self.sim.model.vis.global_.offwidth = max(w, self.sim.model.vis.global_.offwidth)
            self.sim.model.vis.global_.offheight = max(h, self.sim.model.vis.global_.offheight)
            self.renderers[w, h] = mujoco.Renderer(self.sim.model, height=h, width=w)
        renderer = self.renderers[w, h]
        options = mujoco.MjvOption()
        options.geomgroup[0], options.geomgroup[1] = 0, 1
        renderer.update_scene(self.sim.data, camera=self.sim.cam_ids[cam], scene_option=options)
        set_gl_camera(renderer, self.pose_cv(cam), np.asarray(self.calibration["cameras"][cam]["K"]), w, h)
        return renderer

    def observe(self, cams, robot_mask):
        import mujoco
        out = {"step": self.sim.steps, "images": {}, "depth": {}, "robot": {}, "cameras": {}}
        for cam in cams:
            renderer = self.scene(cam)
            out["images"][cam] = renderer.render().copy()
            renderer.enable_depth_rendering()
            try:
                depth = renderer.render().copy()
            finally:
                renderer.disable_depth_rendering()
            if not np.isfinite(depth).all() or not np.any(depth > 0):
                raise RuntimeError(f"Invalid calibrated depth: {cam}")
            out["depth"][cam] = depth.astype(np.float32)
            if robot_mask:
                renderer.enable_segmentation_rendering()
                try:
                    seg = renderer.render()
                    out["robot"][cam] = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[..., 0], self.sim.robot_geoms)
                finally:
                    renderer.disable_segmentation_rendering()
            out["cameras"][cam] = self.camera(cam)
        out["proprio"] = self.sim.proprio()
        return out

    def close(self):
        for renderer in self.renderers.values():
            renderer.close()
        self.renderers.clear()
