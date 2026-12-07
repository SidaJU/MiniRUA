"""DROID embodiment for LIBERO, using robosuite's native 2F-85 collision meshes.

RoboLab droid.py / flattened USD at dc3383888b7279b4256312268a35a5f9046c44d3.
The USD base has +x toward the fingers; the native MJCF base has +z there.
After this basis conversion the mounting transform is a translation of
18.174 mm along the flange, with no rotation. Physics remains MuJoCo.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from itertools import combinations
import numpy as np

ARM_Q = np.pi * np.array([0, -.2, 0, -.8, 0, .6, 0])
PADS = tuple(f"gripper0_right_{side}_fingerpad_collision" for side in ("left", "right"))
HAND = "gripper0_right_robotiq_85_adapter_link"


def register():
    from robosuite.models.grippers import GRIPPER_MAPPING, Robotiq85Gripper

    if "DroidRobotiq85" in GRIPPER_MAPPING:
        return

    class DroidRobotiq85(Robotiq85Gripper):
        def __init__(self, idn=0):
            super().__init__(idn=idn)
            root = self.worldbody.find("body")
            # Panda's hand has -45 degrees about flange z; undo it at the adapter.
            root.set("quat", "0.9238795325 0 0 0.3826834324")
            root.set("pos", "0 0 0.0181740224")
            # RoboLab /panda/panda_link8/gripper_adapter: diameter 75 mm,
            # thickness 18 mm, centred 9 mm forward of the flange. Its USD
            # primitive belongs to the arm, so importing only the Robotiq mesh
            # misses it. Express it in this fixed gripper root without moving
            # the gripper, TCP or calibrated flange camera. Keep body inertia.
            adapter = dict(type="cylinder", size="0.0375 0.009",
                           pos="0 0 -0.0091740224", mass="0")
            ET.SubElement(root, "geom", **adapter, name=self.naming_prefix + "mount_adapter_visual",
                          group="1", contype="0", conaffinity="0", rgba="0.55 0.55 0.55 1")
            ET.SubElement(root, "geom", **adapter, name=self.naming_prefix + "mount_adapter_collision",
                          group="0", contype="1", conaffinity="1")
            eef = next(b for b in root.iter("body") if b.get("name", "").endswith("_eef"))
            eef.set("pos", "0 0 0.131")
            eef.set("quat", "0.7071067812 0 0 0.7071067812")
            # Rigid parallelogram coupling: the stock soft tendons leave passive
            # joints free to collapse. Match the physical 2F-85 mimic linkage.
            for child in list(self.tendon):
                self.tendon.remove(child)
            for side, master in (("left", "finger_joint"), ("right", "right_outer_knuckle_joint")):
                for suffix, sign in (("inner_finger_joint", -1), ("inner_knuckle_joint", 1)):
                    ET.SubElement(self.equality, "joint", joint1=self.naming_prefix + side + "_" + suffix,
                                  joint2=self.naming_prefix + master, polycoef=f"0 {sign} 0 0 0",
                                  solref="0.002 1")
            ET.SubElement(self.equality, "joint", joint1=self.naming_prefix + "right_outer_knuckle_joint",
                          joint2=self.naming_prefix + "finger_joint", polycoef="0 1 0 0 0", solref="0.002 1")
            for joint in root.iter("joint"):
                joint.set("damping", "0.1")
            # The linkage meshes overlap at their pivots. Exclude internal
            # mechanism contacts; collisions with scene objects remain enabled.
            bodies = [b.get("name") for b in root.iter("body") if b.find("geom") is not None]
            for left, right in combinations(bodies, 2):
                ET.SubElement(self.contact, "exclude", body1=left, body2=right)
            for constraint in self.equality:
                constraint.set("solimp", "0.9999 0.9999 0.001")

        @property
        def init_qpos(self):
            return np.zeros(6)

    GRIPPER_MAPPING["DroidRobotiq85"] = DroidRobotiq85


def restore_task_state(env, bddl, horizon, size, state, seed):
    """Load official state in the original model, then copy scene joints by name.

    Never reinterpret Panda's flattened state as a Robotiq state: nq differs.
    Robot and gripper joints instead start at RoboLab's published pose.
    """
    import mujoco
    from .sim import make

    source = make(bddl, horizon, size, embodiment="panda", render=False)
    try:
        source.seed(seed)
        source.reset()
        source.set_init_state(state)
        sm, sd = source.env.sim.model._model, source.env.sim.data._data
        dm, dd = env.env.sim.model._model, env.env.sim.data._data
        copied = []
        for j in range(dm.njnt):
            name = mujoco.mj_id2name(dm, mujoco.mjtObj.mjOBJ_JOINT, j)
            if name.startswith(("robot0_", "gripper0_", "mount0_")):
                continue
            sj = sm.joint(name).id
            if dm.jnt_type[j] != sm.jnt_type[sj]:
                raise RuntimeError(f"Scene joint changed type: {name}")
            nq, nv = {0: (7, 6), 1: (4, 3), 2: (1, 1), 3: (1, 1)}[int(dm.jnt_type[j])]
            dq, sq = int(dm.jnt_qposadr[j]), int(sm.jnt_qposadr[sj])
            dv, sv = int(dm.jnt_dofadr[j]), int(sm.jnt_dofadr[sj])
            dd.qpos[dq:dq+nq] = sd.qpos[sq:sq+nq]
            dd.qvel[dv:dv+nv] = sd.qvel[sv:sv+nv]
            copied.append(name)
        for i, q in enumerate(ARM_Q, 1):
            j = dm.joint(f"robot0_joint{i}").id
            dd.qpos[dm.jnt_qposadr[j]] = q
            dd.qvel[dm.jnt_dofadr[j]] = 0
        hand = dm.body("robot0_right_hand").id
        dm.body_pos[hand] = [0, 0, .107]
        dm.body_quat[hand] = [.9238795325, 0, 0, -.3826834324]
        # RoboLab's policy wrist_cam, not the baked-in USD wrist_camera.
        from scipy.spatial.transform import Rotation
        cam = dm.camera("robot0_eye_in_hand").id
        usd_from_native = np.array([[0., 0., 1.], [0., -1., 0.], [1., 0., 0.]])
        dm.cam_bodyid[cam] = dm.body(HAND).id
        dm.cam_pos[cam] = usd_from_native.T @ np.array([.011, -.031, -.074])
        usd_camera_rot = Rotation.from_quat([.570, .576, -.409, -.420]).as_matrix()
        dm.cam_quat[cam] = Rotation.from_matrix(usd_from_native.T @ usd_camera_rot).as_quat(scalar_first=True)
        dm.cam_fovy[cam] = np.degrees(2 * np.arctan(3.024 / (2 * 2.8)))
        dd.time = 0
        mujoco.mj_forward(dm, dd)
        env.env.robots[0].init_qpos = ARM_Q.copy()
        env.env.robots[0].reset(deterministic=True)
        # Robot.reset resets controller targets but may restore its default qpos.
        for i, q in enumerate(ARM_Q, 1):
            dd.qpos[dm.jnt_qposadr[dm.joint(f"robot0_joint{i}").id]] = q
        mujoco.mj_forward(dm, dd)
        for controller in env.env.robots[0].composite_controller.part_controllers.values():
            controller.update(force=True)
        env.env.robots[0].composite_controller.reset()
        return copied
    finally:
        source.close()


def pad_gap(sim):
    m, d = sim.model, sim.data
    ids = [m.geom(p).id for p in PADS]
    # Distance between inner faces, not between pad centres.
    return max(0., float(np.linalg.norm(d.geom_xpos[ids[0]] - d.geom_xpos[ids[1]]))
               - float(sum(m.geom_size[i, 1] for i in ids)))
