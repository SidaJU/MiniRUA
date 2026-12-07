"""Native simulator operations. Isaac/RoboLab imports happen only after Kit starts.

Uses Fast-RUA's pinned MotionController, not Fast-RUA's model-facing pose action schema.
The model still sees RuaHarness Python cells and the upstream ArmHost API.
"""
import json
import math
import os
from pathlib import Path

import numpy as np

from .geometry import camera_in_robot, hexa_pose, fast_rua_rotation, pose
from rua_harness.vision.wrist_image import rotate_rgbd_180
from .table_height import raise_workspace, sample_table_height

CAMERAS = {'over_shoulder': 'over_shoulder_left_camera', 'wrist': 'wrist_cam'}
RIGHT_CAMERAS = {**CAMERAS, 'over_shoulder': 'over_shoulder_right_camera'}
CAMERA_LAYOUTS = {'left': CAMERAS, 'right': RIGHT_CAMERAS, 'fr3': RIGHT_CAMERAS}
FINGER_STROKE_M = 0.085
# Conservative root-to-tool bound for the fixed-base DROID arm, including the gripper.
# Targets inside this bound still go through the native controller.
WORKSPACE_RADIUS_M = 1.5
JOINT_LIMIT_TOL_RAD = 0.01
# Ported from robolab_wrist180_harness_v5_fr3_limits_20261201.
# FR3 position limits, with an inward margin on both ends (radians).
FR3_JOINT_LIMIT_MARGIN_RAD = 0.005
FR3_JOINT_POS_LIMITS = {
    'panda_joint1': (-2.9007 + FR3_JOINT_LIMIT_MARGIN_RAD, 2.9007 - FR3_JOINT_LIMIT_MARGIN_RAD),
    'panda_joint2': (-1.8361 + FR3_JOINT_LIMIT_MARGIN_RAD, 1.8361 - FR3_JOINT_LIMIT_MARGIN_RAD),
    'panda_joint3': (-2.9007 + FR3_JOINT_LIMIT_MARGIN_RAD, 2.9007 - FR3_JOINT_LIMIT_MARGIN_RAD),
    'panda_joint4': (-3.0770 + FR3_JOINT_LIMIT_MARGIN_RAD, -0.1169 - FR3_JOINT_LIMIT_MARGIN_RAD),
    'panda_joint5': (-2.8763 + FR3_JOINT_LIMIT_MARGIN_RAD, 2.8763 - FR3_JOINT_LIMIT_MARGIN_RAD),
    'panda_joint6': (0.4398 + FR3_JOINT_LIMIT_MARGIN_RAD, 4.6216 - FR3_JOINT_LIMIT_MARGIN_RAD),
    'panda_joint7': (-3.0508 + FR3_JOINT_LIMIT_MARGIN_RAD, 3.0508 - FR3_JOINT_LIMIT_MARGIN_RAD),
}
HOME_JOINT_SPEED_RAD_S = 0.6
HOME_JOINT_TOL_RAD = 0.025
HOME_LIFT_CLEARANCE_M = 0.05
ARM_JOINTS = {f'panda_joint{number}': number for number in range(1, 8)}


class Refused(ValueError):
    pass


def enable_depth(cfg, camera_classes, with_depth, generate_image_obs, cameras=CAMERAS):
    """Keep native scene field order; only observation generation uses subclasses.

    Native registration excludes WristCameraCfg by identity because its prim is
    attached to the robot. Passing a subclass there spawns it before its parent.
    """
    for name in cameras.values():
        camera = getattr(cfg.scene, name)
        camera.data_types = list(dict.fromkeys([*camera.data_types, 'depth']))
        if name == CAMERAS['wrist']:
            # IsaacLab otherwise keeps the reset pose while the wrist image moves.
            camera.update_latest_camera_pose = True
    cfg.observations.image_obs = generate_image_obs([with_depth(c) for c in camera_classes])()


class Backend:
    def __init__(self, output):
        self.output = Path(output)
        self.env = self.controller = None
        self.history = []
        self.diverged = False
        self.step = 0
        self.motion_preview = None
        self.cameras = CAMERAS
        self.camera_calibration = None

    def open(self, task, seed, size=640, instruction_type='default', camera_layout='fr3', height_seed=None,
             custom_layout=None):
        if self.env is not None:
            raise Refused('one episode per simulator process')
        if not str(task).isidentifier() or instruction_type not in ('default', 'vague', 'specific'):
            raise Refused('invalid task or instruction type')
        if int(size) < 64 or int(size) > 1280:
            raise Refused('image width must be 64..1280')
        if camera_layout not in CAMERA_LAYOUTS:
            raise Refused('camera layout must be left, right or fr3')
        if custom_layout is not None:
            from .layout import validate_layout
            validate_layout(custom_layout, task)
        import robolab.constants
        from robolab.core.environments.config import parse_env_cfg
        from robolab.core.environments.runtime import create_env
        from robolab.core.observations.observation_utils import generate_image_obs_from_cameras
        from robolab.core.world.world_state import get_world
        from robolab.registrations.droid.auto_env_registrations_abs_ik import auto_register_droid_abs_ik_envs
        from robolab.registrations.droid.camera_presets import WRIST_LEFT, WRIST_RIGHT
        from robolab.variations.camera import with_depth
        from fast_rua.envs.robolab.controller import MotionController

        self.output.mkdir(parents=True, exist_ok=True)
        robolab.constants.set_output_dir(str(self.output))
        presets = WRIST_LEFT if camera_layout == 'left' else WRIST_RIGHT
        self.cameras = CAMERA_LAYOUTS[camera_layout]
        variation = json.loads(Path(__file__).with_name('table_height_config.json').read_text())
        baseline = (custom_layout or {}).get('baseline_tabletop_z_m',
                                             variation['baseline_tabletop_z_m'].get(task))
        if baseline is None:
            raise Refused(f'No calibrated tabletop height for {task}')
        # Approved supplemental tasks keep the reference collection's scene and physics.
        catalog = json.loads(Path(__file__).with_name('supplemental_cases.json').read_text())
        entry = catalog.get(task)
        if custom_layout and custom_layout.get('runtime_config'):
            entry = dict(task_file=custom_layout['task_file'], runtime_config=custom_layout['runtime_config'])
        if entry:
            auto_register_droid_abs_ik_envs(task_dirs=None, task=[entry['task_file']], cameras=presets)
            runtime = entry['runtime_config']
            cfg = parse_env_cfg(task, device=runtime['device'], seed=int(seed), num_envs=1,
                                use_fabric=runtime['use_fabric'])
            cfg.sim.dt = runtime['physics_dt']
            cfg.decimation = runtime['decimation']
            cfg.sim.render_interval = runtime['render_interval']
            cfg.scene.replicate_physics = runtime['replicate_physics']
            for name, value in runtime['physx'].items():
                if not hasattr(cfg.sim.physx, name):
                    raise ValueError(f'Unsupported catalog PhysX setting: {name}')
                setattr(cfg.sim.physx, name, value)
            (self.output / 'supplemental_case.json').write_text(json.dumps(entry, indent=2) + '\n')
        else:
            task_file = custom_layout.get('task_file') if custom_layout else None
            if task_file:
                auto_register_droid_abs_ik_envs(task_dirs=None, task=[task_file], cameras=presets)
            else:
                auto_register_droid_abs_ik_envs(task=[task], cameras=presets)
            cfg = parse_env_cfg(task, device='cuda:0', seed=int(seed), num_envs=1)
        enable_depth(cfg, presets, with_depth, generate_image_obs_from_cameras, self.cameras)
        if camera_layout == 'fr3':
            from .camera_calibration import CALIBRATION_FILE, configure_fr3_cameras

            calibration = Path(__file__).with_name(CALIBRATION_FILE)
            if not calibration.is_file():
                raise Refused('FR3 camera layout needs a deployment with a frozen calibration')
            self.camera_calibration = json.loads(calibration.read_text())
            configure_fr3_cameras(cfg.scene, self.cameras, self.camera_calibration)
        from isaaclab.assets import ArticulationCfg, RigidObjectCfg

        height_seed = int(seed if height_seed is None else height_seed)
        target_tabletop = sample_table_height(task, height_seed, variation['minimum_z_m'], variation['maximum_z_m'])
        if custom_layout:
            target_tabletop = float(custom_layout['tabletop_z_m'])
        offset = target_tabletop - baseline
        shifted = raise_workspace(cfg.scene, offset, (ArticulationCfg, RigidObjectCfg))
        hidden = {}
        if custom_layout:
            from .layout import apply_layout, hide_assets
            hidden = apply_layout(cfg.scene, custom_layout, shifted, (ArticulationCfg, RigidObjectCfg))
        self.env, self.cfg = create_env(cfg, instruction_type=instruction_type, policy='rua_harness')
        if custom_layout:
            hide_assets(hidden)
        self.env.reset()
        if entry:
            self.env.reset_eval_state()
        observation, _ = self.env.reset()  # native evaluation's two resets
        world = get_world(self.env)
        if entry:
            original_contact_query = world.get_objects_in_contact_with

            def contact_query(body, candidates, force_threshold=0.1, env_id=None):
                # The reference supplemental scenes can have no non-table contact objects.
                # IsaacLab has no filtered force matrix for that empty candidate set.
                if not candidates:
                    return []
                return original_contact_query(body, candidates, force_threshold, env_id=env_id)

            world.get_objects_in_contact_with = contact_query
        corners, _ = world.get_bbox('table', env_id=0)
        root_z = float(self.env.scene['robot'].data.root_pos_w[0, 2] - self.env.scene.env_origins[0, 2])
        table_height = max(float(c[2]) for c in corners) - root_z
        if not math.isclose(table_height, target_tabletop, abs_tol=.001):
            raise RuntimeError(f'Native tabletop {table_height:.6f} m differs from target {target_tabletop:.6f} m')
        actual_roots = {}
        for name, expected_z in shifted.items():
            position, _ = world.get_pose(name, env_id=0)
            root_z_now = float(position[2])
            if not math.isclose(root_z_now, expected_z, abs_tol=.002):
                raise RuntimeError(f'Workspace asset {name} has reset height {root_z_now:.6f}, expected {expected_z:.6f}')
            actual_roots[name] = root_z_now
        (self.output / 'table_height_variation.json').write_text(json.dumps(dict(
            task=task, seed=int(seed), height_seed=height_seed, baseline_tabletop_z_m=baseline,
            target_tabletop_z_m=target_tabletop, measured_tabletop_z_m=table_height,
            workspace_offset_z_m=offset, asset_root_z_m=actual_roots), indent=2) + '\n')
        if custom_layout:
            kept_actual = {}
            for name in custom_layout.get('keep_objects', []):
                pos, quat = world.get_pose(name, env_id=0)
                kept_actual[name] = dict(pos=[float(v) for v in pos], quat=[float(v) for v in quat])
            (self.output / 'custom_layout_applied.json').write_text(json.dumps(dict(
                spec=custom_layout, hidden=sorted(hidden), kept_actual=kept_actual), indent=2) + '\n')
        backend = self

        class RecordedController(MotionController):
            PAD_ADVANCE_M = 0.0

            def _step(self):
                ok = super()._step()
                backend.step += 1
                if not ok or not self._is_finite():
                    backend.diverged = True
                    return False
                backend.history.append(backend.row())
                return True

        self.controller = RecordedController(self.env, observation, table_height)
        self.apply_fr3_joint_limits()
        (self.output / "pad_advance_m.txt").write_text(f"{self.controller.PAD_ADVANCE_M}\n")
        self.step = int(self.env.episode_length_buf[0])
        self.home = self.proprio()['tcp'].copy()
        joint_names = self.controller.robot.data.joint_names
        self.home_joint_ids = [joint_names.index(name) for name in ARM_JOINTS]
        self.home_joints = self.controller.robot.data.joint_pos[:, self.home_joint_ids].clone()
        self.size = int(size)
        if self.camera_calibration is not None:
            self.verify_camera_alignment()
        self.facts = dict(task=task, seed=int(seed), instruction=str(self.cfg.instruction),
                          robot='DROID Franka / Robotiq 2F-85', horizon=int(self.env.max_episode_length),
                          step_s=float(self.env.step_dt), table_height_m=table_height,
                          frame='robot_root', finger_stroke_m=FINGER_STROKE_M,
                          camera_layout=camera_layout, cameras=dict(self.cameras),
                          depth='native optical-axis depth in metres',
                          limitations=['binary_gripper', 'motion_preview_kinematics_only', 'lift_then_joint_home'])
        return dict(facts=self.facts, start=self.proprio(), level=-1.)

    def apply_fr3_joint_limits(self):
        if os.environ.get('ROBOLAB_FR3_JOINT_LIMITS', '1') == '0':
            return
        import torch

        robot = self.controller.robot
        names = list(FR3_JOINT_POS_LIMITS)
        ids = [robot.data.joint_names.index(name) for name in names]
        limits = torch.tensor([[FR3_JOINT_POS_LIMITS[name] for name in names]],
                              dtype=torch.float32, device=robot.device)
        robot.write_joint_position_limit_to_sim(limits, joint_ids=ids)
        actual_data = self.array(robot.data.joint_pos_limits[0, ids])
        actual_physx = self.array(robot.root_physx_view.get_dof_limits()[0, ids])
        (self.output / 'fr3_joint_limits_applied.json').write_text(json.dumps(dict(
            source='robolab_wrist180_harness_v5_fr3_limits_20261201',
            margin_rad=FR3_JOINT_LIMIT_MARGIN_RAD, joint_names=names,
            requested={k: list(v) for k, v in FR3_JOINT_POS_LIMITS.items()},
            actual_data_limits=actual_data.tolist(), actual_physx_limits=actual_physx.tolist(),
        ), indent=2) + '\n')
        expected = self.array(limits[0])
        if not all(np.allclose(actual, expected, rtol=0, atol=1e-6)
                   for actual in (actual_data, actual_physx)):
            raise RuntimeError('FR3 joint limits did not reach both IsaacLab and PhysX; '
                               'inspect fr3_joint_limits_applied.json')

    def verify_camera_alignment(self):
        from scipy.spatial.transform import Rotation

        from .camera_calibration import camera_pose_gl

        robot = self.controller.robot
        flange_ids, _ = robot.find_bodies('panda_link8')
        if len(flange_ids) != 1:
            raise RuntimeError('Calibrated wrist camera requires exactly one panda_link8 flange')
        flange_id = int(flange_ids[0])
        data = robot.data
        origin = self.env.scene.env_origins[0]
        flange = np.eye(4)
        flange[:3, 3] = self.array(data.body_link_pos_w[0, flange_id] - origin)
        flange[:3, :3] = self.controller.quat_to_matrix(data.body_link_quat_w[0, flange_id].tolist())
        camera_packet = self.controller.observation['image_obs']
        measured = self.observe()['obs']['cameras']
        audit = {}
        for name, model in self.camera_calibration.items():
            in_base = measured[name]['pose']
            if name == 'wrist':
                prim = self.cameras[name]
                in_base = np.asarray(camera_in_robot(
                    self.array(camera_packet[prim + '_pos'][0]),
                    self.controller.quat_to_matrix(camera_packet[prim + '_quat'][0].tolist()),
                    flange[:3, 3], flange[:3, :3]))
            expected = camera_pose_gl(model['transform_cv'])
            translation = float(np.linalg.norm(in_base[:3, 3] - expected[:3, 3]))
            angle = float(np.degrees(Rotation.from_matrix(in_base[:3, :3] @ expected[:3, :3].T).magnitude()))
            audit[name] = {'frame': model['frame'], 'translation_error_m': translation,
                           'rotation_error_deg': angle, 'K_output': measured[name]['k'].tolist(),
                           'measured_transform_gl': in_base.tolist(),
                           'observation_pose_gl_in_robot_root': measured[name]['pose'].tolist(),
                           'observation_rotation_degrees': 180 if name == 'wrist' else 0}
        (self.output / 'camera_alignment.json').write_text(json.dumps(audit, indent=2) + '\n')
        if any(row['translation_error_m'] > .002 or row['rotation_error_deg'] > .25 for row in audit.values()):
            raise RuntimeError('Rendered camera pose disagrees with FR3 extrinsics; inspect camera_alignment.json')

    def status(self):
        if self.env is None:
            return {}
        done = bool(self.env.all_terminated)
        native = self.env.get_env_results()[0] if not self.diverged else {}
        return dict(step=self.step, horizon=int(self.env.max_episode_length),
                    success=done and native.get('success') is True,
                    over=done or self.diverged, infrastructure_valid=not self.diverged,
                    env_end_reason='physics_diverged' if self.diverged else
                        'success' if done and native.get('success') else 'time_limit' if done else None)

    def proprio(self):
        c = self.controller
        tool = c._measured_tool_pose()
        return dict(tcp=hexa_pose(tool[:3], c.quat_to_matrix(tool[3:])), width=c._pad_gap())

    def row(self):
        from scipy.spatial.transform import Rotation
        p = self.proprio()
        return [self.step, *p['tcp'][:3, 3], *Rotation.from_matrix(p['tcp'][:3, :3]).as_rotvec(), p['width']]

    def reply(self, result):
        rows, self.history = self.history, []
        return dict(result=result, proprio=None if self.diverged else self.proprio(),
                    log=np.asarray(rows, float).reshape(-1, 8))

    def observe(self, cams=None, robot_mask=True):
        if self.diverged:
            raise RuntimeError('physics diverged; no trustworthy observation')
        from PIL import Image
        c = self.controller
        obs = c.observation['image_obs']
        data = c.robot.data
        root_pos = self.array(data.root_pos_w[0] - self.env.scene.env_origins[0])
        root_rot = c.quat_to_matrix(data.root_quat_w[0].tolist())
        images, depth, cameras = {}, {}, {}
        for cam in (self.cameras if cams is None else cams):
            if cam not in self.cameras:
                raise Refused(f'unknown camera {cam!r}')
            key = self.cameras[cam]
            rgb = self.array(obs[key][0])[..., :3].astype(np.uint8)
            raw = self.array(obs[key + '_depth'][0]).squeeze(-1).astype(np.float32)
            k = self.array(obs[key + '_K'][0]).astype(float)
            if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
                raise RuntimeError('native camera intrinsics unavailable')
            if self.camera_calibration is not None:
                from .camera_calibration import crop_to_calibration

                rgb, raw, k = crop_to_calibration(rgb, raw, k, self.camera_calibration[cam])
            width, height = self.size, round(rgb.shape[0] * self.size / rgb.shape[1])
            sx, sy = width / rgb.shape[1], height / rgb.shape[0]
            # Pixel-centre convention, for both intrinsics and actual resampling.
            k[0, 0] *= sx; k[1, 1] *= sy
            k[0, 2] = (k[0, 2] + .5) * sx - .5
            k[1, 2] = (k[1, 2] + .5) * sy - .5
            rgb = np.asarray(Image.fromarray(rgb).resize((width, height), Image.Resampling.BILINEAR))
            raw = np.asarray(Image.fromarray(raw).resize((width, height), Image.Resampling.NEAREST)).copy()
            raw[~np.isfinite(raw) | (raw <= 0)] = np.nan
            if not np.isfinite(raw).any():
                raise RuntimeError(f'{cam}: native depth not rendered')
            camera_pose = camera_in_robot(self.array(obs[key + '_pos'][0]),
                c.quat_to_matrix(obs[key + '_quat'][0].tolist()), root_pos, root_rot)
            if cam == 'wrist':
                rgb, raw, k, camera_pose = rotate_rgbd_180(rgb, raw, k, camera_pose)
            images[cam], depth[cam] = rgb, raw
            cameras[cam] = dict(k=k, focal=float(k[0, 0]), width=width, height=height, pose=camera_pose)
        return {'obs': dict(images=images, depth=depth, cameras=cameras, robot={}, step=self.step)}

    @staticmethod
    def array(value):
        return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)

    @staticmethod
    def opening(value):
        if value is None:
            return None
        value = float(value)
        if not math.isfinite(value) or value not in (0., 1.):
            raise Refused('RoboLab controller supports grip 0 (closed) or 1 (open) only')
        return value

    def arm_joints_at_limit(self):
        data = self.controller.robot.data
        limits = getattr(data, 'joint_pos_limits', None)
        if limits is None:
            return []
        positions = self.array(data.joint_pos[0])
        limits = self.array(limits[0])
        at_limit = []
        for i, name in enumerate(data.joint_names):
            if name in ARM_JOINTS:
                low, high = limits[i]
                if positions[i] - low <= JOINT_LIMIT_TOL_RAD:
                    at_limit.append([ARM_JOINTS[name], 'low'])
                elif high - positions[i] <= JOINT_LIMIT_TOL_RAD:
                    at_limit.append([ARM_JOINTS[name], 'high'])
        return at_limit

    def motion_action(self, target, grip, now, grip_command):
        c = self.controller
        rpy = c.matrix_to_rpy(fast_rua_rotation(target))
        desired = dict(zip(('x', 'y', 'z', 'roll', 'pitch', 'yaw'), [*(100 * target[:3, 3]), *rpy]))
        width = 0. if grip is None or 1. - grip_command == grip else 1. if grip else -1.
        return dict(arm={k: float(desired[k] - now['arm'][k]) for k in c.SCHEMA['arm']},
                    gripper={'width': width})

    def previewer(self):
        if self.motion_preview is None:
            from .tool_compat import ReachabilityPreview

            self.motion_preview = ReachabilityPreview(self.controller)
        return self.motion_preview

    def clearly_unreachable(self, reach):
        # Differential IK tracking can pass a marginal preview failure.
        # Match v5: gate singular configurations, joint jumps and substantial limit failures.
        if reach.get('reason') in ('near_singularity', 'joint_jump'):
            return True
        c = self.controller
        return (reach.get('reason') == 'joint_limit'
                and (reach['residual_m'] > 2 * c.POS_TOL_M
                     or reach['residual_rad'] > 2 * c.ROT_TOL_RAD))

    def motion_refusal(self, reach, dry_run, target=None):
        result = dict(moved=False, reached=False, blocked=False, dry_run=bool(dry_run), steps=0,
                      stop_reason=reach.get('reason'), reach=reach)
        if target is not None:
            result['end'] = target
        return self.reply(result)

    def goto(self, pose, grip=None, dry_run=False, speed=None, *, precheck=True):
        from .geometry import pose as checked_pose
        try:
            target = checked_pose(pose)
        except ValueError as exc:
            raise Refused(str(exc)) from None
        grip = self.opening(grip)
        if speed is not None and (not math.isfinite(float(speed)) or not .01 <= float(speed) <= .25):
            raise Refused('speed must be .01.. .25 m/s')
        if self.status()['over']:
            raise Refused('episode is over')
        from rua_harness.benches.pose import turn_deg

        distance = math.hypot(*target[:3, 3])
        if distance > WORKSPACE_RADIUS_M:
            current = self.proprio()['tcp']
            xyz = ', '.join(f'{coord:g}' for coord in target[:3, 3])
            why = (f'target ({xyz}) m is outside the {WORKSPACE_RADIUS_M:g} m '
                   'workspace bound from the robot root; check position units')
            return self.reply(dict(moved=False, reached=False, blocked=False, dry_run=bool(dry_run), steps=0,
                stop_reason='out_of_workspace', reach={'ok': False, 'why': why},
                err_m=math.hypot(*(current[:3, 3] - target[:3, 3])),
                err_deg=turn_deg(current[:3, :3], target[:3, :3])))
        c = self.controller
        # move() takes changes from unrounded root-frame quantities, not the
        # public state() z (table-relative centimetres) or rounded model readings.
        now = c._measured_quantities()
        action = self.motion_action(target, grip, now, c.grip_command)
        step_m = min(c.STEP_M, float(speed or .25) * float(self.env.step_dt))
        if dry_run or (precheck and any(action['arm'].values())):
            try:
                reach = self.previewer().check_path(c, self.proprio()['tcp'], now, action, step_m)
            except Refused:
                if dry_run:
                    raise  # An inconsistent kinematic snapshot is never reported as valid.
            else:
                if dry_run or self.clearly_unreachable(reach):
                    return self.motion_refusal(reach, dry_run)
        before = self.step
        old_step_m = c.STEP_M
        c.STEP_M = step_m
        try:
            outcome = c.move(action)
        finally:
            c.STEP_M = old_step_m
        if outcome == 'diverged':
            self.diverged = True
            raise RuntimeError('RoboLab physics diverged; episode has no valid RL reward')
        actual = self.proprio()['tcp']
        steps = self.step - before
        at_limit = self.arm_joints_at_limit() if outcome == 'stopped' else []
        if outcome == 'done':
            reason = 'env_done'
        elif outcome == 'reached':
            reason = 'reached'
        elif steps >= c.MAX_ACTION_STEP_N:
            reason = 'action_step_limit'
        else:
            reason = 'joint_limit' if at_limit else 'stopped_short'
        return self.reply(dict(moved=True, reached=outcome == 'reached', blocked=outcome == 'stopped',
            reach={'ok': True, 'why': 'native absolute IK executed; no separate collision/reach certification'},
            stop_reason=reason, at_limit=at_limit,
            err_m=float(np.linalg.norm(actual[:3, 3] - target[:3, 3])),
            err_deg=turn_deg(actual[:3, :3], target[:3, :3]), steps=steps))

    def arc(self, center, axis, angle, grip=None, dry_run=False, speed=None):
        from scipy.spatial.transform import Rotation
        center, axis = np.asarray(center, float), np.asarray(axis, float)
        if (center.shape != (3,) or axis.shape != (3,) or not np.isfinite([*center, *axis, angle]).all()
                or np.linalg.norm(axis) < 1e-6 or not 0 < abs(angle) <= math.pi):
            raise Refused('arc needs finite center, nonzero axis and angle within pi radians')
        grip = self.opening(grip)
        if speed is not None and (not math.isfinite(float(speed)) or not .01 <= float(speed) <= .25):
            raise Refused('speed must be .01.. .25 m/s')
        if self.status()['over']:
            raise Refused('episode is over')
        start = self.proprio()['tcp']
        axis = axis / np.linalg.norm(axis)
        offset = start[:3, 3] - center
        radial = offset - float(offset @ axis) * axis

        def target_at(t):
            rot = Rotation.from_rotvec(axis * angle * t).as_matrix()
            out = start.copy()
            out[:3, :3] = rot @ start[:3, :3]
            out[:3, 3] = start[:3, 3] + (rot - np.eye(3)) @ radial
            return out
        end, before = target_at(1.), self.step
        length = math.hypot(*radial) * abs(angle)
        if not math.isfinite(length):
            raise Refused('arc needs a finite path length')
        if length > math.pi * WORKSPACE_RADIUS_M:
            return self.motion_refusal(dict(ok=False, reason='out_of_workspace',
                why='the arc leaves the workspace bound from the robot root'), dry_run, end)
        n = max(1, math.ceil(abs(angle) / math.radians(5)), math.ceil(length / .01))
        targets = [target_at(i / n) for i in range(1, n + 1)]
        if dry_run:
            if any(np.linalg.norm(target[:3, 3]) > WORKSPACE_RADIUS_M for target in targets):
                return self.motion_refusal(dict(ok=False, reason='out_of_workspace',
                    why='the arc leaves the workspace bound from the robot root'), True, end)
            c = self.controller
            step_m = min(c.STEP_M, float(speed or .25) * float(self.env.step_dt))
            reach = self.previewer().check_arc(c, start, targets, grip, step_m, self.motion_action)
            return self.motion_refusal(reach, True, end)
        all_rows = []
        for i, target in enumerate(targets):
            result = self.goto(target, grip=grip if i == 0 else None, speed=speed)
            all_rows.extend(result['log'])
            if not result['result']['moved'] or result['result']['blocked'] or self.status()['over']:
                break
        steps = self.step - before
        result['result'].update(end=end, steps=steps, moved=steps > 0)
        result['log'] = np.asarray(all_rows, float).reshape(-1, 8)
        return result

    def gripper(self, opening):
        g = self.opening(opening)
        result = self.goto(self.proprio()['tcp'], grip=g, precheck=False)
        # level/goal represent the command; width is the actual measured gap.
        # A successful close may stop on an object wider than the closed command.
        goal = 1. - 2. * g
        level = goal if not result['result']['blocked'] else 2 * self.controller._grip() - 1
        result['result'].update(width=self.proprio()['width'], level=level, goal=goal)
        return result

    def wait(self, n):
        if isinstance(n, bool) or int(n) != n or not 1 <= n <= 400:
            raise Refused('wait needs 1..400 control steps')
        before = self.step
        for _ in range(int(n)):
            if self.status()['over']:
                break
            if not self.controller._step():
                raise RuntimeError('RoboLab physics diverged')
        return self.reply({'steps': self.step - before})

    def go_home(self):
        from rua_harness.benches.pose import turn_deg

        before = self.step
        current = self.proprio()['tcp']
        rows, stages = [], []
        blocked = False
        if current[2, 3] < self.home[2, 3] - HOME_LIFT_CLEARANCE_M:
            lift = current.copy()
            lift[2, 3] = self.home[2, 3]
            attempt = self.goto(lift)
            result = attempt['result']
            rows.extend(attempt['log'])
            stages.append(dict(phase='lift', steps=result['steps'],
                               reason=result['stop_reason']))
            blocked = not result['reached'] and not self.status()['over']
        if not blocked and not self.status()['over']:
            joint_start = self.step
            blocked = not self.follow_home_joints()
            stages.append(dict(phase='joint_return', steps=self.step-joint_start,
                               reason='stopped_short' if blocked else 'reached'))
        actual = self.proprio()['tcp']
        qerr = self.joint_home_error()
        rows.extend(self.history)
        self.history = rows
        return self.reply(dict(goal=self.home, home_m=float(np.linalg.norm(actual[:3,3]-self.home[:3,3])),
            home_deg=turn_deg(actual[:3,:3], self.home[:3,:3]), home_joint_rad=qerr,
            steps=self.step-before, blocked=blocked, stages=stages,
            stop_reason='env_done' if self.status()['over'] else 'stopped_short' if blocked else 'reached'))

    def joint_home_error(self):
        q = self.controller.robot.data.joint_pos[:, self.home_joint_ids]
        return float((q-self.home_joints).abs().max())

    def follow_home_joints(self):
        """Command only the arm term through normal physics steps and leave grip intact."""
        c = self.controller
        robot = c.robot
        ids = self.home_joint_ids
        term = self.env.unwrapped.action_manager.get_term(c.ARM_ACTION)
        start = robot.data.joint_pos[:, ids].clone()
        target = start
        gap = self.joint_home_error()
        if gap <= HOME_JOINT_TOL_RAD:
            return True
        step_rad = HOME_JOINT_SPEED_RAD_S * float(self.env.step_dt)
        n = max(1, math.ceil(gap / step_rad))
        remaining = int(self.env.max_episode_length) - self.step
        previous = vars(term).get('apply_actions')

        def apply_joint_target():
            robot.set_joint_position_target(target, joint_ids=ids)

        term.apply_actions = apply_joint_target
        try:
            lag_count = 0
            for i in range(1, min(n+12, remaining)+1):
                target = start.lerp(self.home_joints, min(i/n, 1.))
                if not c._step():
                    raise RuntimeError('RoboLab physics diverged during joint homing')
                if self.status()['over']:
                    return True
                if i >= n and self.joint_home_error() <= HOME_JOINT_TOL_RAD:
                    return True
                lag = float((robot.data.joint_pos[:, ids]-target).abs().max())
                lag_count = lag_count + 1 if lag > 0.15 else 0
                if lag_count >= c.STALL_STEP_N:
                    break
            return False
        finally:
            if previous is None:
                del term.apply_actions
            else:
                term.apply_actions = previous
            if not self.diverged:
                c.link_target = c._measured_link_pose()
                c.turn_target = c._measured_tool_pose()[3:]

    def finalize(self):
        from robolab.core.logging.results import get_all_env_subtask_infos
        status = self.status()
        native = self.env.get_env_results()[0] if not self.diverged else None
        subtasks = get_all_env_subtask_infos(self.env) if not self.diverged else []
        return dict(status=status, native_result=native, subtask_infos=subtasks,
                    reward=float(status['success']) if status['infrastructure_valid'] else None)

    def handle(self, op, args):
        if op == 'open':
            return self.open(**args)
        if self.env is None:
            raise Refused('open an episode first')
        if op == 'state':
            return dict(proprio=self.proprio(), level=2 * self.controller.grip_command - 1,
                        grip_goal=1 - self.controller.grip_command)
        if op == 'home':
            return self.go_home()
        if op == 'close':
            self.env.close()
            self.env = None  # native close deletes scene; status must not read it afterwards
            return {}
        method = {'observe': self.observe, 'goto': self.goto, 'arc': self.arc, 'gripper': self.gripper,
                  'wait': self.wait, 'finalize': self.finalize}.get(op)
        if method is None:
            raise Refused(f'unsupported RoboLab operation {op!r}')
        return method(**args)
