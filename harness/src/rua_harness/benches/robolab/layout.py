"""Explicit episode layouts, matching the v5 custom-layout convention."""
import math


def validate_layout(layout, task):
    if not isinstance(layout, dict) or layout.get('task') != task:
        raise ValueError('Custom layout task does not match the episode task')
    height = float(layout['tabletop_z_m'])
    if not math.isfinite(height) or not 0 < height < 1.5:
        raise ValueError('Custom tabletop height must be finite and between 0 and 1.5 m')
    if 'baseline_tabletop_z_m' in layout and not math.isfinite(float(layout['baseline_tabletop_z_m'])):
        raise ValueError('Custom baseline tabletop height must be finite')
    if layout.get('runtime_config') and not layout.get('task_file'):
        raise ValueError('Custom runtime configuration requires a task_file')
    keep = layout.get('keep_objects', [])
    if not isinstance(keep, list) or any(not isinstance(n, str) for n in keep):
        raise ValueError('keep_objects must be a list of object names')
    for name, pose in layout.get('object_poses', {}).items():
        xy = pose['xy']
        if len(xy) != 2 or not all(math.isfinite(float(v)) for v in xy):
            raise ValueError(f'{name}: expected finite xy coordinates')
        if not math.isfinite(float(pose.get('yaw_deg', 0))):
            raise ValueError(f'{name}: expected finite yaw')
        if 'z' in pose and not math.isfinite(float(pose['z'])):
            raise ValueError(f'{name}: expected finite z')


def apply_layout(scene, layout, shifted, physics_asset_types):
    """Set reset poses after table translation; yaw is relative to the source pose."""
    keep = set(layout.get('keep_objects', []))
    poses = layout.get('object_poses', {})
    prefix = scene.scene.prim_path.rstrip('/') + '/'
    assets = {name: asset for name, asset in vars(scene).items()
              if isinstance(asset, physics_asset_types) and asset.prim_path.startswith(prefix)
              and name not in ('table', 'robot')}
    missing = (keep | set(poses)) - set(assets)
    if missing:
        raise ValueError(f'Layout references unknown scene objects: {sorted(missing)}')
    hidden = {}
    for name, asset in assets.items():
        if keep and name not in keep:
            pos = (-2.5 - .35 * len(hidden), 0., .8)
            asset.init_state.pos = pos
            if name == 'upright_white_mug':
                asset.init_state.rot = (1., 0., 0., 0.)
            shifted[name] = pos[2]
            hidden[name] = asset.prim_path
        elif name in poses:
            spec = poses[name]
            x, y = spec['xy']
            z = float(spec.get('z', asset.init_state.pos[2]))
            asset.init_state.pos = (float(x), float(y), z)
            shifted[name] = z
            half = math.radians(float(spec.get('yaw_deg', 0))) / 2
            c, s = math.cos(half), math.sin(half)
            w, x, y, z = asset.init_state.rot
            asset.init_state.rot = (c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w)
    return hidden


def hide_assets(hidden):
    if not hidden:
        return
    import omni.usd
    from pxr import UsdGeom, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    for template in hidden.values():
        prim = stage.GetPrimAtPath(template.replace('{ENV_REGEX_NS}', '/World/envs/env_0'))
        if not prim.IsValid():
            raise RuntimeError(f'Cannot hide layout object: {template}')
        UsdGeom.Imageable(prim).MakeInvisible()
        UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr().Set(True)
