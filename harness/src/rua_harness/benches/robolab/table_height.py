"""Seeded vertical variation of the RoboLab task workspace."""

from hashlib import blake2b
import math
from random import Random


def sample_table_height(task, seed, minimum, maximum):
    if not (math.isfinite(minimum) and math.isfinite(maximum) and minimum < maximum):
        raise ValueError('Table height interval must have two increasing finite bounds')
    digest = blake2b(f'robolab-table-height-v1|{task}|{int(seed)}'.encode(), digest_size=8).digest()
    return Random(int.from_bytes(digest, 'big')).uniform(minimum, maximum)


def raise_workspace(scene, offset, physics_asset_types):
    """Shift the USD workspace and the absolute reset positions of its physics assets."""
    root = scene.scene.prim_path.rstrip('/')
    prefix = root + '/'
    if not scene.table.prim_path.startswith(prefix):
        raise ValueError('RoboLab table must belong to the task workspace')

    def translate(init_state):
        x, y, z = init_state.pos
        init_state.pos = (x, y, z + offset)

    # Static fixtures inherit the USD parent transform. IsaacLab instead
    # writes each rigid body and articulation's explicit world-relative reset
    # pose, so their reset poses need the same offset to match the parent.
    physics_assets = {}
    for name, asset in vars(scene).items():
        if isinstance(asset, physics_asset_types) and asset.prim_path.startswith(prefix):
            translate(asset.init_state)
            physics_assets[name] = asset.init_state.pos[2]
    translate(scene.scene.init_state)
    return physics_assets
