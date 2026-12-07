"""A horizontal table floor for the controller EE, not a scene collision model."""
from __future__ import annotations

import math
import numpy as np


class TableHeightGuard:
    def __init__(self, config=None):
        cfg = dict(config or {})
        self.enabled = cfg.get('enabled', False)
        if type(self.enabled) is not bool:
            raise ValueError('table_guard.enabled must be a boolean')
        self.table_z = self.clearance = self.radius = 0.0
        self.scope = 'controller_ee_only'
        self.reference_f_t_ee = None
        self.control_f_t_ee = None
        self.geometry_verified = cfg.get('geometry_verified', False) is True
        self.geometry_note = str(cfg.get('geometry_note', ''))
        self.nominal_length = cfg.get('nominal_axial_length_m')
        if self.nominal_length is not None:
            self.nominal_length = float(self.nominal_length)
            if not math.isfinite(self.nominal_length) or self.nominal_length <= 0:
                raise ValueError('Nominal tool axial length must be finite and positive')
        if not self.enabled:
            return
        self.table_z = float(cfg['table_z_m'])
        self.clearance = float(cfg['clearance_m'])
        self.radius = float(cfg.get('tool_radius_m', 0.0))
        self.scope = cfg.get('scope', 'controller_ee_only')
        if cfg.get('reference_F_T_EE') is not None:
            self.reference_f_t_ee = np.asarray(cfg['reference_F_T_EE'], dtype=float)
            if (self.reference_f_t_ee.shape != (4,4) or not np.isfinite(self.reference_f_t_ee).all()
                    or not np.allclose(self.reference_f_t_ee[3], [0,0,0,1])):
                raise ValueError('table_guard.reference_F_T_EE must be a finite 4x4 transform')
        if not all(math.isfinite(x) for x in (self.table_z, self.clearance, self.radius)):
            raise ValueError('Table height, clearance and tool radius must be finite metres')
        if self.clearance < 0 or self.radius < 0:
            raise ValueError('Table clearance and tool radius must be nonnegative')
        if self.scope not in ('controller_ee_only', 'tool_bounding_sphere'):
            raise ValueError('Unknown table_guard.scope')
        if ((self.scope == 'controller_ee_only' and self.radius != 0)
                or (self.scope == 'tool_bounding_sphere' and self.radius <= 0)):
            raise ValueError('Tool radius must match the declared protection scope')

    @property
    def minimum_ee_z(self):
        return self.table_z + self.clearance + self.radius

    def describe(self):
        return {'enabled': self.enabled, 'frame': 'base', 'scope': self.scope,
                'table_z_m': self.table_z, 'clearance_m': self.clearance,
                'tool_radius_m': self.radius, 'minimum_ee_z_m': self.minimum_ee_z,
                'geometry_verified': self.geometry_verified, 'geometry_note': self.geometry_note,
                'nominal_axial_length_m': self.nominal_length,
                'reference_F_T_EE': (None if self.reference_f_t_ee is None else self.reference_f_t_ee.tolist()),
                'height_reference': ('original configured EE point' if self.control_f_t_ee is not None else 'controller EE'),
                'envelope_policy': ('Constant sphere for all orientations and openings; never shrink from gripper feedback'
                                    if self.scope == 'tool_bounding_sphere' else 'EE height only; no tool envelope'),
                'joint_paths_supported': False,
                'limitation': ('Only the configured tool sphere; its bound must cover the hardware. No arm-link or obstacle checks'
                               if self.scope == 'tool_bounding_sphere' else 'No fingertip, tool, arm-link or obstacle collision protection')}

    def check(self, start_pose, target, *, joint=False, f_t_ee=None):
        if not self.enabled:
            return
        if self.reference_f_t_ee is not None:
            actual = np.asarray(f_t_ee, dtype=float)
            expected = self.reference_f_t_ee if self.control_f_t_ee is None else self.control_f_t_ee
            if actual.shape != (4,4) or not np.allclose(actual, expected, atol=1e-7, rtol=0):
                raise ValueError('Table guard: F_T_EE changed; revalidate the configured tool envelope')
        if joint:
            # Joint interpolation can dip below both endpoint heights. Without FK,
            # reject home/joint paths rather than pretending endpoint checks suffice.
            raise ValueError('Table guard: joint/home path height cannot be verified; use a Cartesian waypoint')
        start = np.asarray(start_pose, dtype=float)
        goal = np.asarray(target, dtype=float)
        if start.shape != (6,) or goal.shape != (6,) or not np.isfinite([start, goal]).all():
            raise ValueError('Table guard requires finite 6D start and target poses')
        if self.control_f_t_ee is not None and self.reference_f_t_ee is not None:
            from scipy.spatial.transform import Rotation
            offset = (np.linalg.inv(self.control_f_t_ee) @ self.reference_f_t_ee)[:3, 3]
            start, goal = start.copy(), goal.copy()
            for pose in (start, goal):
                pose[:3] += Rotation.from_euler('xyz', pose[3:]).apply(offset)
            # For RoboLab, TCPPath separately checks the continuous rotated
            # reference-point path. These endpoint checks are not sufficient alone.
        # execute_action_chunk uses one clamped cubic segment: translation remains
        # on the straight line between endpoints. A constant bounding sphere also
        # covers every intermediate orientation without sampling gaps.
        low = min(float(start[2]), float(goal[2]))
        if low < self.minimum_ee_z:
            raise ValueError(f'Table guard: EE path reaches z={low:.6f} m; '
                             f'minimum is {self.minimum_ee_z:.6f} m in base '
                             f'(table={self.table_z:.6f}, clearance={self.clearance:.6f}, '
                             f'tool_radius={self.radius:.6f}); no motion submitted')
