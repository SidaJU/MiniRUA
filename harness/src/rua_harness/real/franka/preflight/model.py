"""FR3 FK and capsule distances from published franka_description geometry.

This approximates the arm. It does not implement the proprietary Control IK or
its protection logic. Tool coverage is only the configured bounding sphere.
"""
import json
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).parent


def segment_distance(p, q, a, b):
    """Distance between finite 3-D segments, including zero-length segments."""
    u, v, w = q-p, b-a, p-a
    uu, vv, uv = u@u, v@v, u@v
    def clamp(x): return float(np.clip(x, 0., 1.))
    if uu < 1e-20 and vv < 1e-20:
        return float(np.linalg.norm(w))
    if uu < 1e-20:
        return float(np.linalg.norm(p-(a+clamp(v@w/vv)*v)))
    if vv < 1e-20:
        return float(np.linalg.norm(p+clamp(-u@w/uu)*u-a))
    det = uu*vv-uv*uv
    s = clamp((uv*(v@w)-vv*(u@w))/det) if det > 1e-20 else 0.
    t = (uv*s+v@w)/vv
    if t < 0:
        t, s = 0., clamp(-u@w/uu)
    elif t > 1:
        t, s = 1., clamp((uv-u@w)/uu)
    return float(np.linalg.norm(w+s*u-t*v))


class FR3Model:
    # Sum-of-link-length bound covering every arm capsule endpoint and the
    # configured <=0.5m tool offset. Used to bound motion BETWEEN samples.
    point_lever_bound = 2.5

    def __init__(self, flange_tcp, *, guard=None, margin=.01):
        self.tool = np.asarray(flange_tcp, dtype=float)
        self.guard = guard
        self.margin = float(margin)
        if self.margin != .01:
            raise ValueError('v10 arm capsule clearance is fixed at 10 mm')
        kin = yaml.safe_load((ROOT/'kinematics.yaml').read_text())
        limits = yaml.safe_load((ROOT/'joint_limits.yaml').read_text())
        self.low = np.array([limits[f'joint{i}']['limit']['lower']+.005 for i in range(1, 8)])
        self.high = np.array([limits[f'joint{i}']['limit']['upper']-.005 for i in range(1, 8)])
        self.origins = []
        for i in range(1, 9):
            k = kin[f'joint{i}']['kinematic']
            t = np.eye(4)
            t[:3, :3] = Rotation.from_euler('xyz', [k['roll'], k['pitch'], k['yaw']]).as_matrix()
            t[:3, 3] = [k['x'], k['y'], k['z']]
            self.origins.append(t)
        offset = np.linalg.norm(self.tool[:3, 3])
        if guard is not None and guard.enabled and guard.reference_f_t_ee is not None:
            offset = max(offset, np.linalg.norm(guard.reference_f_t_ee[:3, 3]))
        self.speed_levers = np.array([sum(np.linalg.norm(t[:3, 3]) for t in self.origins[i+1:])+offset
                                      for i in range(7)])
        geometry = json.loads((ROOT/'arm_geometry.json').read_text())
        self.capsules = geometry['capsules']
        self.excluded = {tuple(pair) for pair in geometry['excluded_pairs']}
        self.pairs = [(i, j) for i, a in enumerate(self.capsules)
                      for j, b in enumerate(self.capsules[:i])
                      if a['link'] != b['link'] and tuple(sorted([a['link'], b['link']])) not in self.excluded]
        if guard is not None and guard.enabled:
            if guard.reference_f_t_ee is None or np.linalg.norm(guard.reference_f_t_ee[:3, 3]) > .5:
                raise ValueError('v10 requires a bounded, explicit height-reference frame')

    def frames(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError('Expected seven finite joints')
        t = np.eye(4)
        frames, axes, positions = [t.copy()], [], []
        for i, origin in enumerate(self.origins):
            t = t @ origin
            if i < 7:
                axes.append(t[:3, 2].copy())
                positions.append(t[:3, 3].copy())
                rot = np.eye(4)
                rot[:3, :3] = Rotation.from_rotvec([0., 0., q[i]]).as_matrix()
                t = t @ rot
            frames.append(t.copy())
        return frames, np.asarray(axes), np.asarray(positions)

    def fk(self, q):
        return self.frames(q)[0][-1] @ self.tool

    def jacobian(self, q):
        frames, axes, positions = self.frames(q)
        tcp = (frames[-1] @ self.tool)[:3, 3]
        return np.vstack([np.cross(axes, tcp-positions).T, axes.T])

    def clearances(self, q):
        frames = self.frames(q)[0]
        caps = []
        for c in self.capsules:
            center = np.asarray(c['center'])
            offset = np.zeros(3)
            offset['xyz'.index(c['axis'])] = c['length']/2
            r = Rotation.from_euler('z', c['sc_yaw']).as_matrix()
            f = frames[c['link']]
            ends = [f[:3, :3] @ (r @ p)+f[:3, 3] for p in (center-offset, center+offset)]
            caps.append((*ends, c['radius']))
        checks = []
        for i, j in self.pairs:
            a, b = caps[i], caps[j]
            gap = segment_distance(a[0], a[1], b[0], b[1])-a[2]-b[2]-self.margin
            checks.append((gap, f'self_collision link{self.capsules[i]["link"]}/link{self.capsules[j]["link"]}'))
        g = self.guard
        if g is not None and g.enabled:
            center = (frames[-1] @ g.reference_f_t_ee)[:3, 3]
            checks.append((float(center[2]-g.minimum_ee_z), 'height_floor'))
            checks.append((float((frames[-1] @ self.tool)[2, 3]-g.table_z-g.clearance), 'tcp_table'))
            if g.scope == 'tool_bounding_sphere':
                # Proximal arm vs tool envelope; distal attachment overlaps are
                # not certified by a single bounding sphere.
                for c, a in zip(self.capsules, caps):
                    if c['link'] <= 4:
                        gap = segment_distance(a[0], a[1], center, center)-a[2]-g.radius-self.margin
                        checks.append((gap, f'tool_self_collision link{c["link"]}'))
            # Fixed base and shoulder mount can intersect the infinite table
            # plane intentionally. Check movable distal arm links 3..7.
            for c, a in zip(self.capsules, caps):
                if c['link'] >= 3:
                    checks.append((float(min(a[0][2], a[1][2])-a[2]-g.table_z-g.clearance),
                                   f'arm_table link{c["link"]}'))
        return checks

    def minimum_clearance(self, q):
        return min(self.clearances(q))


class KDLContinuousIK:
    """Orocos KDL LMA, seeded ONLY from the previous trajectory configuration."""
    def __init__(self, model):
        import PyKDL as kdl
        self.kdl = kdl
        chain = kdl.Chain()
        for i, origin in enumerate(model.origins):
            chain.addSegment(kdl.Segment(f'origin{i}', kdl.Joint(kdl.Joint.Fixed), self.frame(origin)))
            if i < 7:
                chain.addSegment(kdl.Segment(f'joint{i}', kdl.Joint(kdl.Joint.RotZ)))
        chain.addSegment(kdl.Segment('tcp', kdl.Joint(kdl.Joint.Fixed), self.frame(model.tool)))
        self.chain = chain
        self.solver = kdl.ChainIkSolverPos_LMA(chain, 1e-8, 500, 1e-15)

    def frame(self, t):
        return self.kdl.Frame(self.kdl.Rotation(*t[:3, :3].ravel()), self.kdl.Vector(*t[:3, 3]))

    def solve(self, target, seed):
        q = self.kdl.JntArray(7)
        out = self.kdl.JntArray(7)
        for i, v in enumerate(seed): q[i] = float(v)
        code = self.solver.CartToJnt(q, self.frame(target), out)
        return np.array([out[i] for i in range(7)]), code
