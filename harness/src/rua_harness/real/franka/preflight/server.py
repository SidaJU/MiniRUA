"""Server-side packet revalidation and JointPositions job supervision.

Imported by the staged NUC server. No robot connection is created here.
"""
import copy
import time
import uuid
import numpy as np
import gevent

from ..table_guard import TableHeightGuard
from ..tcp_path import rigid, gripper_target_complete
from . import VERSION
from .model import FR3Model
from .planner import Planner, pose_error
from .spline import JointSpline


def verify_start(state, packet):
    if state.get('error') or not state.get('connected') or not 0 <= state.get('state_age_seconds', -1) < .2:
        raise RuntimeError('Fresh healthy robot state required for joint preflight')
    if state.get('controlling'):
        raise RuntimeError('Checked trajectory cannot take over active control')
    for name in ('q', 'q_d', 'dq', 'dq_d', 'ddq_d'):
        values = np.asarray(state[name], dtype=float)
        if values.shape != (7,) or not np.isfinite(values).all():
            raise RuntimeError('Invalid actual/desired joint state')
    tool = np.asarray(state['F_T_EE']).reshape(4, 4, order='F')
    if not np.allclose(tool, packet['flange_tcp'], atol=1e-7, rtol=0):
        raise RuntimeError('Tool changed after joint planning')
    for name, limit in [('dq', .01), ('dq_d', 1e-4), ('ddq_d', 1e-3)]:
        if np.max(np.abs(state[name])) >= limit: raise RuntimeError('Checked joint path requires stationary actual and desired joints')
    q0 = np.asarray(packet['start_q'])
    if np.max(np.abs(q0-np.asarray(state['q_d']))) > 1e-5 or np.max(np.abs(q0-np.asarray(state['q']))) > .003:
        raise RuntimeError('Joint start changed after preview; no checked trajectory submitted')


def prepare(server, packet, guard_config):
    server._check_command_owner()
    if packet.get('version') != VERSION: raise ValueError('Checked joint packet version mismatch')
    if not hasattr(server._bridge, 'start_checked_joint_path'):
        raise RuntimeError('Native JointPositions extension missing; no fallback')
    packet = copy.deepcopy(packet)
    guard = TableHeightGuard(guard_config)
    if not guard.enabled or guard.reference_f_t_ee is None:
        raise RuntimeError('Checked hardware execution requires the existing table/reference-frame configuration')
    curve = JointSpline(packet['times'], packet['coefficients'])
    model = FR3Model(rigid(packet['flange_tcp']), guard=guard)
    curve.validate(model.low, model.high)
    if not np.allclose(curve.sample(0), packet['start_q'], atol=1e-8, rtol=0): raise ValueError('Spline start mismatch')
    if not .01 <= float(packet['speed']) <= .25:
        raise ValueError('Invalid operator Cartesian speed')
    if float(np.sum(curve.peaks()[0])) > .9+1e-8: raise ValueError('Checked spline exceeds angular speed')
    target = rigid(packet['final_tcp'])
    dp, dr = pose_error(model.fk(curve.sample(curve.duration)), target)
    if dp > 1e-5 or dr > 1e-4: raise ValueError('Spline final pose mismatch')
    closure = packet.get('closure')
    if closure is not None and (isinstance(closure, bool) or float(closure) not in (0., 1.)):
        raise ValueError('Invalid binary gripper target')
    if closure is not None and server._gripper is None: raise RuntimeError('Gripper is not configured')
    state = server._state()
    verify_start(state, packet)
    actual = np.asarray(state['O_T_EE']).reshape(4, 4, order='F')
    dp, dr = pose_error(model.fk(state['q']), actual)
    if dp > .0005 or dr > .003: raise RuntimeError('FR3 model/frame does not match reported pose')
    # Recheck exact packet, not a reconstructed TCP path or a new IK solution.
    checker = Planner(model.tool, guard=guard, solver=object())
    checker.started = time.monotonic()
    checker.check_start(np.asarray(packet['start_q']))
    diagnostics = checker.check_curve(curve)
    if checker.cartesian_speed_bound(curve) > packet['speed']+1e-8:
        raise ValueError('Checked spline exceeds operator Cartesian speed')
    verify_start(server._state(), packet)
    token = uuid.uuid4().hex
    server._checked_preview = dict(token=token, created=time.monotonic(), packet=packet, curve=curve)
    return dict(token=token, version=VERSION, duration_seconds=curve.duration,
                diagnostics=diagnostics, motion_executed=False)


def execute(server, token, scheduler_type):
    server._check_command_owner()
    saved = getattr(server, '_checked_preview', None)
    if not saved or token != saved['token'] or time.monotonic()-saved['created'] > 60.:
        raise RuntimeError('Checked trajectory preview expired or unknown; no submission')
    verify_start(server._state(), saved['packet'])
    if not server.get_service_status()['motion_allowed']: raise RuntimeError('Motion disabled by deployment')
    packet, curve = saved['packet'], saved['curve']
    if packet['closure'] is not None:
        server._gripper_initial = server._gripper.check_motion() or server._gripper.state()
    server._checked_preview = None # single-use, including uncertain submissions
    server._chunk_cancelled = False
    server._vla_lease = None
    server._chunk = dict(id=uuid.uuid4().hex, status='running', checked_joint_version=VERSION,
        control_backend='libfranka.JointPositions', duration_seconds=curve.duration,
        started_unix_ns=time.time_ns(), elapsed_seconds=0., gripper_targets_sent=0,
        motion_executed=False, error=None, final_observation=None)
    server._chunk_trace = JointTrace()
    server._chunk_task = gevent.spawn(run, server, packet, curve, scheduler_type)
    return server.get_action_chunk_status()


class JointTrace:
    def __init__(self): self.samples = []
    def record(self, state, curve, t):
        if len(self.samples) >= 13000: return
        self.samples.append(dict(robot_time_seconds=state['robot_time'], elapsed_seconds=t,
            joint_positions=list(state['q']), desired_joint_positions=list(state['q_d']),
            command_joint_positions=curve.sample(t).tolist(),
            O_T_EE=list(state['O_T_EE']), control_backend='libfranka.JointPositions'))
    def summary(self):
        return dict(sample_count=len(self.samples), control_backend='libfranka.JointPositions',
                    max_joint_tracking_error_rad=max((float(np.max(np.abs(np.asarray(s['joint_positions'])-s['command_joint_positions']))) for s in self.samples), default=None))


def run(server, packet, curve, scheduler_type):
    started = time.monotonic()
    worker = None
    error, outcome, submitted = None, 'failed', False
    grip_sent = None
    def healthy():
        s = server._state()
        if server._chunk_cancelled: raise RuntimeError('Checked job cancelled')
        if s.get('error'): raise RuntimeError(s['error'])
        if s.get('control_profile') != 'checked_joint' or s.get('cartesian_phase') not in ('armed', 'running', 'completed'):
            raise RuntimeError('Checked native control stopped: '+str(s.get('joint_stop_reason', '')))
        return s
    try:
        if server._chunk_cancelled:
            raise RuntimeError('Checked job cancelled before native submission')
        # Start and arm atomically with an immutable, natively revalidated path.
        server._bridge.start_checked_joint_path(curve.times.tolist(), curve.coefficients.tolist())
        submitted = True
        server._chunk['motion_executed'] = None  # submitted; physical extent not yet observed
        deadline = time.monotonic()+.2
        while not server._bridge.snapshot().get('cartesian_ready'):
            if time.monotonic() > deadline: raise RuntimeError('Checked joint control did not start')
            if server._bridge.snapshot().get('error'): raise RuntimeError(server._bridge.snapshot()['error'])
            gevent.sleep(.002)
        if packet['closure'] is not None: worker = scheduler_type(server._gripper, healthy, server._gripper_initial)
        last = time.monotonic()
        while True:
            now = time.monotonic()
            if now-last > .1: raise RuntimeError('Checked job scheduler delayed over 100 ms')
            last = now
            s = healthy()
            phase, t = s['cartesian_phase'], s['cartesian_elapsed_seconds']
            if phase != 'completed': server._bridge.checked_joint_heartbeat()
            server._chunk_trace.record(s, curve, t)
            server._chunk.update(elapsed_seconds=now-started, native_path_elapsed_seconds=t,
                                 motion_executed=phase in ('running', 'completed'))
            if worker is not None and grip_sent is None and phase in ('running', 'completed'):
                worker.submit(0, packet['closure']); grip_sent = now
            grip_done = worker is None or (worker.sent == 1 and gripper_target_complete(worker.snapshot(), packet['closure']))
            if not grip_done and grip_sent is not None and now-grip_sent > 12.:
                raise RuntimeError('Gripper did not complete within 12 seconds')
            if phase == 'completed' and grip_done:
                outcome = 'completed'; break
            if now-started > max(curve.duration+2., 12. if worker else 0.)+1.:
                raise RuntimeError('Checked trajectory completion deadline exceeded')
            gevent.sleep(.01)
    except Exception as exc:
        error = str(exc)
    finally:
        if submitted:
            server._bridge.disarm()
        if worker is not None:
            try: worker.close()
            except Exception as exc: outcome, error = 'failed', 'Gripper cleanup failed: '+str(exc)
            server._chunk['gripper_targets_sent'] = worker.sent
        until, resting_since, confirmed = time.monotonic()+2., None, False
        while time.monotonic() < until:
            s = server._bridge.snapshot()
            rest = (s.get('connected') and not s.get('error') and not s.get('controlling')
                    and 0 <= s.get('state_age_seconds', -1) < .2 and np.max(np.abs(s.get('dq', [float('inf')]))) < .01)
            if rest:
                if resting_since is None: resting_since = time.monotonic()
                if time.monotonic()-resting_since >= .1: confirmed=True; break
            else: resting_since = None
            if not s.get('controlling') and s.get('error'):
                error = '; '.join(filter(None, (error, s['error']))); break
            gevent.sleep(.01)
        if not confirmed: outcome, error = 'failed', '; '.join(filter(None, (error, 'Standstill not confirmed after checked joint path')))
        if outcome == 'completed':
            actual = np.asarray(s['O_T_EE']).reshape(4, 4, order='F')
            dp, dr = pose_error(actual, np.asarray(packet['final_tcp']))
            if dp >= .003 or dr >= .02: outcome, error = 'failed', 'Actual final TCP outside tolerance'
        if server._chunk_cancelled: outcome = 'cancelled' if confirmed else 'failed'
        try: observation = server.get_observation_state()
        except Exception as exc: observation = {'error': str(exc)}
        server._chunk.update(status=outcome, error=error, stop_confirmed=confirmed,
            native_path_submitted=submitted, finished_unix_ns=time.time_ns(), final_observation=observation)
