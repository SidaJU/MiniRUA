"""NUC job supervision for libfranka CartesianPose; no Python joint IK/servo.

Installed beside fr3_server.py. The 1 kHz native bridge owns path sampling,
internal-IK feedback guards and official Robot::stop cancellation. Python owns
job records, the 250 ms heartbeat and Robotiq's independent wall-time deadline.
"""
import time
import gevent
import numpy as np
from scipy.spatial.transform import Rotation


def run_official_tcp(server, plan, trace_type, gripper_type, gripper_complete):
    start_ns = time.monotonic_ns()
    started = start_ns / 1e9
    server._chunk_trace = trace_type(plan, start_ns)
    worker = None
    outcome, error = 'failed', None
    last_tick = started
    grip_sent_at = None
    submitted = False

    def healthy():
        if server._chunk_cancelled:
            raise RuntimeError('TCP job cancelled before gripper submission')
        s = server._state()
        phase = s.get('cartesian_phase')
        if phase not in ('armed', 'running', 'completed'):
            raise RuntimeError('Official Cartesian control stopped: '+str(s.get('cartesian_stop_reason', phase)))
        return s

    try:
        state = healthy()
        if state.get('control_profile') != 'official_cartesian':
            raise RuntimeError('TCP job requires official Cartesian arming; no joint-DLS fallback')
        if plan.gripper is not None:
            worker = gripper_type(server._gripper, healthy, server._gripper_initial)
        # A complete bounded path, sent exactly once; no 100 Hz pose/joint staircase.
        initial = plan.start @ plan.tcp_ee
        server._bridge.cartesian_path(initial.flatten(order='F').tolist(),
            plan.goal.flatten(order='F').tolist(), plan.flange_tcp.flatten(order='F').tolist(),
            plan.flange_ee.flatten(order='F').tolist(), plan.duration, plan.joint_speed_limit,
            plan.speed_cap, plan.minimum_ee_z, plan.guard_flange_ee.flatten(order='F').tolist())
        submitted = True
        while True:
            now = time.monotonic()
            elapsed = now-started
            if server._chunk_cancelled:
                outcome = 'cancelled'
                break
            if now-last_tick > .1:
                raise RuntimeError('TCP supervisor delayed over 100 ms; stopping')
            last_tick = now
            state = healthy()
            phase = state['cartesian_phase']
            native_elapsed = float(state.get('cartesian_elapsed_seconds', 0.))
            if state.get('cartesian_started_monotonic_ns', 0):
                server._chunk_trace.started_ns = state['cartesian_started_monotonic_ns']
            if phase != 'completed':
                server._bridge.cartesian_heartbeat()
            sample = server._chunk_trace.record(state, server._pose(state), command_elapsed=native_elapsed)
            if sample is not None:
                sample.update(control_backend='libfranka.CartesianPose', ik_backend='Franka Control internal IK',
                              native_path_elapsed_seconds=native_elapsed,
                              command_joint_positions=None, command_joint_velocities=None)
                # Log the actual commanded reference reported by Control, including
                # its filter, against the same timestamped measured state.
                if 'O_T_EE_c' in state:
                    commanded = np.asarray(state['O_T_EE_c']).reshape(4,4,order='F')
                    actual = np.asarray(state['O_T_EE']).reshape(4,4,order='F')
                    delta = actual[:3,3]-commanded[:3,3]
                    sample.update(reference=np.r_[commanded[:3,3], Rotation.from_matrix(commanded[:3,:3]).as_euler('xyz')].tolist(),
                        reference_velocity=state.get('O_dP_EE_c'), reference_elapsed_seconds=native_elapsed,
                        reference_source='Franka O_T_EE_c', position_error_xyz_m=delta.tolist(),
                        position_error_m=float(np.linalg.norm(delta)),
                        orientation_error_rad=float((Rotation.from_matrix(actual[:3,:3])*Rotation.from_matrix(commanded[:3,:3]).inv()).magnitude()))
            server._chunk['motion_executed'] = phase in ('running', 'completed')
            server._chunk['elapsed_seconds'] = elapsed
            server._chunk['native_path_elapsed_seconds'] = native_elapsed
            if worker is not None and grip_sent_at is None and phase in ('running', 'completed'):
                grip_sent_at = now
                worker.submit(0, plan.gripper[0])
            grip_done = worker is None
            if worker is not None:
                grip = worker.snapshot()
                if sample is not None:
                    sample['gripper'] = grip
                grip_done = worker.sent == 1 and gripper_complete(grip, plan.gripper[0])
                if not grip_done and grip_sent_at is not None and now-grip_sent_at > plan.gripper_timeout_seconds:
                    raise RuntimeError('Gripper target not confirmed within 12 seconds of scheduled command; no retry')
            if phase == 'completed' and grip_done:
                outcome = 'completed'
                break
            # Native path must finish independently of any remaining gripper wait.
            if phase != 'completed' and elapsed > plan.duration + plan.arm_settle_timeout_seconds + .5:
                raise RuntimeError('Official Cartesian path did not finish within its bounded deadline')
            if elapsed > plan.completion_deadline_seconds + .5:
                raise RuntimeError('Official Cartesian job exceeded completion deadline')
            gevent.sleep(.01)
    except Exception as exc:
        error = str(exc)
        if server._chunk_cancelled:
            outcome = 'cancelled'
    finally:
        server._bridge.disarm()
        if worker is not None:
            try:
                worker.close()
            except Exception as exc:
                outcome, error = 'failed', 'Gripper cleanup failed: '+str(exc)
            finally:
                server._chunk['gripper_targets_sent'] = worker.sent
        # Disarm only this job's native session. The C++ supervisor calls Robot::stop
        # for cancellation/faults; normal completion already returned MotionFinished.
        deadline = time.monotonic()+2.
        settled_since = None
        stop_confirmed = False
        observation = None
        while time.monotonic() < deadline:
            s = server._bridge.snapshot()
            rest = (s.get('connected') and not s.get('error') and not s.get('controlling') and
                    0 <= s.get('state_age_seconds', float('inf')) < .2 and
                    np.max(np.abs(s.get('dq', [float('inf')]))) < .01)
            if rest:
                if settled_since is None:
                    settled_since = time.monotonic()
                if time.monotonic()-settled_since >= .1:
                    stop_confirmed = True
                    break
            else:
                settled_since = None
            if not s.get('controlling') and s.get('error'):
                error = '; '.join(filter(None, (error, s['error'])))
                break
            gevent.sleep(.01)
        if not stop_confirmed:
            outcome = 'failed'
            error = '; '.join(filter(None, (error, 'Robot standstill not confirmed after Cartesian stop')))
        elif server._chunk_cancelled:
            outcome = 'cancelled'
        if outcome == 'completed':
            # A finish label alone is insufficient: verify the actual final EE.
            try:
                actual = server._pose(server._state())
                target = plan.sample(plan.duration)[0]
                angle = (Rotation.from_euler('xyz', actual[3:]) * Rotation.from_euler('xyz', target[3:]).inv()).magnitude()
                if np.linalg.norm(actual[:3]-target[:3]) >= .003 or angle >= .02:
                    outcome, error = 'failed', 'Actual EE pose outside final Cartesian tolerance'
            except Exception as exc:
                outcome, error = 'failed', 'Final Cartesian feedback unavailable: '+str(exc)
        try:
            s = server._state()
            server._chunk_trace.record(s, server._pose(s), phase='after_stop')
            observation = server.get_observation_state()
        except Exception as exc:
            observation = {'error': str(exc)}
        server._chunk.update(status=outcome, error=error, stop_confirmed=stop_confirmed,
            native_path_submitted=submitted, finished_unix_ns=time.time_ns(), final_observation=observation)
