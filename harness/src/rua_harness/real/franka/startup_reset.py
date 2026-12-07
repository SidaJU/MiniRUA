"""Operator startup only: official JointPositions reset, verify, then open.

Called with the session lock held. One allowlisted native startup recovery;
collision reflex recovery only with operator-clearance-on-launch configuration;
no out-of-bounds retreat or motion retry. A native stdin heartbeat stops the arm when the client disappears.
"""
from contextlib import nullcontext
import json
import math
from pathlib import Path
import subprocess
import time

HOME = (0., -.3133517841405198, 0., -1.9989830765887404, 0., 1.6856312924482206, 0.)
HOME_XYZ_M = (.46, 0., .44)
PROFILE = 'raised_home_recovery_v2_20261130'
TCP_SPEED_LIMIT_M_S = .15
JOINT_SPEED_LIMIT_RAD_S = .4


def verify_native_profile(stdout):
    """Fail before disconnect/motion if workstation and native helper disagree."""
    try:
        profiles = [json.loads(line) for line in stdout.splitlines() if line.startswith('{')]
        profile, = [p for p in profiles if p.get('profile') == PROFILE]
        q = profile['target_joints_rad']
        if (len(q) != 7 or not all(math.isfinite(v) for v in q) or
                max(abs(a-b) for a, b in zip(q, HOME)) > 1e-10 or
                profile['tcp_speed_limit_m_s'] != TCP_SPEED_LIMIT_M_S or
                profile['joint_speed_limit_rad_s'] != JOINT_SPEED_LIMIT_RAD_S):
            raise ValueError('Target/speed mismatch')
    except (ValueError, TypeError, KeyError) as exc:
        raise RuntimeError('NUC reset profile mismatch; no robot access') from exc


def ssh_command(config, mode):
    if mode not in ('self-test', 'reset', 'reset-startup', 'recover-startup',
                    'reset-confirmed-startup', 'recover-confirmed-startup'):
        raise ValueError('Unsupported startup reset operation')
    setup = config.get('startup_reset', {})
    host = setup.get('ssh_host', config.get('nuc', ''))
    if not host or host.startswith('-') or any(c.isspace() for c in host):
        raise ValueError('A NUC SSH host is required for startup reset')
    key = Path(setup.get('ssh_identity', '~/.ssh/id_ed25519_droid_nuc')).expanduser()
    return ['ssh', '-T', '-i', str(key), '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes',
            '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=5',
            host, 'rua_harness-reset '+mode]


def verify_home(state):
    q, dq = state['joint_positions'], state['joint_velocities']
    if (len(q) != 7 or len(dq) != 7 or
            not all(math.isfinite(v) for v in (*q, *dq)) or
            max(abs(a-b) for a, b in zip(q, HOME)) >= .003 or
            max(abs(v) for v in dq) >= .01 or state['robot_mode'] != 1):
        raise RuntimeError('Startup reset final pose/idle state not confirmed; gripper not opened')


def run_native(command, log_path, stop, *, popen=subprocess.Popen, clock=time.monotonic, sleep=time.sleep):
    """One native execution; q/Ctrl+C/EOF stop it before returning to the caller."""
    def check():
        if stop is not None:
            stop.check()
    check()
    with Path(log_path).open('wb') as output:
        process = None
        try:
            # Account for the process before a cancellation may raise.
            with stop.defer() if stop is not None else nullcontext():
                process = popen(command, stdin=subprocess.PIPE, stdout=output,
                                stderr=subprocess.STDOUT, start_new_session=True)
            deadline, announce = clock()+75., clock()+5.
            while process.poll() is None:
                check()
                if clock() > deadline:
                    raise TimeoutError('Startup reset exceeded 75 seconds; no retry')
                process.stdin.write(b'p')
                process.stdin.flush()
                if clock() >= announce:
                    print('[启动准备] 正在执行……按 q / Ctrl+C 可停止。', flush=True)
                    announce = clock()+5.
                sleep(.05)
            if process.returncode:
                raise RuntimeError('Official reset failed: '+Path(log_path).read_text(errors='replace')[-2500:])
            check()
        finally:
            if process is not None:
                # Stop heartbeats even for exceptions / model-independent signals.
                with stop.defer(check=False) if stop is not None else nullcontext():
                    if process.stdin is not None and not process.stdin.closed:
                        try:
                            if process.poll() is None:
                                process.stdin.write(b'q'); process.stdin.flush()
                        except (BrokenPipeError, OSError):
                            pass
                        finally:
                            process.stdin.close()
                    try:
                        process.wait(timeout=5.)
                    except subprocess.TimeoutExpired as exc:
                        # EOF/heartbeat loss has reached the native watchdog, but
                        # an SSH exit alone cannot prove physical stop completion.
                        process.terminate()
                        try:
                            process.wait(timeout=2.)
                        except subprocess.TimeoutExpired:
                            process.kill(); process.wait(timeout=2.)
                        raise RuntimeError('Reset stop unconfirmed; task will not start') from exc


def reset_and_open(config, records, stop, *, allow_motion=False, rpc=None,
                   native_runner=run_native, command_check=subprocess.run, reset_home=True):
    if not allow_motion:
        raise RuntimeError('Startup reset requires motion authorization')
    def check():
        if stop is not None:
            stop.check()
    clearance_confirmed = config.get('startup_recovery', {}).get('operator_clearance_on_launch') is True
    report = {'status': 'running', 'target_joints_rad': HOME, 'profile': PROFILE,
              'target_tcp_xyz_m': HOME_XYZ_M, 'tcp_speed_limit_m_s': TCP_SPEED_LIMIT_M_S,
              'joint_speed_limit_rad_s': JOINT_SPEED_LIMIT_RAD_S,
              'backend': 'libfranka.JointPositions', 'gripper_opened': False,
              'write_rpc_calls': 0, 'reset_home': bool(reset_home), 'recovery_policy': 'operator_confirmed_reflex_once' if clearance_confirmed else 'allowlisted_once',
              'operator_clearance_on_launch': clearance_confirmed,
              'native_recovery_events': []}
    started = time.monotonic()
    record_stem = 'startup_reset' if reset_home else 'startup_recovery'
    log_path = records.dir/(record_stem+'_native.log')
    owned_rpc = rpc is None
    disconnected = False
    def call(name, *args, write=False):
        check()
        with stop.defer() if stop is not None else nullcontext():
            records.event({'kind': 'startup_reset_rpc', 'method': name, 'write': write})
            if write:
                report['write_rpc_calls'] += 1
            return getattr(rpc, name)(*args)
    try:
        check()
        if clearance_confirmed:
            print('[启动准备] 按约定，启动表示现场已确认无干扰、无接触或受压；包括碰撞反射在内的允许故障最多清除一次。', flush=True)
        else:
            print('[启动准备] 检查故障；允许的故障最多恢复一次，碰撞/受力/越界故障停止启动。', flush=True)
        if reset_home:
            print('[回零] 按关节轨迹回新初始位 (0.46, 0, 0.44) m，末端限速 15 cm/s，再打开夹爪。', flush=True)
        # No robot access: verify authentication and the installed native helper.
        probe = command_check(ssh_command(config, 'self-test'), capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=10.)
        if probe.returncode:
            raise RuntimeError('NUC reset helper unavailable: '+(probe.stderr+probe.stdout)[-2000:])
        verify_native_profile(probe.stdout)
        check()
        if owned_rpc:
            import zerorpc
            rpc = zerorpc.Client(timeout=8.)
            rpc.connect(config['control_rpc'])
        status = call('get_service_status')
        if status.get('controlling') or not status.get('motion_allowed'):
            raise RuntimeError('Active controller or motion disabled; no takeover')
        job = call('get_action_chunk_status')
        if job.get('status') == 'running':
            raise RuntimeError('Another arm job is running; no takeover')
        # Close only the idle reader. Native reset independently requires idle,
        # no current robot errors, stationary joints and normal position bounds.
        # Mark before the call so cancellation after its acknowledgement still
        # restores the read-only reader in finally.
        disconnected = True
        call('kill_controller', write=True)
        mode = ('reset-' if reset_home else 'recover-') + ('confirmed-startup' if clearance_confirmed else 'startup')
        native_runner(ssh_command(config, mode), log_path, stop)
        check()
        call('launch_robot', write=True)
        disconnected = False
        status = call('get_service_status')
        if status.get('controlling') or status.get('error') or not status.get('connected'):
            raise RuntimeError('Read-only controller reconnection not confirmed')
        state, _ = call('get_robot_state')
        if not reset_home:
            dq = state['joint_velocities']
            if (state['robot_mode'] != 1 or len(dq) != 7 or
                    not all(math.isfinite(v) and abs(v) < .01 for v in dq)):
                raise RuntimeError('Startup recovery final idle state not confirmed')
            report.update(status='completed', final_joints_rad=state['joint_positions'])
            print('[启动准备] 已确认无故障且静止；继续初始化任务。', flush=True)
            return report
        verify_home(state)
        report['final_joints_rad'] = state['joint_positions']
        grip = call('get_gripper_state')
        if (not grip.get('available') or not grip.get('ready') or
                not grip.get('motion_enabled') or grip.get('raw', {}).get('fault_code') != 0):
            raise RuntimeError('Gripper not ready; task will not start')
        # ZeroRPC transmits positional arguments, not keyword arguments.
        call('update_gripper', 0., False, False, write=True)
        end = time.monotonic()+5.
        while time.monotonic() < end:
            check()
            grip = call('get_gripper_state')
            raw = grip.get('raw', {})
            if (grip.get('available') and grip.get('ready') and raw.get('fault_code') == 0 and
                    raw.get('requested_position') == 0 and raw.get('position', 255) <= 5 and
                    raw.get('object_state') == 3):
                report.update(status='completed', gripper_opened=True, gripper=grip)
                break
            time.sleep(.05)
        else:
            raise RuntimeError('Gripper full-open feedback not confirmed; task will not start')
        check()
        print('[回零] 已到新初始位、夹爪全开。', flush=True)
        return report
    except BaseException as exc:
        report.update(status='stopped' if isinstance(exc, KeyboardInterrupt) else 'failed',
                      error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        # Reconnect only the reader after failure; never resume/recover motion or
        # open the gripper from cleanup. Native_runner stops before it returns.
        with stop.defer(check=False) if stop is not None else nullcontext():
            if disconnected and rpc is not None:
                try:
                    rpc.launch_robot()
                except Exception as exc:
                    report['reader_reconnect_error'] = str(exc)
            if owned_rpc and rpc is not None:
                rpc.close()
            report['duration_s'] = round(time.monotonic()-started, 3)
            if log_path.exists():
                for line in log_path.read_text(errors='replace').splitlines():
                    try:
                        event = json.loads(line)
                    except (ValueError, TypeError):
                        continue
                    if isinstance(event, dict) and event.get('phase') in (
                            'initial', 'startup_recovery', 'after_startup_recovery'):
                        report['native_recovery_events'].append(event)
                report['automatic_error_recovery_calls'] = max(
                    (e.get('automatic_error_recovery_calls', 0)
                     for e in report['native_recovery_events']), default=0)
            records.write_json(record_stem+'.json', report)
            records.event({'kind': record_stem, **report})
