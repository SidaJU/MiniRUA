"""Operator-only DROID home, open gripper, lock brakes and request FR3 shutdown."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import queue
import subprocess
import threading
import time

from . import startup_reset
from .operator_stop import OperatorStop, TerminalStop


class Records:
    """Small operation log; no model, cameras or episode summary."""
    def __init__(self, root):
        self.dir = Path(root)/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        self.dir.mkdir(parents=True, exist_ok=False)

    def write_json(self, name, value):
        (self.dir/name).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')

    def event(self, value):
        with (self.dir/'events.jsonl').open('a') as out:
            out.write(json.dumps(dict(time_utc=datetime.now(timezone.utc).isoformat(), **value))+'\n')


def desk_command(config, mode):
    if mode not in ('self-test', 'serve'):
        raise ValueError('Invalid shutdown helper mode')
    command = startup_reset.ssh_command(config, 'self-test')
    command[-1] = 'rua_harness-shutdown '+mode
    return command


class DeskClient:
    """Keep the same Desk control token from preflight through shutdown."""
    def __init__(self, config, records, stop):
        self.records, self.stop = records, stop
        self.incoming = queue.Queue()
        self.stderr = (records.dir/'desk_stderr.log').open('wb')
        try:
            self.process = subprocess.Popen(desk_command(config, 'serve'), stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=self.stderr,
                                            start_new_session=True)
        except BaseException:
            self.stderr.close()
            raise
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                self.incoming.put(line)
        finally:
            self.incoming.put(None)

    def request(self, command, timeout=40.):
        self.stop.check()
        self.records.event({'kind': 'desk_request', 'command': command})
        self.process.stdin.write((command+'\n').encode())
        self.process.stdin.flush()
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            self.stop.check()
            try:
                line = self.incoming.get(timeout=.05)
            except queue.Empty:
                continue
            if line is None:
                raise RuntimeError('Desk helper disconnected; last action is unconfirmed, no retry')
            reply = json.loads(line)
            self.records.event({'kind': 'desk_reply', **reply})
            if reply.get('command') != command or not reply.get('ok'):
                raise RuntimeError(reply.get('error', 'Unexpected Desk reply'))
            return reply
        raise TimeoutError('Desk '+command+' reply timed out; last action is unconfirmed, no retry')

    def close(self):
        # EOF cancels the remaining sequence; the remote helper never shuts down
        # in its cleanup. An already submitted Desk request cannot be undone.
        try:
            self.process.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        try:
            self.process.wait(timeout=3.)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=2.)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2.)
        self.reader.join(timeout=1.)
        self.process.stdout.close()
        self.stderr.close()


def require_idle(rpc):
    status = rpc.get_service_status()
    if status.get('controlling') is not False or rpc.get_action_chunk_status().get('status') == 'running':
        raise RuntimeError('Controller/job active; stop the Harness first. No takeover.')


def require_empty_gripper(rpc, *, opened=False):
    grip = rpc.get_gripper_state()
    raw = grip.get('raw', {})
    if (not grip.get('available') or not grip.get('ready') or not grip.get('motion_enabled')
            or raw.get('fault_code') != 0 or raw.get('object_state') != 3
            or grip.get('object_detected') is not False):
        raise RuntimeError('Empty, stationary, fault-free gripper not confirmed; remove held objects first.')
    if opened and (raw.get('requested_position') != 0 or raw.get('position', 255) > 5):
        raise RuntimeError('Full-open gripper feedback changed; lock/shutdown not sent')


def execute(config, records, stop, rpc, desk, *, resetter=startup_reset.reset_and_open):
    report = {'reset_completed': False, 'gripper_opened': False, 'brakes_locked': False,
              'shutdown_attempted': False, 'shutdown_acknowledged': False, 'status': 'running'}
    try:
        stop.check()
        require_idle(rpc)
        require_empty_gripper(rpc)
        print('[关机 1/4] 检查 Desk 控制权；要求 FCI 已开启、关节已解锁。', flush=True)
        prepared = desk.request('prepare')
        if not prepared.get('prepared'):
            raise RuntimeError('Desk preparation not confirmed')
        stop.check()
        print('[关机 2/4] 回 DROID 0 位并开爪（关节速度上限 0.1 rad/s）。', flush=True)
        reset = resetter(config, records, stop, allow_motion=True, rpc=rpc)
        if reset.get('status') != 'completed' or not reset.get('gripper_opened'):
            raise RuntimeError('Reset/open feedback not confirmed')
        report.update(reset_completed=True, gripper_opened=True)
        stop.check()
        require_idle(rpc)
        state, _ = rpc.get_robot_state()
        startup_reset.verify_home(state)
        require_empty_gripper(rpc, opened=True)
        with stop.defer():
            rpc.kill_controller()
        status = rpc.get_service_status()
        if status.get('connected') is not False or status.get('controlling') is not False:
            raise RuntimeError('Reader/controller disconnect not confirmed; FCI left unchanged')
        print('[关机 3/4] 关闭 FCI，锁闸并核对 LOCKED。', flush=True)
        locked = desk.request('lock')
        if locked.get('brakes_locked') is not True or locked.get('fci') != 'Inactive':
            raise RuntimeError('FCI off / brakes locked not confirmed; shutdown not sent')
        report['brakes_locked'] = True
        records.write_json('shutdown.json', report)
        stop.check()
        print('[关机 4/4] 锁闸已确认，发送 FR3 控制柜关机请求。', flush=True)
        # Once sent, q cannot retract a shutdown request. A lost response is
        # recorded as uncertain, never promoted to success on network loss.
        report['shutdown_attempted'] = True
        records.write_json('shutdown.json', report)
        reply = desk.request('shutdown')
        if reply.get('shutdown_acknowledged') is not True:
            raise RuntimeError('Shutdown acknowledgement missing; do not retry automatically')
        report.update(shutdown_acknowledged=True, status='shutdown_requested')
        return report
    except BaseException as exc:
        report.update(status='shutdown_uncertain' if report['shutdown_attempted'] else 'stopped',
                      error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        records.write_json('shutdown.json', report)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true', help='Reset, open, lock, and shut down FR3')
    mode.add_argument('--check', action='store_true', help='Check installed helpers only; no robot connection')
    ap.add_argument('--robot-config', type=Path, default=Path('config/fr3.local.json'))
    ap.add_argument('--records', type=Path, default=Path('results/shutdown'))
    args = ap.parse_args(argv)
    if not args.execute and not args.check:
        print('计划：DROID 0 位 → 开爪 → 关闭 FCI → 确认锁闸 → FR3 shutdown。\n'
              '执行：bash scripts/franka_shutdown.sh --execute\n'
              '先退出 Harness、清空夹爪和回零路径；Desk 控制台如占有控制权，先输入 release。')
        return 0
    config = json.loads(args.robot_config.read_text())
    if args.check:
        for command in (startup_reset.ssh_command(config, 'self-test'), desk_command(config, 'self-test')):
            probe = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15.)
            if probe.returncode:
                print((probe.stderr+probe.stdout)[-2000:])
                return 1
            print(probe.stdout.strip())
        return 0
    records = Records(args.records)
    print('关机记录：'+str(records.dir.resolve()), flush=True)
    lock_path = Path.home()/'.local/state/rua_harness/franka.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with lock_path.open('a') as lock, TerminalStop() as stop:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('Another Harness/operator owns franka.lock; stop it first') from None
            import zerorpc
            rpc = zerorpc.Client(timeout=8.)
            desk = None
            try:
                rpc.connect(config['control_rpc'])
                with stop.defer():
                    desk = DeskClient(config, records, stop)
                execute(config, records, stop, rpc, desk)
            finally:
                with stop.defer(check=False):
                    if desk is not None:
                        desk.close()
                    rpc.close()
        print('已回零、开爪、锁闸，FR3 已确认关机请求。\n'
              '等控制柜两个大风扇完全停止后，再把背后总开关拨到 ○；再次上电至少间隔 3 分钟。')
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        if not (records.dir/'shutdown.json').exists():
            records.write_json('shutdown.json', {'status': 'stopped', 'error': str(exc),
                                                'shutdown_attempted': False})
        print(f'已停止：{exc}\n未确认的步骤不会自动重试。记录：{records.dir.resolve()}', flush=True)
        return 130 if isinstance(exc, (KeyboardInterrupt, OperatorStop)) else 1


if __name__ == '__main__':
    raise SystemExit(main())
