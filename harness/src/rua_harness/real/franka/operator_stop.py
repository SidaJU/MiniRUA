"""Terminal-driven cancellation, confined to the FR3 entry point.

The signal interrupts model/SAM waits and Python cells. Controller RPCs defer
the exception until their reply has been accounted for, so an acknowledged
trajectory cannot lose its ownership ID between submission and cancellation.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import os
import select
import signal
import sys
import termios
import threading
import time
import traceback
import tty

from ...runtime.episode import Episode


class OperatorStop(KeyboardInterrupt):
    """Deliberately bypass tool-error handlers: never ask the model to retry."""


class TerminalStop:
    def __init__(self, stream=None):
        self.stream = sys.stdin if stream is None else stream
        self.reason = None
        self.requested_at = None
        self.requested_monotonic = None
        self.depth = 0
        self.cleaning = False
        self.done = threading.Event()
        self.thread = None
        self.fd = self.attributes = None
        self.handlers = {}
        self.key_reason = None

    @property
    def requested(self):
        return self.reason is not None

    def request(self, reason):
        if not self.requested:
            self.requested_at = datetime.now(timezone.utc).isoformat()
            self.requested_monotonic = time.monotonic()
            self.reason = reason

    def check(self):
        if self.requested and not self.depth and not self.cleaning:
            raise OperatorStop(self.reason)

    @contextmanager
    def defer(self, *, check=True):
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1
            if check:
                self.check()

    def _signal(self, signum, frame):
        reason = self.key_reason or ('ctrl_c' if signum == signal.SIGINT else 'sigterm')
        self.key_reason = None
        self.request(reason)
        self.check()

    def _keys(self):
        while not self.done.is_set():
            try:
                ready, _, _ = select.select([self.fd], [], [], .1)
                if not ready:
                    continue
                chars = os.read(self.fd, 32)
                if not chars:
                    return
                if b'q' in chars.lower():
                    self.key_reason = 'q'
                    os.kill(os.getpid(), signal.SIGINT)
                    return
            except (OSError, ValueError):
                return

    def __enter__(self):
        # A key pressed as the prompt appears is handled by run()'s first check.
        with self.defer(check=False):
            return self._install()

    def _install(self):
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError('The manual FR3 entry must run in the main thread')
        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                self.handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, self._signal)
            if self.stream.isatty():
                self.fd = self.stream.fileno()
                self.attributes = termios.tcgetattr(self.fd)
                tty.setcbreak(self.fd, termios.TCSANOW)  # Keep ISIG: Ctrl+C remains a signal.
                self.thread = threading.Thread(target=self._keys, name='franka-stop-key', daemon=True)
                self.thread.start()
                print('人工停止已启用：按 q（无需回车）或 Ctrl+C 停止任务并保存记录。', flush=True)
            else:
                print('人工停止已启用：非交互终端，请发送 SIGINT 或 SIGTERM。', flush=True)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        self.cleaning = True
        self.done.set()
        if self.thread is not None:
            self.thread.join(timeout=.3)
        try:
            if self.attributes is not None:
                termios.tcsetattr(self.fd, termios.TCSANOW, self.attributes)
        finally:
            for signum, handler in self.handlers.items():
                signal.signal(signum, handler)


class _ProgressGateway:
    """Announce each model wait; delegate the original request and cancellation unchanged."""
    def __init__(self, gateway, announce):
        self.gateway, self.announce = gateway, announce

    def __getattr__(self, name):
        return getattr(self.gateway, name)

    def ask(self, *args, **kwargs):
        self.announce()
        return self.gateway.ask(*args, **kwargs)


class OperatorEpisode(Episode):
    """Keep the ordinary Episode records, including a partially executed cell."""
    def __init__(self, *args, stop=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.stop = stop or TerminalStop()
        self.active_cell = None
        self.session.stop_request = self.stop
        self._record_event = self.rec.event
        self.rec.event = self._progress_event

    def _console(self, text):
        # Long state dictionaries stay complete on disk; keep terminal feedback readable.
        text = str(text)
        if len(text) > 2400:
            text = text[:1200]+'\n…（中间省略，完整内容见记录）…\n'+text[-1200:]
        try:
            print(text, flush=True)
        except OSError:
            pass  # A closed output pipe must not alter controller/cancellation handling.

    def _progress_event(self, row):
        self._record_event(row)
        kind = row.get('kind')
        if kind == 'reply':
            self._console(f"[回合 {row.get('turn')}] 模型返回，耗时 {row.get('seconds')} s，"
                          f"工具：{', '.join(row.get('calls', [])) or '无'}")
            if row.get('text'):
                self._console(row['text'])
        elif kind == 'request' and row.get('error'):
            self._console(f"[模型请求错误] {row['error']}")
        elif kind == 'franka_execution':
            job = row.get('report', {}).get('job', {})
            self._console(f"[机械臂执行] {job.get('status', 'unknown')}")
            error = job.get('final_observation', {}).get('error') or job.get('error')
            if error:
                self._console(f'[控制器错误] {error}')
        elif kind == 'error':
            self._console(f"[任务错误] {row.get('traceback', row)}")
        elif kind == 'finish':
            self._console(f"[模型结束] {row.get('status')}: {row.get('summary', '')}")

    def _setup(self):
        self._console('正在连接控制器、初始化相机和读取初始观测……')
        super()._setup()
        self.gateway = _ProgressGateway(self.gateway, lambda: self._console(
            f'[回合 {self.turns + 1}] 正在请求模型……'))
        self._console('初始化完成。')

    def _cell(self, code):
        self.stop.check()
        number = self.cells + 1
        self._console(f'[代码 {number}] 开始执行\n{code}')
        self.active_cell = {'cell': number, 'code': code, 'step_before': self.session.step,
                            'turn': self.turns, 'status': 'running'}
        try:
            with self.stop.defer():
                self.rec.write_json('active_cell.json', self.active_cell)
                self.rec.write_text(f'cells/{number:03d}.py', code)
            result = super()._cell(code)
        except OperatorStop:
            self.active_cell['status'] = 'operator_interrupted'
            raise
        else:
            self.active_cell = None
            with self.stop.defer():
                self.rec.write_json('active_cell.json', {'cell': number, 'status': 'completed'})
            self._console(f'[代码 {number}] 工具结果\n{result}')
            return result

    def _record_stop(self):
        self.end = 'operator_stop'
        controller = self.session.controller
        result = {'reason': self.stop.reason, 'requested_at_utc': self.stop.requested_at,
                  'active_cell': self.active_cell, 'success': None,
                  'arm': {'status': 'controller_not_opened', 'confirmed': True}}
        if controller is not None:
            result['arm'] = controller.stop_owned_execution()
            result['gripper_command_may_continue'] = controller.gripper_in_flight
        result['handled_after_seconds'] = round(time.monotonic() - self.stop.requested_monotonic, 3)
        self.session.operator_stop = result
        self.rec.event({'kind': 'operator_stop', **result})
        self.rec.write_json('operator_stop.json', result)
        if self.active_cell is not None:
            self.rec.write_json('active_cell.json', self.active_cell)
        if result['arm'].get('confirmed') is False:
            self.errors.append('Operator stop: arm cancellation could not be confirmed; inspect operator_stop.json')
            print('停止请求已记录，但未能确认机械臂停止；请现场确认，必要时使用物理急停。', flush=True)
        if result.get('gripper_command_may_continue'):
            print('已发出的夹爪指令可能继续完成；当前接口没有独立夹爪停止命令。', flush=True)

    def run(self):
        print(f'本次记录：{self.rec.dir.resolve()}', flush=True)
        with self.stop:
            try:
                self.stop.check()
                self._setup()
                self.stop.check()
                self._loop()
            except OperatorStop:
                pass  # The finally block handles cancellation before closing resources.
            except Exception as exc:
                self.end = 'error'
                self.errors.append(f'{type(exc).__name__}: {exc}')
                self.rec.event({'kind': 'error', 'traceback': traceback.format_exc()})
            finally:
                # Repeated keys/signals cannot interrupt owned-job cancellation or log saving.
                self.stop.cleaning = True
                try:
                    if self.stop.requested:
                        print('正在停止本次任务并保存记录……', flush=True)
                        self._record_stop()
                except Exception as exc:
                    self.errors.append(f'Operator stop recording: {type(exc).__name__}: {exc}')
                    print(f'停止记录写入异常：{exc}', flush=True)
                finally:
                    self._wrap_up()
        if self.end == 'operator_stop':
            print(f'任务已人工停止，记录：{self.rec.dir.resolve()}', flush=True)
        else:
            self._console(f'任务已结束：{self.end}；记录：{self.rec.dir.resolve()}')
        if self.errors:
            self._console('\n'.join(self.errors))

