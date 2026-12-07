"""RuaHarness's unchanged Episode/Kernel/ArmHost over native RoboLab."""
from rua_harness.benches.session import ArmSession, SimError

from .host import RoboLabHost


class RoboLabSession(ArmSession):
    bench = 'robolab'
    proxy = 'rua_harness.benches.robolab.proxy'
    server_module = 'rua_harness.benches.robolab.server'
    host_class = RoboLabHost
    server_timeout_s = 1800.
    private_terminal_feedback = True

    def __init__(self, info, **kwargs):
        super().__init__(info, **kwargs)
        self.native = None
        self.server_closed = False
        self.server_returncode = None

    def open_args(self):
        return dict(task=self.info['task_name'], seed=int(self.info['eval_seed']),
                    height_seed=self.info['height_seed'], camera_layout='fr3',
                    custom_layout=self.info.get('custom_layout'))

    def open(self, settings, rec, attach):
        super().open(settings, rec, attach)
        self.host.step_s = float(self.facts['step_s'])

    def card(self, settings):
        lines = ['# RoboLab task card', f"Instruction (authoritative): {self.instruction!r}",
                 f"Robot: {self.facts['robot']}; native step budget: {self.step_limit}.",
                 f"Start hand pose: {self.host._state()}",
                 'Initial images: over_shoulder, wrist. Native RGB-D and full camera calibration.',
                 'No object ground truth or task-specific solution is exposed.']
        return '\n'.join(lines), dict(task=self.info['task_name'], skill=False, depth=True)

    def tools(self):
        return [tool for tool in super().tools() if tool['function']['name'] == 'python']

    def prompt_variant(self):
        return self.info.get('prompt_variant')

    def nudge_text(self):
        return 'Respond with the python tool.'

    def conclude(self, timeout_s):
        if self.native is None and self.server is not None and not self.failure:
            try:
                self.native = self.call('finalize')
                self.rec.write_json('native_result.json', self.native)
            except SimError as exc:
                self.fail(str(exc))
        self.finished = True
        return self.verdict

    def close(self):
        process = getattr(self.server, 'proc', None)
        try:
            super().close()
        finally:
            self.server_closed = True
            self.server_returncode = process.returncode if process is not None else None

    @property
    def verdict(self):
        out = super().verdict
        if out is not None:
            valid = not self.failure and self.status.get('infrastructure_valid') is True and self.native is not None
            if self.server_closed and not self.sim_socket and self.server_returncode != 0:
                valid = False
            out.update(infrastructure_valid=valid, reward=float(out['success']) if valid else None,
                       native_result=self.native.get('native_result') if self.native else None,
                       camera_layout=self.facts.get('camera_layout'),
                       env_end_reason=self.status.get('env_end_reason'))
        return out

    def result_fields(self, verdict):
        return dict(task=self.info['task_name'], seed=self.info['eval_seed'], instruction=self.instruction,
                    layout_id=(self.info.get('custom_layout') or {}).get('case_id'),
                    height_seed=self.info['height_seed'], prompt_variant=self.prompt_variant(),
                    robot=self.facts.get('robot'), frame='robot_root',
                    limitations=self.facts.get('limitations', []))

    def report(self, finish):
        v = self.verdict or {}
        return {**{k: v.get(k) for k in ('infrastructure_valid', 'reward', 'env_end_reason', 'camera_layout')},
                'server_returncode': self.server_returncode}
