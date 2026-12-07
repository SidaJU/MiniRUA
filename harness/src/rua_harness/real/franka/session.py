"""RuaHarness episode integration and the native FR3 command line."""
from __future__ import annotations

import argparse
import copy
from contextlib import nullcontext
import fcntl
import json
import os
from pathlib import Path

from ...runtime.session import Session
from .controller import DroidController, MotionDisabled
from .cameras import CalibratedCameras, ZedSource
from .host import FrankaHost
from .task_skills import TASK_SKILLS, load_task_skill


class FrankaSession(Session):
    bench = 'franka'
    proxy = 'rua_harness.real.franka.proxy'
    deadline_budgets = 1

    def __init__(self, config, instruction, *, name='inspect', allow_motion=False, step_limit=2000,
                 controller_factory=None, source_factory=None, sim2real=False, grasp_calibration=None,
                 nominal_tcp=False, robolab=False, reset_before_task=False, task_skill=None, joint_preflight=False,
                 wrist_rotate_180=None, impedance=None):
        super().__init__({'task_name': name})
        if robolab and (nominal_tcp or sim2real or grasp_calibration is not None):
            raise ValueError('Choose one FR3 control profile; robolab cannot be combined with another profile')
        if nominal_tcp and (sim2real or grasp_calibration is not None):
            raise ValueError('Choose nominal TCP or calibrated read-only sim2real, not both')
        if sim2real and allow_motion:
            raise ValueError('The FR3 sim-to-real profile currently supports read-only previews')
        if grasp_calibration is not None and not sim2real:
            raise ValueError('Grasp calibration requires the FR3 sim-to-real profile')
        self.sim2real = sim2real
        self.nominal_tcp = nominal_tcp
        self.robolab = robolab
        raw_imp = os.environ.get('RUA_HARNESS_FRANKA_IMPEDANCE', '0') if impedance is None else impedance
        if isinstance(raw_imp, bool):
            self.impedance_profile = 'cartesian_impedance' if raw_imp else None
        else:
            tok = str(raw_imp).strip().lower()
            if tok in ('1', 'true', 'soft', 'standard', 'cartesian_impedance'):
                self.impedance_profile = 'cartesian_impedance'
            elif tok in ('stiff', '2', 'cartesian_impedance_stiff'):
                self.impedance_profile = 'cartesian_impedance_stiff'
            else:
                self.impedance_profile = None
        self.impedance = bool(self.impedance_profile)
        self.joint_preflight = bool(joint_preflight)
        self.wrist_rotate_180 = bool(robolab and not joint_preflight) if wrist_rotate_180 is None else bool(wrist_rotate_180)
        self.robolab_profile = 'robolab'
        if self.joint_preflight and (not robolab or reset_before_task):
            raise ValueError('v10 requires robolab and forbids unchecked startup reset; use robot.home() through preflight')
        self.task_skill = load_task_skill(task_skill, robolab=robolab)
        self.host_class = FrankaHost
        self.host_options = {}
        if sim2real:
            from .sim2real import TransferHost, validate_grasp_calibration
            validate_grasp_calibration(grasp_calibration)
            self.proxy = 'rua_harness.real.franka.sim2real_proxy'
            self.host_class = TransferHost
            self.host_options['grasp_calibration'] = grasp_calibration
        if nominal_tcp:
            from .tcp import NominalTCPHost
            self.proxy = 'rua_harness.real.franka.tcp_proxy'
            self.host_class = NominalTCPHost
        if robolab:
            from .robolab import RoboLabRealHost
            self.proxy = 'rua_harness.real.franka.robolab_proxy'
            self.host_class = RoboLabRealHost
        if self.joint_preflight:
            from .preflight import VERSION
            from .preflight.client import CheckedJointHost
            self.host_class = CheckedJointHost
            self.robolab_profile = VERSION
        self.config, self._instruction = config, instruction
        self.allow_motion, self._step_limit = allow_motion, step_limit
        self.reset_before_task = bool(reset_before_task)
        self.startup_reset = None
        if self.reset_before_task and not self.allow_motion:
            raise ValueError('Startup reset requires --allow-motion')
        self.controller_factory, self.source_factory = controller_factory, source_factory
        self.controller = self.cameras = self.host = self.rec = self.lock = None
        self.stop_request = None
        self.operator_stop = None

    def record_name(self):
        return f'franka-{self.info["task_name"]}'

    def prompt_folder(self):
        if self.robolab and not self.joint_preflight:
            return 'robolab'
        return super().prompt_folder()

    def prompt_variant(self):
        if self.joint_preflight:
            return 'robolab_preflight'
        if self.robolab:
            return None
        if self.nominal_tcp:
            return 'tcp'
        return 'sim2real' if self.sim2real else super().prompt_variant()

    def open(self, settings, rec, attach):
        self.rec = rec
        if self.task_skill:
            rec.write_text('task_skill.md', self.task_skill['text'])
            rec.write_json('task_skill.json', {k: self.task_skill[k] for k in ('name', 'path')})
            rec.event({'kind': 'franka_task_skill', 'name': self.task_skill['name']})
        review = self.config.get('calibration_review', {})
        if self.allow_motion and review.get('status') in ('pending_revalidation', 'invalid'):
            raise MotionDisabled('Camera calibration requires revalidation before motion: '+str(review.get('reason', '')))
        if self.controller_factory is None:
            lock_path = Path.home()/'.local/state/rua_harness/franka.lock'
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            self.lock = lock_path.open('a')
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if self.reset_before_task:
            from .startup_reset import reset_and_open
            # This session owns the robot lock and terminal cancellation already.
            # Prepare before opening cameras or taking the model's initial state.
            self.startup_reset = reset_and_open(self.config, rec, self.stop_request,
                                                allow_motion=self.allow_motion)
        if self.robolab:
            from .robolab_controller import RoboLabController
            if self.joint_preflight:
                from .preflight.client import CheckedJointController
                factory = self.controller_factory or CheckedJointController
            else:
                factory = self.controller_factory or RoboLabController
        else:
            factory = self.controller_factory or DroidController
        extra = {}
        if self.robolab:
            extra['motion_speed_m_s'] = self.config.get('motion_speed_m_s', .05)
            if not self.joint_preflight and self.impedance_profile:
                extra['control_profile'] = self.impedance_profile
        with self.stop_request.defer() if self.stop_request is not None else nullcontext():
            self.controller = factory(self.config['control_rpc'], allow_motion=self.allow_motion, log=rec.event,
                                      table_guard=self.config.get('table_guard'), **extra)
            self.controller.stop_request = self.stop_request
        self.controller.snapshot(idle=True)
        source = None
        try:
            with self.stop_request.defer() if self.stop_request is not None else nullcontext():
                if self.source_factory is None:
                    source = ZedSource(self.config, log_dir=rec.dir, wrist_rotate_180=self.wrist_rotate_180)
                else:
                    source = self.source_factory(self.config, log_dir=rec.dir)
                self.cameras = CalibratedCameras(self.config, source, self.controller, log=rec.event,
                                                 sim2real=self.sim2real or self.nominal_tcp or self.robolab,
                                                 wrist_rotate_180=self.wrist_rotate_180)
        except BaseException:
            if source is not None and self.cameras is None:
                source.close()
            raise
        self.host = self.host_class(self.controller, self.cameras, self.instruction, step_limit=self.step_limit,
                                    attach=attach, log=rec.event, record_state=rec.state, sam3_url=settings.sam3_url,
                                    **self.host_options)

    def close(self):
        try:
            if self.host is not None and self.host.scene is not None:
                self.host.scene.close()
            if self.cameras is not None:
                self.cameras.close()
        finally:
            try:
                if self.controller is not None:
                    if self.rec is not None:
                        self.rec.write_json('controller-audit.json', {
                            'read_only': not self.allow_motion, 'write_rpc_calls': self.controller.write_calls,
                            'startup_reset': self.startup_reset,
                            'close_sends_robot_commands': False})
                    self.controller.close()
            finally:
                if self.lock is not None:
                    self.lock.close()
                    self.lock = None

    def conclude(self, timeout_s):
        return self.verdict

    @property
    def step(self):
        return 0 if self.host is None else self.host.step

    @property
    def step_limit(self):
        return self._step_limit

    @property
    def instruction(self):
        return self._instruction

    @property
    def over(self):
        return self.host is not None and self.host.over

    @property
    def verdict(self):
        return {'success': None, 'step': self.step, 'step_limit': self.step_limit}

    def dispatch(self, name, args, kwargs):
        if self.stop_request is not None:
            self.stop_request.check()
        return self.host.dispatch(name, args, kwargs)

    def card(self, settings):
        if self.robolab and not self.joint_preflight:
            lines = [
                '# RoboLab task card',
                f'Instruction (authoritative): {self.instruction!r}',
                f"Robot: {self.host.facts['robot']}; native step budget: {self.step_limit}.",
                f'Start hand pose: {self.host._state()}',
                'Initial images: over_shoulder, wrist. Native RGB-D and full camera calibration.',
                'No object ground truth or task-specific solution is exposed.',
            ]
            if self.task_skill:
                lines += ['', '## Task-specific skill', '', self.task_skill['text']]
            return ('\n'.join(lines),
                    {'task': self.info['task_name'], 'read_only': not self.allow_motion,
                     'control_profile': self.robolab_profile,
                     'wrist_rotate_180': self.wrist_rotate_180,
                     'task_skill': self.task_skill['name'] if self.task_skill else None})
        if self.robolab:
            return ('# FR3 task card\n\n'+self.instruction+'\n\n'+
                    json.dumps(self.host.task(), indent=2)+'\n\nInitial measured state:\n'+
                    str(self.host.state())+'\nInitial images: over_shoulder, wrist. RGB-D 640x360.\n'
                    'Physical success is judged by the operator; q / Ctrl+C stops the session.'+
                    ('\n\n## Task-specific skill\n\n'+self.task_skill['text'] if self.task_skill else ''),
                    {'task': self.info['task_name'], 'read_only': not self.allow_motion,
                     'control_profile': self.robolab_profile,
                     'task_skill': self.task_skill['name'] if self.task_skill else None})
        observation = ('\nCameras: over_shoulder (right-side external), wrist; RGB-D 640x360.'
                       '\nUse goto(..., dry_run=True) for calibrated grasp-point previews.'
                       if self.sim2real else '')
        if self.nominal_tcp:
            observation = ('\nCameras: over_shoulder and wrist; RGB-D 640x360.'
                           '\nNominal coaxial TCP at flange +Z 0.15 m; goto/state use TCP, not EE.')
        return ('# FR3 task\n\n'+self.instruction+'\n\n'+json.dumps(self.host.task(), indent=2)
                +observation+'\n\nInitial measured state:\n'+json.dumps(self.host.state(), indent=2),
                {'task': self.info['task_name'], 'read_only': not self.allow_motion})

    def start_pictures(self):
        return [(n, v.image) for n, v in self.cameras.cache.items()]

    def frames(self):
        return {n: v.image for n, v in self.host.views(self.host.camera_names).items()}

    def tools(self):
        tools = copy.deepcopy(super().tools())
        finish = next(t['function'] for t in tools if t['function']['name'] == 'finish')
        finish['parameters']['properties']['status']['enum'].append('done')
        finish['description'] = 'End the session and report observed results; no automatic physical success judge.'
        return tools

    def report(self, finish):
        return {'agent_report': finish, 'success': None, 'evaluation': {'source': 'none'},
                'task_skill': self.task_skill['name'] if self.task_skill else None,
                'operator_stop': self.operator_stop,
                'read_only': not self.allow_motion,
                'write_rpc_calls': 0 if self.controller is None else self.controller.write_calls}

    def over_text(self):
        return 'Session action budget exhausted; no automatic result evaluation.'

    def timing_note(self):
        return 'The real world does not pause. Read-only sessions never command arm or gripper motion.'

    def finished_text(self):
        return 'Session finished. The robot receives no automatic home, stop or gripper command.'


def main(argv=None):
    from ...runtime.episode import Episode, Settings
    root = Path(__file__).resolve().parents[4]
    ap = argparse.ArgumentParser(description='Native Panda/FR3 backend; read-only by default')
    ap.add_argument('--robot-config', type=Path, default=root/'config/fr3.local.json')
    ap.add_argument('--config', type=Path, help='RuaHarness model settings JSON; key stays in private file/environment')
    ap.add_argument('--task', default='Inspect both cameras and the robot state without moving anything.')
    ap.add_argument('--task-skill', choices=TASK_SKILLS,
                    help='Include the selected real-FR3 task skill in the initial model observation')
    ap.add_argument('--name', default='inspect')
    ap.add_argument('--script', type=Path, help='Scripted cells; no model key or network model call needed')
    ap.add_argument('--check', action='store_true', help='Run the shipped read-only smoke script')
    ap.add_argument('--results', type=Path, default=root/'results')
    ap.add_argument('--step-limit', type=int, default=2000)
    ap.add_argument('--manual-stop', action='store_true', help='q / Ctrl+C: stop this task and save its records')
    ap.add_argument('--reset-before-task', action='store_true',
                    help='Official joint-position DROID reset, then gripper open before task initialization')
    ap.add_argument('--sim2real', action='store_true', help='Read-only RoboLab camera and grasp-preview profile')
    ap.add_argument('--nominal-tcp', action='store_true', help='Provisional coaxial 15 cm TCP, RoboLab angles and 640x360 views')
    ap.add_argument('--robolab', action='store_true', help='RoboLab API/results and native TCP paths, without closure retraction')
    ap.add_argument('--joint-preflight', action='store_true', help='v10 whole-action IK/collision checks and JointPositions execution; requires staged v10 NUC')
    ap.add_argument('--grasp-calibration', type=Path, help='Measured T_flange_grasp and gripper_opening JSON')
    ap.add_argument('--no-wrist-rotate-180', action='store_true', help='Disable 180-degree wrist RGB-D rotation in --robolab mode (legacy pre-20261202 models)')
    ap.add_argument('--impedance', action='store_true', help='Use 1 kHz torque-level Cartesian impedance control (compliant contact / blocked stops)')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--read-only', action='store_true', help='Explicit default; arm and gripper writes refused')
    mode.add_argument('--allow-motion', action='store_true', help='Enable controller writes for an authorized later experiment')
    args = ap.parse_args(argv)
    if args.step_limit < 1:
        ap.error('--step-limit must be positive')
    if args.task_skill and not args.robolab:
        ap.error('--task-skill requires --robolab')
    if args.joint_preflight and (not args.robolab or args.reset_before_task):
        ap.error('--joint-preflight requires --robolab and cannot use --reset-before-task')
    if args.reset_before_task and (not args.allow_motion or not args.manual_stop):
        ap.error('--reset-before-task requires --allow-motion and --manual-stop')
    if args.check and (args.allow_motion or args.script):
        ap.error('--check cannot be combined with --allow-motion or --script')
    if args.sim2real and args.allow_motion:
        ap.error('--sim2real requires read-only mode')
    if args.nominal_tcp and (args.sim2real or args.grasp_calibration):
        ap.error('--nominal-tcp cannot be combined with --sim2real or --grasp-calibration')
    if args.robolab and (args.nominal_tcp or args.sim2real or args.grasp_calibration):
        ap.error('--robolab cannot be combined with another control profile')
    if args.grasp_calibration and not args.sim2real:
        ap.error('--grasp-calibration requires --sim2real')
    robot_config = json.loads(args.robot_config.read_text())
    config = json.loads(args.config.read_text()) if args.config else {}
    check_script = root/'scripts'/('franka_robolab_check.py' if args.robolab else
                                  'franka_tcp_check.py' if args.nominal_tcp else
                                  'franka_sim2real_check.py' if args.sim2real else 'franka_readonly.py')
    if args.check:
        config['script'] = str(check_script)
    elif args.script:
        config['script'] = str(args.script.resolve())
    settings = Settings.from_config(config)
    if args.check:
        settings.script = str(check_script)
    if not settings.script:
        if settings.api_base == 'https://api.example.com/v1':
            ap.error('Model endpoint is not configured. Use --check, --script or --config.')
        settings.api_key()  # Validate before opening cameras; never print the credential.
    session = FrankaSession(robot_config, args.task, name=args.name, allow_motion=args.allow_motion,
                            reset_before_task=args.reset_before_task,
                            joint_preflight=args.joint_preflight,
                            task_skill=args.task_skill,
                            step_limit=args.step_limit, sim2real=args.sim2real, nominal_tcp=args.nominal_tcp, robolab=args.robolab,
                            wrist_rotate_180=(False if args.no_wrist_rotate_180 else None),
                            impedance=(True if args.impedance else None),
                            grasp_calibration=json.loads(args.grasp_calibration.read_text())
                            if args.grasp_calibration else None)
    if args.manual_stop:
        from .operator_stop import OperatorEpisode
        episode = OperatorEpisode(session, settings, args.results)
    else:
        episode = Episode(session, settings, args.results)
    episode.run()
    print(episode.rec.dir)
    # Cell errors must make a scripted smoke check fail, even when its gateway subsequently finishes.
    failed_cell = False
    cells = episode.rec.dir/'cells.jsonl'
    if cells.exists():
        failed_cell = any(json.loads(line).get('error') for line in cells.read_text().splitlines())
    if episode.end == 'operator_stop':
        return 2 if (session.operator_stop is None or
                     session.operator_stop['arm'].get('confirmed') is False or episode.errors) else 130
    return int(episode.end in ('error', 'gateway_error') or bool(failed_cell))
