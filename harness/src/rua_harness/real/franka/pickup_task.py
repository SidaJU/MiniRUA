"""One pickup attempt with explicit stages and evidence, shared by all target objects.

This layer never identifies success from gripper closure alone, never retries a
failed stage, and never opens the gripper or returns home on exit.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import math
import time
import uuid

import numpy as np
from scipy.spatial.transform import Rotation

from .controller import MotionDisabled, vector


@dataclass(frozen=True)
class PickupTask:
    target: str
    lift_m: float = .05
    approach_m: float = .06
    hold_s: float = 2.

    def __post_init__(self):
        if not isinstance(self.target, str) or not self.target.strip() or len(self.target) > 200:
            raise ValueError('target must identify an object in 1..200 characters')
        for name, low, high in [('lift_m', .01, .15), ('approach_m', .02, .15), ('hold_s', .5, 10.)]:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f'{name} must be in [{low}, {high}]')

    def card(self):
        return {**asdict(self), 'task_type': 'pick_up', 'max_attempts': 1,
                'success_criteria': ['Correct named object is visibly held clear of the support surface',
                                     f'Controller EE rises at least {self.lift_m:.3f} m from closure pose',
                                     f'Fresh gripper contact persists during a {self.hold_s:.1f} s observation window'],
                'stop_behavior': 'Keep current state; no automatic release, home or retry',
                'success_judge': 'Human review; agent visual assessment and contact are separate evidence'}


def duration_for(start, end):
    """Existing controller's single-segment limits; execution still requests its real preview."""
    d = float(np.linalg.norm(np.asarray(end[:3])-start[:3]))
    a = float((Rotation.from_euler('xyz', end[3:]) * Rotation.from_euler('xyz', start[3:]).inv()).magnitude())
    seconds = 1.02*max(.5, 1.5*d/.025, math.sqrt(6*d/.08), 1.875*a/.075, math.sqrt(6*a/.25))
    if seconds > 15:
        raise ValueError('Pickup leg exceeds the controller 15 s limit; choose a closer setup, not an automatic split')
    return seconds


class PickupAttempt:
    def __init__(self, host, task, *, log=lambda e: None, clock=time.monotonic, sleep=time.sleep):
        self.host, self.task, self.log = host, task, log
        self.clock, self.sleep = clock, sleep
        self.phase = 'observe'
        self.plan = None
        self.next_index = 0
        self.history = []
        self.failure = None
        self.expected = None
        self.started = False
        self.close_z = None
        self.lift_observed = False
        self.checks = {}
        self.visual = None
        self.plan_time = None

    def status(self):
        return {'task': self.task.card(), 'phase': self.phase, 'read_only': not self.host.controller.allow_motion,
                'plan': copy.deepcopy(self.plan), 'next_stage': self._next(), 'failure': self.failure,
                'automatic_checks': dict(self.checks), 'agent_visual_assessment': copy.deepcopy(self.visual),
                'success': None, 'history': copy.deepcopy(self.history)}

    def _next(self):
        if self.plan is None or self.next_index >= len(self.plan['stages']):
            return None
        return self.plan['stages'][self.next_index]['name']

    def _event(self, kind, **values):
        event = {'kind': 'pickup_'+kind, 'phase': self.phase, **values}
        self.history.append(event)
        self.log(event)

    def _state(self):
        s = self.host.controller.snapshot(idle=True)
        self.host.controller.check_gripper(s['gripper'])
        return s

    def _unchanged(self, s):
        if self.expected is None:
            return
        previous = self.expected
        angle = (Rotation.from_euler('xyz', s['pose'][3:]) * Rotation.from_euler('xyz', previous['pose'][3:]).inv()).magnitude()
        if (np.linalg.norm(s['pose'][:3]-previous['pose'][:3]) > .001 or angle > .005
                or np.max(np.abs(s['q']-previous['q'])) > .005
                or not np.allclose(s['F_T_EE'], previous['F_T_EE'], atol=1e-7)):
            raise RuntimeError('Robot pose/tool changed between task stages; no automatic replan')

    def propose(self, ee_xyz, rpy_deg, *, camera, frame_id, target_evidence, grasp_reference):
        if self.started or self.phase in ('failed', 'aborted', 'completed_unverified'):
            raise RuntimeError('This attempt cannot be replanned after execution/failure; create a new trial deliberately')
        if not all(isinstance(x, str) and x.strip() for x in (frame_id, target_evidence, grasp_reference)):
            raise ValueError('Provide frame_id, target_evidence and an explicit EE-to-grasp reference explanation')
        cam = self.host.cameras.name(camera)
        meta = self.host.cameras.meta.get(cam)
        if not meta or meta['frame_id'] != frame_id:
            raise ValueError('Plan must reference the current observed camera frame')
        if not 0 <= self.clock()-meta['captured_monotonic'] <= 60:
            raise ValueError('Observation is older than 60 seconds; observe again')
        s = self._state()
        if s['gripper'].get('object_detected'):
            raise RuntimeError('Gripper already reports an object; this task will not release it')
        grasp = np.r_[vector(ee_xyz, 3), np.radians(vector(rpy_deg, 3))]
        above = grasp.copy()
        above[2] += self.task.approach_m
        transit = s['pose'].copy()
        transit[2] = max(transit[2], above[2])
        lifted = grasp.copy()
        lifted[2] += self.task.lift_m
        poses = [('raise_clearance', transit), ('approach', above), ('descend', grasp), ('lift', lifted)]
        stages, start = {}, s['pose']
        for name, end in poses:
            # Gripper opening/closing are stationary; use the same constant tool envelope.
            self.host.controller.table_guard.check(start, end, f_t_ee=s['F_T_EE'])
            stages[name] = {'name': name, 'kind': 'goto', 'ee_xyz': end[:3].tolist(),
                            'rpy_deg': np.degrees(end[3:]).tolist(), 'duration': duration_for(start, end)}
            start = end
        plan = {'id': uuid.uuid4().hex, 'target': self.task.target, 'camera': cam, 'frame_id': frame_id,
                'target_evidence': target_evidence, 'grasp_reference': grasp_reference,
                'coordinate_frame': 'base', 'controlled_point': 'controller EE, not object surface or assumed fingertip',
                'table_guard': self.host.controller.table_guard.describe(),
                'stages': [stages['raise_clearance'], stages['approach'], {'name': 'open', 'kind': 'gripper', 'opening': 'open'},
                           stages['descend'], {'name': 'close', 'kind': 'gripper', 'opening': 'close'}, stages['lift'],
                           {'name': 'hold', 'kind': 'observe', 'seconds': self.task.hold_s}],
                'checks': 'Entire path: local single-segment numeric limits and table envelope; real controller previews each leg before execution. No scene collision guarantee.'}
        self.plan, self.expected, self.plan_time = plan, s, self.clock()
        self.phase, self.next_index = 'planned', 0
        self._event('plan', plan=copy.deepcopy(plan))
        return self.status()

    def advance(self, plan_id):
        if not self.host.controller.allow_motion:
            raise MotionDisabled('Read-only pickup: plan saved; no task stage may move arm or gripper')
        if self.phase in ('failed', 'aborted', 'awaiting_verification', 'completed_unverified') or self.plan is None:
            raise RuntimeError(f'No executable pickup stage in {self.phase}')
        if plan_id != self.plan['id']:
            raise ValueError('Plan ID does not match the active proposal')
        stage = self.plan['stages'][self.next_index]
        try:
            s = self._state()
            self._unchanged(s)
            if not self.started and self.clock()-self.plan_time > 60:
                raise RuntimeError('Plan expired before execution; observe and prepare a new trial')
            if self.next_index <= 2 and s['gripper'].get('object_detected'):
                raise RuntimeError('An object appeared in the gripper before opening; refusing to release it')
            if stage['name'] in ('lift', 'hold') and not s['gripper'].get('object_detected'):
                raise RuntimeError('Gripper contact lost; do not lift/retry/reclose')
            self.started = True
            self.phase = stage['name']
            self._event('stage_start', stage=stage['name'])
            if stage['kind'] == 'goto':
                goal = np.r_[stage['ee_xyz'], np.radians(stage['rpy_deg'])]
                angular = (Rotation.from_euler('xyz', s['pose'][3:]) * Rotation.from_euler('xyz', goal[3:]).inv()).magnitude()
                if np.linalg.norm(goal[:3]-s['pose'][:3]) < .0001 and angular < .0001:
                    result = {'motion_executed': False, 'reason': 'already at waypoint'}
                else:
                    result = self.host.goto(xyz=stage['ee_xyz'], rpy_deg=stage['rpy_deg'], duration=stage['duration'])
            elif stage['kind'] == 'gripper':
                result = self.host.gripper(stage['opening'])
                if stage['name'] == 'close' and result.get('holding') is not True:
                    raise RuntimeError('Empty/unconfirmed grasp; no lift and no automatic retry')
            else:
                result = self._hold()
            after = self._state()
            self.expected = after
            if stage['name'] == 'close':
                self.close_z = float(after['pose'][2])
                self.checks['contact_after_close'] = True
            if stage['name'] == 'lift':
                delta = float(after['pose'][2]-self.close_z)
                self.checks['ee_lift_m'] = delta
                if delta < self.task.lift_m-.002 or not after['gripper'].get('object_detected'):
                    raise RuntimeError('Lift feedback/contact check failed; no retry')
                self.checks['lift_and_contact'] = True
            self._event('stage_complete', stage=stage['name'], result=result)
            self.next_index += 1
            if self.next_index == len(self.plan['stages']):
                self.phase = 'awaiting_verification'
            return self.status()
        except Exception as exc:
            self.phase, self.failure = 'failed', f'{type(exc).__name__}: {exc}'
            self._event('failed', stage=stage['name'], reason=self.failure)
            raise

    def _hold(self):
        start = self.clock()
        samples = []
        while True:
            s = self._state()
            self._unchanged(s)
            if not s['gripper'].get('object_detected'):
                raise RuntimeError('Gripper lost contact during hold; no retry or automatic release')
            samples.append({'elapsed_s': self.clock()-start, 'ee_z_m': float(s['pose'][2]),
                            'object_detected': True, 'gripper_sequence': s['gripper'].get('sequence')})
            if self.clock()-start >= self.task.hold_s:
                break
            self.sleep(max(0., min(.1, self.task.hold_s-(self.clock()-start))))
        self.checks['hold_contact'] = True
        self.checks['hold_duration_s'] = self.clock()-start
        return {'hold_samples': samples, 'active_hold_command_sent': False}

    def saw_after_lift(self):
        if self.phase == 'awaiting_verification':
            self.lift_observed = True

    def verify(self, target_visible_lifted, note):
        if self.phase != 'awaiting_verification' or not self.lift_observed:
            raise RuntimeError('Complete pickup, then use look to observe the result before assessment')
        if target_visible_lifted is not None and type(target_visible_lifted) is not bool:
            raise ValueError('target_visible_lifted must be true, false or null')
        if not isinstance(note, str) or not note.strip():
            raise ValueError('Describe the visible object, clearance and uncertainty')
        s = self._state()
        self._unchanged(s)
        contact = bool(s['gripper'].get('object_detected'))
        self.checks['contact_at_verification'] = contact
        self.visual = {'target_visible_lifted': target_visible_lifted, 'note': note,
                       'source': 'agent_report_not_independent_ground_truth'}
        self.phase = 'completed_unverified' if contact and target_visible_lifted is not False else 'failed'
        if self.phase == 'failed':
            self.failure = 'Final contact or agent visual check failed'
        self._event('assessment', assessment=self.visual, automatic_checks=dict(self.checks), success=None)
        return self.status()

    def abort(self, reason):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError('An abort reason is required')
        if self.phase not in ('failed', 'aborted', 'completed_unverified'):
            self.phase, self.failure = 'aborted', reason
            self._event('aborted', reason=reason)
        return self.status()
