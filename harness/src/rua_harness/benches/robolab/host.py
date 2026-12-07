"""Retain upstream tools/perception; consume full native camera calibration."""
import numpy as np

from rua_harness.benches.armhost import ArmHost, PRESSING, limit_note
from rua_harness.vision.cameras import Camera
from rua_harness.vision.rgbd import DepthView


class RoboLabHost(ArmHost):
    cams = ('over_shoulder', 'wrist')
    aliases = {'front': 'over_shoulder', 'agentview': 'over_shoulder', 'hand': 'wrist'}
    finger_stroke_m = .085
    step_s = 1 / 15

    def _move(self, res, *args, **kwargs):
        move = super()._move(res, *args, **kwargs)
        if res.get('dry_run') or not res.get('moved'):
            return move  # Keep the prediction or refusal reason when nothing moved.
        reason = res.get('stop_reason')
        if reason not in ('action_step_limit', 'joint_limit', 'stopped_short', 'env_done'):
            return move
        move.why = reason
        notes = {
            'action_step_limit': 'This action used its control-step limit before reaching the target.',
            'joint_limit': 'The move stopped short with a joint at the end of its travel.',
            'stopped_short': 'The move stopped short and the cause is unconfirmed. Inspect the actual pose.',
            'env_done': 'The native episode ended during this action.',
        }
        at_limit = res.get('at_limit') or []
        native_limit_note = limit_note(at_limit)
        move.notes = [notes[reason], *(note for note in move.notes if note not in (PRESSING, native_limit_note))]
        if at_limit:
            limits = ', '.join(f'joint {number} near its {side} limit' for number, side in at_limit)
            move.notes.append(f'{limits}. Try a different orientation or approach waypoint.')
        return move

    def _grip_asked(self, opening, start):
        if opening <= 0.05 and self.grip_goal <= 0.05:
            return
        super()._grip_asked(opening, start)

    def views(self, cams=None):
        step = self.session.step
        if self._views is None or self._views[0] != step:
            obs = self._call('observe', cams=list(self.cams), robot_mask=False)['obs']
            views = {}
            for name, rgb in obs['images'].items():
                c = obs['cameras'][name]
                camera = Camera(name, float(c['focal']), np.asarray(c['pose'], float),
                                int(c['width']), int(c['height']), k=np.asarray(c['k'], float))
                views[name] = DepthView(name, rgb, obs['depth'][name], camera,
                                       np.zeros(rgb.shape[:2], bool), step=obs['step'])
            self._views = (step, views)
        return self._views[1]
