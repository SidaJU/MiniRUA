"""Prepare/run/review comparable pickup trials. Preparation opens no robot or camera."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import re
import uuid

from ...kernel.host import CallFailed
from .controller import MotionDisabled
from .pickup_task import PickupAttempt, PickupTask
from .session import FrankaSession

ROOT = Path(__file__).resolve().parents[4]


class PickupSession(FrankaSession):
    proxy = 'rua_harness.real.franka.pickup_proxy'

    def __init__(self, robot_config, task, **kwargs):
        super().__init__(robot_config, f'Pick up exactly this target: {task.target}.', **kwargs)
        self.pickup_task = task
        self.attempt = None

    def record_name(self):
        return f'franka-pickup-{self.info["task_name"]}'

    def open(self, settings, rec, attach):
        super().open(settings, rec, attach)
        self.attempt = PickupAttempt(self.host, self.pickup_task, log=rec.event)

    def dispatch(self, name, args, kwargs):
        # A task agent cannot bypass the sequence by calling the underlying action API.
        if name in ('gripper', 'home') or (name == 'goto' and kwargs.get('dry_run') is not True):
            raise CallFailed('NotExecuted', 'Pickup actions must use pickup_step; direct arm/gripper actions are disabled here')
        methods = {'pickup_status': 'status', 'pickup_plan': 'propose', 'pickup_step': 'advance',
                   'pickup_verify': 'verify', 'pickup_abort': 'abort'}
        if name in methods:
            try:
                if name == 'pickup_step' and self.host.over:
                    raise MotionDisabled('Action budget exhausted')
                return getattr(self.attempt, methods[name])(*args, **kwargs)
            except MotionDisabled as exc:
                raise CallFailed('NotExecuted', str(exc)) from exc
            except (ValueError, TypeError) as exc:
                raise CallFailed('ValueError', str(exc)) from exc
            except (RuntimeError, TimeoutError) as exc:
                raise CallFailed('RobotError', str(exc)) from exc
        result = super().dispatch(name, args, kwargs)
        if name == 'look':
            self.attempt.saw_after_lift()
        return result

    def card(self, settings):
        card, meta = super().card(settings)
        instructions = (ROOT/'prompts/franka_tasks/pickup.md').read_text()
        card += '\n\n'+instructions+'\n\nPickup specification:\n'+json.dumps(self.pickup_task.card(), ensure_ascii=False, indent=2)
        return card, dict(meta, task_type='pick_up', target=self.pickup_task.target)

    def report(self, finish):
        return dict(super().report(finish), task_type='pick_up', target=self.pickup_task.target,
                    pickup=None if self.attempt is None else self.attempt.status())

    def close(self):
        try:
            if self.attempt is not None and self.rec is not None:
                self.rec.write_json('pickup.json', self.attempt.status())
        finally:
            super().close()


def write_json(path, data):
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def prepare(root, task, name=None):
    slug = re.sub(r'[^a-zA-Z0-9_-]+', '-', name or task.target).strip('-')[:60] or 'object'
    path = Path(root)/f'{slug}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}'
    path.mkdir(parents=True, exist_ok=False)
    write_json(path/'task.json', {'schema_version': 1, 'task': asdict(task),
                                  'prepared_at_utc': datetime.now(timezone.utc).isoformat(),
                                  'status': 'awaiting_test', 'robot_connected': False, 'success': None})
    (path/'TASK.txt').write_text('Pickup trial: '+task.target+'\n\n'+
        json.dumps(task.card(), ensure_ascii=False, indent=2)+'\n\nPrepared only; no hardware or model calls.\n')
    return path


def run_trial(path, robot_config, settings, *, allow_motion=False, session_factory=PickupSession):
    from ...runtime.episode import Episode
    path = Path(path).resolve()
    task = PickupTask(**json.loads((path/'task.json').read_text())['task'])
    with (path/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (path/'run.json').exists():
            raise ValueError('Trial has already been started; create a new trial instead of reusing an uncertain attempt')
        if not settings.script:
            if settings.api_base == 'https://api.example.com/v1':
                raise ValueError('Configure a model endpoint or provide --script')
            settings.api_key()
        run = {'status': 'running', 'read_only': not allow_motion, 'success': None,
               'started_at_utc': datetime.now(timezone.utc).isoformat()}
        write_json(path/'run.json', run)
        try:
            session = session_factory(robot_config, task, name=path.name, allow_motion=allow_motion)
            episode = Episode(session, settings, path/'episodes')
            run['episode_directory'] = str(episode.rec.dir)
            write_json(path/'run.json', run)
            episode.run()
            result = json.loads((episode.rec.dir/'result.json').read_text())
            cells = episode.rec.dir/'cells.jsonl'
            cell_errors = [json.loads(line).get('error') for line in cells.read_text().splitlines()] if cells.exists() else []
            run.update(end=result['end'], errors=result['errors'], cell_errors=[x for x in cell_errors if x],
                       write_rpc_calls=result['write_rpc_calls'], pickup=result.get('pickup'))
            failed = bool(run['errors'] or run['cell_errors'] or result['end'] != 'finish')
            phase = (run['pickup'] or {}).get('phase', 'unopened')
            if phase == 'aborted' and not failed:
                run['status'], failed = 'blocked', True
            elif phase == 'failed' or failed:
                run['status'], failed = 'error', True
            elif not allow_motion:
                run['status'] = 'planned' if phase == 'planned' else 'observed_read_only'
            elif phase == 'completed_unverified':
                run['status'] = 'pending_human_review'
            else:
                run['status'], failed = 'incomplete', True
            return path, not failed
        except Exception as exc:
            run.update(status='error', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            run['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
            write_json(path/'run.json', run)


def review(path, outcome, note):
    path = Path(path)
    if outcome not in ('success', 'failure', 'uncertain') or not note.strip():
        raise ValueError('Review requires success/failure/uncertain and a note')
    run = json.loads((path/'run.json').read_text())
    if run['read_only'] or run['status'] == 'running' or run.get('write_rpc_calls', 0) == 0:
        raise ValueError('A prepared/read-only/no-motion trial cannot be labelled a physical pickup result')
    record = {'outcome': outcome, 'note': note, 'source': 'human_review',
              'reviewed_at_utc': datetime.now(timezone.utc).isoformat()}
    # Append corrections rather than erasing the original judgement.
    with (path/'reviews.jsonl').open('a') as f:
        f.write(json.dumps(record, ensure_ascii=False)+'\n')
    write_json(path/'review.json', record)
    return record


def summary(root):
    rows = []
    for p in sorted(Path(root).glob('*/task.json')):
        task = json.loads(p.read_text())['task']
        run = json.loads((p.parent/'run.json').read_text()) if (p.parent/'run.json').exists() else {}
        judged = json.loads((p.parent/'review.json').read_text()) if (p.parent/'review.json').exists() else {}
        rows.append({'trial': p.parent.name, 'target': task['target'], 'status': run.get('status', 'awaiting_test'),
                     'phase': (run.get('pickup') or {}).get('phase'), 'read_only': run.get('read_only'),
                     'write_rpc_calls': run.get('write_rpc_calls', 0), 'human_outcome': judged.get('outcome'),
                     'episode_directory': run.get('episode_directory')})
    judged = [r for r in rows if r['human_outcome'] in ('success', 'failure')]
    return {'trials': rows, 'human_scored_trials': len(judged),
            'human_success_rate': None if not judged else sum(r['human_outcome']=='success' for r in judged)/len(judged),
            'note': 'Prepared, read-only, unreviewed and uncertain trials are not counted as physical success/failure.'}


def main(argv=None):
    from ...runtime.episode import Settings
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare', help='Create a pending trial; no hardware/API access')
    prep.add_argument('--object', dest='target', required=True)
    prep.add_argument('--name')
    prep.add_argument('--lift-cm', type=float, default=5.)
    prep.add_argument('--approach-cm', type=float, default=6.)
    prep.add_argument('--hold-seconds', type=float, default=2.)
    prep.add_argument('--results', type=Path, default=ROOT/'results/pickup')
    run = sub.add_parser('run', help='Start one prepared trial, read-only unless explicitly opted into motion')
    run.add_argument('--trial', type=Path, required=True)
    run.add_argument('--robot-config', type=Path, default=ROOT/'config/fr3.local.json')
    run.add_argument('--config', type=Path, default=ROOT/'config/franka.settings.example.json')
    run.add_argument('--script', type=Path)
    mode = run.add_mutually_exclusive_group()
    mode.add_argument('--read-only', action='store_true')
    mode.add_argument('--allow-motion', action='store_true')
    rev = sub.add_parser('review', help='Record human judgement after a physical trial')
    rev.add_argument('--trial', type=Path, required=True)
    rev.add_argument('--outcome', choices=['success', 'failure', 'uncertain'], required=True)
    rev.add_argument('--note', required=True)
    sums = sub.add_parser('summary', help='Summarize trials and human-scored success rate')
    sums.add_argument('--results', type=Path, default=ROOT/'results/pickup')
    args = ap.parse_args(argv)
    if args.command == 'prepare':
        print(prepare(args.results, PickupTask(args.target, args.lift_cm/100, args.approach_cm/100, args.hold_seconds), args.name))
    elif args.command == 'run':
        cfg = json.loads(args.config.read_text()) if args.config.exists() else {}
        settings = Settings.from_config(cfg)
        if args.script:
            settings.script = str(args.script.resolve())
        path, ok = run_trial(args.trial, json.loads(args.robot_config.read_text()), settings, allow_motion=args.allow_motion)
        print(path)
        return 0 if ok else 1
    elif args.command == 'review':
        print(json.dumps(review(args.trial, args.outcome, args.note), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(summary(args.results), ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
