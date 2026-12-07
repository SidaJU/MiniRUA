#!/usr/bin/env python3
"""Live, read-only RoboLab frame/code viewer; follows a batch's retries.json."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
CAMS = ('over_shoulder', 'wrist')


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def lines(path):
    try:
        raw = path.read_text().splitlines()
    except OSError:
        return []
    values = []
    for line in raw:
        try:
            values.append(json.loads(line))
        except ValueError:
            pass
    return values


class Collection:
    def __init__(self, batch):
        self.batch = batch.resolve()

    def roots(self):
        roots = [self.batch]
        retry = read(self.batch / 'retries.json', {})
        if retry.get('batch'):
            path = Path(retry['batch']).resolve()
            if path.parent == self.batch.parent and path != self.batch and (path / 'launch.json').is_file():
                roots.append(path)
        return roots

    def inventory(self):
        tasks = {}
        for root in self.roots():
            for job in read(root / 'launch.json', {}).get('jobs', []):
                key = job['id'] if job.get('layout_file') else job['task']
                tasks.setdefault(key, []).append((root, job))
        return tasks

    @staticmethod
    def episode(root, job):
        folder = root / 'episodes' / job['id']
        records = sorted(p for p in folder.glob('*') if p.is_dir())
        return records[-1] if records else None

    @staticmethod
    def status(result, job, started):
        if result:
            if not result.get('infrastructure_valid') or result.get('end') in ('error', 'gateway_error', 'unknown'):
                return 'error'
            return 'success' if result.get('success') else 'failed'
        if job.get('status') == 'finished':
            return 'error'
        if job.get('status') == 'pending':
            return 'queued'
        return 'running' if started else 'starting'

    def summary(self):
        tasks = []
        for name, attempts in self.inventory().items():
            root, job = attempts[-1]
            record = self.episode(root, job)
            result = read(record / 'result.json', {}) if record else {}
            cells = lines(record / 'cells.jsonl') if record else []
            started = bool(record and (record / 'prompt.md').exists())
            tasks.append(dict(name=name, status=self.status(result, job, started),
                              task_class=job['task'], label=job.get('label', ''),
                              task_group=job.get('task_group', job['task']),
                              cells=len(cells), steps=result.get('step', cells[-1].get('step_after', 0) if cells else 0),
                              attempts=len(attempts), batch=root.name))
        manifest = read(self.batch / 'launch.json', {})
        return dict(batch=self.batch.name, tasks=tasks, prompt_variant=manifest.get('prompt_variant'),
                    model=manifest.get('model'), simulation='RoboLab Simulator', refresh_seconds=5)

    def asset(self, root, path):
        return '/media/' + quote(root.name + '/' + str(path.relative_to(root)), safe='/')

    def detail(self, task, attempt=''):
        attempts = self.inventory().get(task)
        if not attempts:
            raise KeyError(task)
        selected = next(((r, j) for r, j in attempts if r.name == attempt), attempts[-1])
        root, job = selected
        record = self.episode(root, job)
        result = read(record / 'result.json', {}) if record else {}
        events = lines(record / 'events.jsonl') if record else []
        replies = {e['turn']: e for e in events if e.get('kind') == 'reply'}
        initial, current, steps = {}, {}, []
        if record:
            for cam in CAMS:
                matches = sorted((record / 'pictures').glob(f'*_start_{cam}.jpg'))
                if matches:
                    initial[cam] = self.asset(root, matches[0])
            current = dict(initial)
            for cell in lines(record / 'cells.jsonl'):
                fresh = []
                for cam in CAMS:
                    path = record / 'frames' / f'cell{cell["cell"]:03d}_{cam}.jpg'
                    if path.is_file():
                        current[cam] = self.asset(root, path)
                        fresh.append(cam)
                steps.append(dict(cell=cell['cell'], turn=cell['turn'], code=cell['code'],
                                  images=dict(current), fresh=fresh, output=cell.get('output', ''),
                                  error=cell.get('error'), seconds=cell.get('seconds'),
                                  step_before=cell.get('step_before'), step_after=cell.get('step_after'),
                                  analysis=replies.get(cell['turn'], {}).get('text', '')))
        instruction = result.get('instruction', '')
        if not instruction and record and (record / 'prompt.md').exists():
            text = (record / 'prompt.md').read_text()
            instruction = next((l.split(':', 1)[1].strip().strip("'\"")
                                for l in text.splitlines() if l.startswith('Instruction (authoritative):')), '')
        geometry = {}
        if record:
            table = read(record / 'native_robolab/table_height_variation.json', {})
            camera = read(record / 'native_robolab/camera_alignment.json', {})
            geometry = dict(table_height=table.get('measured_tabletop_z_m'),
                            height_seed=table.get('height_seed'),
                            wrist_rotation=camera.get('wrist', {}).get('observation_rotation_degrees'))
        return dict(task=task, batch=root.name, instruction=instruction, steps=steps, initial=initial,
                    task_class=job['task'], label=job.get('label', ''),
                    task_group=job.get('task_group', job['task']),
                    status=self.status(result, job, bool(initial)), result=result, geometry=geometry,
                    attempts=[dict(batch=r.name, latest=i == len(attempts) - 1) for i, (r, _) in enumerate(attempts)],
                    pending_reply=next((e.get('text', '') for t, e in sorted(replies.items(), reverse=True)
                                        if t > max((s['turn'] for s in steps), default=0)), ''))

    def media(self, value):
        batch, _, relative = value.partition('/')
        root = next((r for r in self.roots() if r.name == batch), None)
        if root is None:
            raise FileNotFoundError()
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() not in ('.jpg', '.png'):
            raise ValueError('Invalid image path')
        return path


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send(self, value, kind='application/json; charset=utf-8', status=200):
        raw = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(raw)))
        self.send_header('Cache-Control', 'private, max-age=60' if kind.startswith('image/') else 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        try:
            if url.path == '/api/summary':
                return self.send(self.server.collection.summary())
            if url.path == '/api/task':
                return self.send(self.server.collection.detail(query.get('task', [''])[0], query.get('attempt', [''])[0]))
            if url.path.startswith('/media/'):
                path = self.server.collection.media(unquote(url.path[len('/media/'):]))
            else:
                name = 'index.html' if url.path == '/' else url.path.lstrip('/')
                if name not in ('index.html', 'app.js', 'style.css'):
                    raise FileNotFoundError()
                path = ROOT / 'web/robolab_viewer' / name
            return self.send(path.read_bytes(), mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
        except (FileNotFoundError, KeyError):
            self.send({'error': 'Not found'}, status=404)
        except ValueError as exc:
            self.send({'error': str(exc)}, status=400)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8877)
    args = parser.parse_args()
    if not (args.batch / 'launch.json').is_file():
        parser.error('Expected a captured RoboLab batch with launch.json')
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.collection = Collection(args.batch)
    print(f'RoboLab trajectories: http://{args.host}:{server.server_port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
