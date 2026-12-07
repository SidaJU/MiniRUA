"""Read-only, live RuaHarness results viewer. Run with the evaluation Python environment."""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
from pathlib import Path
import re
from urllib.parse import parse_qs, quote, urlparse

ROOT = Path(__file__).resolve().parents[1]
CAMS = ('head', 'left_wrist', 'right_wrist')


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def read_lines(path):
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:
            pass  # The collector may be appending the last line right now.
    return out


def inside(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Invalid path')
    return path


class Results:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def run(self, name):
        if not name or Path(name).name != name:
            raise ValueError('Invalid run')
        path = inside(self.root, name)
        if not (path / 'manifest.json').is_file():
            raise FileNotFoundError('Run not found')
        return path

    def task(self, run, task):
        if not task or Path(task).name != task:
            raise ValueError('Invalid task')
        path = inside(self.run(run), task)
        manifest = read_json(self.run(run) / 'manifest.json', {})
        if task not in manifest.get('tasks', []) and not path.is_dir():
            raise FileNotFoundError('Task not found')
        return path

    def runs(self):
        return [p.parent.name for p in sorted(self.root.glob('*/manifest.json'), reverse=True)]

    @staticmethod
    def episode(task):
        episodes = sorted((task / 'episodes').glob('*'))
        return next((p for p in reversed(episodes) if p.is_dir()), None)

    def overview(self, run):
        root = self.run(run)
        manifest = read_json(root / 'manifest.json', {})
        tasks = []
        for name in manifest.get('tasks', []):
            path = self.task(run, name)
            episode = self.episode(path)
            result = read_json(episode / 'result.json', {}) if episode else {}
            collection = read_json(path / 'collection.json', {})
            status = ('error' if collection.get('status') == 'infrastructure_error' else
                      ('success' if result.get('success') else 'failed') if result else
                      'running' if path.exists() else 'pending')
            cells = read_lines(episode / 'cells.jsonl') if episode else []
            requests = [e for e in read_lines(episode / 'events.jsonl') if e.get('kind') == 'request'] if episode else []
            tasks.append({'name': name, 'status': status, 'cells': len(cells),
                          'step': result.get('step', cells[-1].get('step_after') if cells else 0),
                          'seconds': result.get('seconds'), 'model_s': sum(e.get('seconds', 0) for e in requests),
                          'error': collection.get('error'), 'end': result.get('end')})
        return {'run': run, 'manifest': manifest, 'tasks': tasks}

    def asset_url(self, path):
        return '/asset/' + quote(str(path.relative_to(self.root)), safe='/')

    def detail(self, run, task):
        path = self.task(run, task)
        manifest = read_json(self.run(run) / 'manifest.json', {})
        cams = manifest.get('cameras', CAMS)
        episode = self.episode(path)
        if episode is None:
            return {'task': task, 'cells': [], 'turns': [], 'initial': {}, 'result': None,
                    'collection': read_json(path / 'collection.json'), 'raw': {'available': False}}
        events = read_lines(episode / 'events.jsonl')
        cells = read_lines(episode / 'cells.jsonl')
        start = next((e for e in events if e.get('kind') == 'start'), {})
        turns, pending = {}, []
        for e in events:
            kind = e.get('kind')
            if kind == 'request':
                pending.append(e)
            elif kind == 'reply':
                turns[e['turn']] = {**e, 'requests': pending, 'native_tools': [], 'pictures': []}
                pending = []
            elif kind == 'tool_call_timing':
                turns.setdefault(e['turn'], {'turn': e['turn'], 'requests': [], 'native_tools': [], 'pictures': []})['native_tools'].append(e)
        # Transcript pictures are the exact cropped / annotated observations sent to the model.
        # They are only committed at episode completion; live camera frames work independently.
        transcript = read_json(episode / 'transcript.json', [])
        turn = 0
        for message in transcript:
            if message.get('role') == 'assistant':
                turn += 1
            content = message.get('content')
            if isinstance(content, list) and turn in turns:
                for part in content:
                    if part.get('type') == 'picture' and part.get('file'):
                        pic = inside(episode, part['file'])
                        if pic.is_file():
                            turns[turn]['pictures'].append({'url': self.asset_url(pic), 'number': part.get('number')})
        initial = {}
        for cam in cams:
            found = sorted((episode / 'pictures').glob(f'*_start_{cam}.jpg'))
            if found:
                initial[cam] = self.asset_url(found[0])
        current = dict(initial)
        for cell in cells:
            cell['before_images'] = dict(current)
            for cam in cams:
                frame = episode / 'frames' / f"cell{cell['cell']:03d}_{cam}.jpg"
                if frame.is_file():
                    current[cam] = self.asset_url(frame)
            cell['after_images'] = dict(current)
            cell['turn_data'] = turns.get(cell.get('turn'), {})
            # Keep cell and native tool timings separate: one reply may contain multiple python calls.
            calls = cell.get('calls', [])
            cell['simulator_s'] = sum(c.get('simulator_s', 0) for c in calls)
            cell['non_sim_s'] = max(0, cell.get('seconds', 0) - cell['simulator_s'])
        result = read_json(episode / 'result.json')
        stats = defaultdict(lambda: {'count': 0, 's': 0, 'non_sim_s': 0, 'simulator_s': 0})
        for cell in cells:
            for call in cell.get('calls', []):
                row = stats[call['name']]
                row['count'] += 1
                for key in ('s', 'non_sim_s', 'simulator_s'):
                    row[key] += call.get(key, 0)
        raw = {'available': False, 'reason': '任务结束后可查看每个仿真步的原始 RGB 和深度。'}
        if manifest.get('bench') == 'libero':
            raw['reason'] = '本批次保存函数步骤的相机快照和机器人状态，未录制每个仿真步的 RGB-D。'
        h5 = path / 'trajectory.h5'
        if result and h5.is_file():
            try:
                stat = h5.stat()
                raw = raw_index(str(h5), stat.st_mtime_ns, stat.st_size)
            except (OSError, ImportError, ValueError):
                raw['reason'] = '轨迹仍在写入或暂时无法读取；相机快照可正常查看。'
        instruction = (result or {}).get('instruction')
        if not instruction:
            for cell in cells:
                match = re.search(r'^Task: (.+)', cell.get('output', ''), re.M)
                if match:
                    instruction = match.group(1)
                    break
        return {'task': task, 'episode': episode.name, 'cells': cells, 'turns': list(turns.values()),
                'initial': initial, 'result': result, 'collection': read_json(path / 'collection.json'),
                'instruction': instruction, 'settings': start.get('settings', {}), 'card': start.get('card', {}),
                'stats': dict(stats), 'raw': raw, 'pending_requests': pending,
                'errors': (result or {}).get('errors', [])}


@lru_cache(maxsize=64)
def raw_index(path, mtime, size):
    import h5py
    with h5py.File(path, 'r') as file:
        frames = [{'index': int(key), 'step': int(g.attrs['step'])} for key, g in file['observations'].items()]
    return {'available': True, 'frames': frames}


@lru_cache(maxsize=48)
def raw_image(path, mtime, index, cam, depth):
    import h5py
    import numpy as np
    from PIL import Image
    with h5py.File(path, 'r') as file:
        field = 'approximate_depth' if depth else 'color'
        data = file[f'observations/{index:06d}/vision/cam_{cam}/{field}'][:]
    if depth:
        # Fixed 0–2 m scale across frames; invalid depth is black.
        valid = (data > 0) & (data < 65535)
        x = np.clip(data.astype(float) / 2000, 0, 1)
        stops = np.array([[28, 20, 62], [62, 72, 149], [33, 145, 140], [107, 205, 91], [253, 231, 37]])
        data = np.stack([np.interp(x, np.linspace(0, 1, len(stops)), stops[:, k]) for k in range(3)], -1).astype('uint8')
        data[~valid] = 0
    buf = io.BytesIO()
    Image.fromarray(data).save(buf, 'JPEG', quality=88)
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if args and str(args[1] if len(args) > 1 else '') not in ('200', '304'):
            super().log_message(fmt, *args)

    def send(self, body, content_type='application/json; charset=utf-8', status=200):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store' if content_type.startswith('application/json') else 'private, max-age=60')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        from urllib.parse import unquote
        url = urlparse(self.path)
        query = parse_qs(url.query)
        get = lambda key, default='': query.get(key, [default])[0]
        results = self.server.results
        try:
            if url.path == '/api/runs':
                return self.send({'runs': results.runs()})
            if url.path == '/api/run':
                return self.send(results.overview(get('run')))
            if url.path == '/api/task':
                return self.send(results.detail(get('run'), get('task')))
            if url.path == '/api/frame':
                task = results.task(get('run'), get('task'))
                episode = results.episode(task)
                if not episode or not (episode / 'result.json').exists():
                    return self.send({'error': 'Trajectory is still being recorded'}, status=409)
                cam, index = get('cam'), int(get('index', '0'))
                if cam not in CAMS or index < 0 or get('type', 'rgb') not in ('rgb', 'depth'):
                    raise ValueError('Invalid frame')
                path = task / 'trajectory.h5'
                data = raw_image(str(path), path.stat().st_mtime_ns, index, cam, get('type') == 'depth')
                return self.send(data, 'image/jpeg')
            if url.path.startswith('/asset/'):
                path = inside(results.root, unquote(url.path[len('/asset/'):]))
                if path.suffix.lower() not in ('.jpg', '.png', '.csv') and path.name not in ('summary.json', 'result.json'):
                    raise ValueError('Unsupported asset')
            else:
                name = 'index.html' if url.path == '/' else unquote(url.path.lstrip('/'))
                if name not in ('index.html', 'app.js', 'style.css'):
                    raise FileNotFoundError('Page not found')
                path = ROOT / 'web/result_viewer' / name
            self.send(path.read_bytes(), mimetypes.guess_type(str(path))[0] or 'application/octet-stream')
        except (FileNotFoundError, KeyError):
            self.send({'error': 'Not found'}, status=404)
        except ValueError as exc:
            self.send({'error': str(exc)}, status=400)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self.send({'error': f'{type(exc).__name__}: {exc}'}, status=503)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8876)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.results = Results(args.results)
    print(f'RuaHarness results: http://{args.host}:{args.port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
