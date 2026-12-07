"""Export immutable, per-request RuaHarness views without replaying robot actions.

The default output is explicitly diagnostic. An upstream run's success flag is
not a training-admission certificate. Raw request/response hashes, original
tool schemas and image bytes are preserved; provider reasoning blobs are never
exported as text. No helper rewrite or CaPtain-specific completion rule applies.
"""
from __future__ import annotations

import argparse
import base64
import copy
import gzip
import hashlib
import io
import json
from collections import Counter
from pathlib import Path


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path):
    if path.suffix == '.gz':
        with gzip.open(path, 'rt') as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


class ImageStore:
    def __init__(self, root: Path):
        self.root = root
        self.seen = {}
        (root / 'images').mkdir(parents=True, exist_ok=True)

    def add(self, url: str) -> str:
        from PIL import Image
        if not isinstance(url, str) or not url.startswith('data:image/') or ';base64,' not in url:
            raise ValueError('Only captured, inline image bytes are accepted; remote fetch is disabled')
        header, encoded = url.split(',', 1)
        raw = base64.b64decode(encoded, validate=True)
        key = digest(raw)
        if key not in self.seen:
            with Image.open(io.BytesIO(raw)) as image:
                fmt, size = image.format, image.size
                image.verify()
            if fmt not in ('PNG', 'JPEG', 'WEBP'):
                raise ValueError(f'Unsupported captured image format: {fmt}')
            ext = {'PNG': 'png', 'JPEG': 'jpg', 'WEBP': 'webp'}[fmt]
            rel = f'images/{key}.{ext}'
            target = self.root / rel
            if target.exists() and digest(target.read_bytes()) != key:
                raise ValueError('Image store hash collision or corruption')
            if not target.exists():
                target.write_bytes(raw)
            self.seen[key] = dict(path=rel, sha256=key, bytes=len(raw), size=list(size), mime=header.split(';')[0][5:])
        return self.seen[key]['path']


def normalize_messages(messages: list[dict], images: ImageStore):
    """Change serialization only: null text -> empty, arguments -> JSON object."""
    output, ordered_images, details = [], [], []
    for message in messages:
        role = message['role']
        if role not in ('system', 'user', 'assistant', 'tool'):
            raise ValueError(f'Unsupported role {role!r}')
        allowed = {'role', 'content', 'tool_calls', 'tool_call_id', 'name'}
        unexpected = set(message) - allowed
        if unexpected:
            raise ValueError(f'Unexpected model-visible fields require an explicit mapping: {sorted(unexpected)}')
        out = copy.deepcopy(message)
        content = message.get('content')
        if content is None:
            out['content'] = ''
        elif isinstance(content, list):
            converted = []
            for item in content:
                if item['type'] == 'text':
                    converted.append({'type': 'text', 'text': item['text']})
                elif item['type'] == 'image_url':
                    value = item['image_url']
                    url = value if isinstance(value, str) else value['url']
                    path = images.add(url)
                    ordered_images.append(path)
                    details.append(value.get('detail', 'auto') if isinstance(value, dict) else 'auto')
                    converted.append({'type': 'image', 'image': path})
                else:
                    raise ValueError(f'Unsupported content part: {item["type"]}')
            out['content'] = converted
        elif not isinstance(content, str):
            raise ValueError('Invalid message content')
        for call in out.get('tool_calls', []):
            if call.get('type') != 'function':
                raise ValueError('Non-function tool call')
            args = call['function']['arguments']
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict):
                raise ValueError('Tool arguments must encode an object')
            call['function']['arguments'] = args
        output.append(out)
    return output, ordered_images, details


def check_call_links(messages: list[dict]):
    pending, seen = set(), set()
    for message in messages:
        for call in message.get('tool_calls', []):
            key = call['id']
            if key in seen:
                raise ValueError(f'Duplicate call ID: {key}')
            pending.add(key)
            seen.add(key)
        if message['role'] == 'tool':
            key = message['tool_call_id']
            if key not in pending:
                raise ValueError(f'Orphan or repeated tool response: {key}')
            pending.remove(key)
    # The last assistant is the target; its calls deliberately have no results.
    target_ids = {c['id'] for c in messages[-1].get('tool_calls', [])}
    if pending != target_ids:
        raise ValueError('Unresolved historical tool calls')


def build_row(request: dict, response: dict, store: ImageStore, *, row_id: str, meta: dict):
    choices = response.get('choices', [])
    if len(choices) != 1:
        raise ValueError('Expected exactly one assistant choice')
    target = choices[0]['message']
    if target.get('role') != 'assistant':
        raise ValueError('Target is not an assistant response')
    messages, paths, image_details = normalize_messages(request['messages'] + [target], store)
    if not messages[-1].get('tool_calls') and not messages[-1].get('content'):
        raise ValueError('Empty assistant target')
    check_call_links(messages)
    names = {t['function']['name'] for t in request.get('tools', [])}
    if names != {'python'}:
        raise ValueError(f'Unexpected RuaHarness tool contract: {names}')
    for call in messages[-1].get('tool_calls', []):
        fn = call['function']
        if fn['name'] not in names:
            raise ValueError('Target calls unknown tool')
        args = fn['arguments']
        if fn['name'] == 'python' and (set(args) != {'code'} or not isinstance(args['code'], str)):
            raise ValueError('Invalid python tool arguments')
    return dict(id=row_id, images=paths, tools=copy.deepcopy(request['tools']), messages=messages,
                meta=dict(meta, turn_index=sum(m['role'] == 'assistant' for m in messages)-1,
                          image_details=image_details, source='rua_harness_agent', loss_weight=1.0,
                          teacher_model=request['model'], reasoning_effort=request.get('reasoning_effort'),
                          max_output_tokens=request.get('max_tokens'), finish_reason=choices[0].get('finish_reason'),
                          training_eligible=False, purpose='context_and_export_preflight'))


def export_runs(runs: list[Path], out: Path):
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Refusing to overwrite nonempty export: {out}')
    out.mkdir(parents=True, exist_ok=True)
    store = ImageStore(out)
    report = dict(status='running', training_eligible=False, runs=[], episodes=[], issues=[],
                  rows=0, successful_episode_rows=0, provider_warnings=[], schema='rua_harness_captain_per_request_v1')
    write_json(out / 'export_audit.json', report)
    counts = Counter()
    try:
        with (out / 'diagnostic.jsonl').open('w') as stream:
            for run in runs:
                run = run.resolve()
                config_path, result_path = run/'RUN_CONFIG.json', run/'artifacts/results.json'
                config, results = read_json(config_path), read_json(result_path)
                report['runs'].append(dict(path=str(run), config_sha256=digest(config_path.read_bytes()),
                                           results_sha256=digest(result_path.read_bytes()),
                                           training_eligible=config.get('training_eligible', False)))
                for episode in results['episodes']:
                    if episode['status'] != 'completed':
                        raise ValueError('Non-completed canonical episode')
                    attempt = episode['canonical_attempt']
                    root = run/'teacher'/attempt
                    requests = sorted((x for x in root.iterdir() if x.is_dir()), key=lambda x: x.name)
                    accepted, errors = 0, 0
                    for p in requests:
                        api_meta = read_json(p/'meta.json')
                        if api_meta.get('status') != 'completed':
                            errors += 1
                            continue
                        req_path, res_path, upstream_path = p/'request.json.gz', p/'response.json.gz', p/'upstream_response.json.gz'
                        req, res, upstream = read_json(req_path), read_json(res_path), read_json(upstream_path)
                        raw_status = upstream.get('status')
                        warning = None if raw_status == 'completed' else dict(status=raw_status, details=upstream.get('incomplete_details'))
                        meta = dict(episode=f'{run.name}/{attempt}', request_index=accepted,
                                    task=episode['task'], suite=episode['task'], layout=episode['layout'], seed=episode['seed'],
                                    episode_success=episode['success'], episode_score=episode['score'],
                                    request_path=str(req_path), response_path=str(res_path),
                                    request_sha256=digest(req_path.read_bytes()), response_sha256=digest(res_path.read_bytes()),
                                    upstream_sha256=digest(upstream_path.read_bytes()), provider_status=raw_status,
                                    provider_warning=warning, request_capture_id=p.name)
                        row = build_row(req, res, store, row_id=f'{run.name}/{attempt}/{p.name}', meta=meta)
                        stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
                        if warning:
                            report['provider_warnings'].append(dict(id=row['id'], **warning))
                        accepted += 1
                        report['rows'] += 1
                        report['successful_episode_rows'] += int(episode['success'])
                        counts[episode['task']] += 1
                    if accepted != episode['model_replies']:
                        raise ValueError(f'{attempt}: captured {accepted} replies != result {episode["model_replies"]}')
                    report['episodes'].append(dict(run=run.name, attempt=attempt, success=episode['success'],
                                                   rows=accepted, excluded_api_errors=errors))
        report.update(status='complete', task_row_counts=dict(counts), unique_images=len(store.seen),
                      image_bytes=sum(x['bytes'] for x in store.seen.values()),
                      dataset_sha256=digest((out/'diagnostic.jsonl').read_bytes()))
        write_json(out/'image_manifest.json', list(store.seen.values()))
    except Exception as exc:
        report.update(status='failed')
        report['issues'].append(f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write_json(out/'export_audit.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    report = export_runs(args.runs, args.out)
    print(json.dumps({k: report[k] for k in ('status', 'rows', 'successful_episode_rows', 'unique_images', 'issues')}))


if __name__ == '__main__':
    main()
