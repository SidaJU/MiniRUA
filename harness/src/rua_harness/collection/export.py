"""Export exact captured prefixes with the per-request SFT serializer.

data.jsonl contains successful, infrastructure-valid, executed Python targets.
It is not certified for a particular student's context length: the original
serializer's training_eligible=False remains until student encoding preflight.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
import json
from pathlib import Path

from .gateway import digest, read_json, write_json
from .transport.v53_export import ImageStore, build_row


def signature(message):
    return (message.get('content') or '', [
        (c['id'], c['function']['name'], json.loads(c['function']['arguments'])
         if isinstance(c['function']['arguments'], str) else c['function']['arguments'])
        for c in message.get('tool_calls', [])])


def export_batch(root):
    root = Path(root).resolve()
    output = root / 'export'
    output.mkdir(exist_ok=True)
    store = ImageStore(output)
    captures = defaultdict(list)
    for folder in sorted((root / 'requests').iterdir()):
        if folder.is_dir() and (folder / 'result.json').exists():
            if read_json(folder / 'result.json')['status'] == 'completed':
                captures[read_json(folder / 'case.json')['id']].append(folder)
    manifest = read_json(root / 'launch.json')
    all_rows, accepted, episodes = [], [], []
    skipped_targets = []
    filters = Counter()
    for case in manifest['jobs']:
        records = list((root / 'episodes' / case['id']).glob('*/result.json'))
        if not records:
            continue
        if len(records) != 1:
            raise ValueError('Ambiguous episode record')
        record = records[0].parent
        result = read_json(records[0])
        if result.get('turns') == 0 and result.get('cells', 0) == 0:
            episodes.append(dict(id=case['id'], status='quarantined',
                                 reason='Episode ended before the first model turn', record=str(record)))
            continue
        teachers = [m for m in read_json(record / 'transcript.json') if m['role'] == 'assistant']
        cells = defaultdict(list)
        for line in (record / 'cells.jsonl').read_text().splitlines():
            cell = json.loads(line)
            cells[cell['turn']].append(cell)
        committed = {}
        for folder in captures[case['id']]:
            request, response = [read_json(folder / name) for name in ('request.json', 'response.json')]
            turn = 1 + sum(m['role'] == 'assistant' for m in request['messages'])
            if turn <= len(teachers) and signature(response['choices'][0]['message']) == signature(teachers[turn - 1]):
                prefix = [signature(m) for m in request['messages'] if m['role'] == 'assistant']
                if prefix != [signature(m) for m in teachers[:turn - 1]]:
                    raise ValueError('Captured assistant history differs from executed episode')
                committed[turn] = (folder, request, response)
        if len(committed) != len(teachers):
            episodes.append(dict(id=case['id'], status='quarantined', reason='Missing committed API capture'))
            continue
        count = 0
        for turn, (folder, request, response) in sorted(committed.items()):
            hashes = {name: digest((folder / f'{name}.json').read_bytes()) for name in ('request', 'response')}
            receipt = read_json(folder / 'result.json')
            if any(receipt[f'{name}_sha256'] != value for name, value in hashes.items()):
                raise ValueError('Captured request or response hash mismatch')
            prompt_sha256 = case.get('prompt_sha256', manifest['prompt_sha256'])
            system = request['messages'][0]
            if system['role'] != 'system' or digest(system['content'].encode()) != prompt_sha256:
                raise ValueError('Captured system prompt differs from frozen case prompt')
            target = response['choices'][0]['message']
            if not target.get('content') and not target.get('tool_calls'):
                filters['empty_assistant_target'] += 1
                skipped_targets.append(dict(id=case['id'], turn=turn, request_archive=str(folder),
                                            reason='Empty assistant target'))
                continue
            row = build_row(request, response, store, row_id=f'{case["id"]}_t{turn:02d}', meta=dict(
                episode=case['id'], task=case['task'], seed=case['seed'], height_seed=case['height_seed'],
                layout_file=case.get('layout_file'), layout_sha256=case.get('layout_sha256'),
                task_group=case.get('task_group', case['task']), layout_id=case.get('layout_id'),
                repetition=case.get('repetition'), simulation_server=case.get('simulation_server'),
                source_turn=turn, episode_success=result.get('success', False),
                infrastructure_valid=result.get('infrastructure_valid', False),
                record=str(record), request_archive=str(folder),
                request_sha256=hashes['request'], response_sha256=hashes['response'],
                prompt_variant=manifest['prompt_variant'], prompt_sha256=prompt_sha256,
                base_prompt_sha256=manifest['prompt_sha256'], task_skill=case.get('task_skill')))
            all_rows.append(row)
            if not (result.get('success') and result.get('infrastructure_valid')):
                filters['unsuccessful_or_invalid_episode'] += 1
                continue
            calls = row['messages'][-1].get('tool_calls', [])
            if len(calls) != 1 or len(cells[turn]) != 1 or calls[0]['function']['name'] != 'python':
                filters['unsupported_target'] += 1
                continue
            code = calls[0]['function']['arguments']['code']
            cell = cells[turn][0]
            if cell['code'] != code:
                raise ValueError('Captured action differs from executed code')
            error = cell.get('error')
            if error and not (error.startswith('EpisodeOver:') and turn == len(teachers)):
                filters['action_error'] += 1
                continue
            try:
                ast.parse(code)
            except SyntaxError:
                filters['syntax_error'] += 1
                continue
            if not 0 < len(row['images']) <= 20:
                raise ValueError('Unexpected captured image window')
            accepted.append(row)
            count += 1
        episodes.append(dict(id=case['id'], status='exported', success=result.get('success'),
                             turns=len(teachers), accepted_rows=count, record=str(record)))
    for name, rows in [('per_request.jsonl', all_rows), ('data.jsonl', accepted)]:
        path = output / name
        tmp = path.with_suffix('.jsonl.tmp')
        with tmp.open('w') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
        tmp.replace(path)
    write_json(output / 'image_manifest.json', list(store.seen.values()))
    report = dict(schema='rua_harness_captain_per_request_v1', rows=len(all_rows),
                  successful_action_rows=len(accepted), images=len(store.seen), episodes=episodes,
                  filters=dict(filters), training_eligible=False,
                  skipped_targets=skipped_targets,
                  pending_validation='student tokenizer/context-length preflight')
    write_json(output / 'export_audit.json', report)
    return report
