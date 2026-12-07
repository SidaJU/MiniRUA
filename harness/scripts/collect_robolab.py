#!/usr/bin/env python3
"""Collect RoboLab with Chat->Responses capture and SFT serialization.

Agent, API capture, SAM and export run locally; only simulation uses remote TLS.
Example: scripts/collect_robolab.sh --task MarkerInMugTask --seed 0 --height-seed 0
No task arguments uses config/robolab_collection.json's ten-task batch.
Each batch is new; old trajectories are never rewritten. A live summary is
written to launch.json; requests/ preserves every API attempt, including failures.
Export runs when episodes finish; all captured decisions are in per_request.jsonl,
successful executed targets in data.jsonl. Student encoding preflight is separate.
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import ssl
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rua_harness.collection.gateway import CaptureGateway, read_json, write_json
from rua_harness.collection.export import export_batch
from rua_harness.collection.prompts import freeze_case_prompts


def health(endpoint, tls_dir):
    from rua_harness.benches import wire
    addr = urlparse(endpoint)
    if addr.scheme != 'tls' or not addr.hostname or not addr.port:
        raise ValueError('Remote simulator requires tls://host:port')
    context = ssl.create_default_context(cafile=str(tls_dir / 'ca.crt'))
    context.load_cert_chain(str(tls_dir / 'client.crt'), str(tls_dir / 'client.key'))
    with socket.create_connection((addr.hostname, addr.port), timeout=10) as raw:
        with context.wrap_socket(raw, server_hostname=addr.hostname) as conn:
            wire.send(conn, {'op': 'health'})
            return wire.recv(conn)


def worker(case_file):
    from rua_harness.runtime import card
    from rua_harness.benches.run import main as run
    case = read_json(case_file)
    root = Path(case['root'])
    manifest = read_json(root / 'launch.json')
    prompt = Path(case.get('prompt_file', root / 'frozen/system_prompt.md')).read_text()
    if hashlib.sha256(prompt.encode()).hexdigest() != case.get('prompt_sha256', manifest['prompt_sha256']):
        raise ValueError('Frozen prompt hash mismatch')
    original = card.system_prompt
    card.system_prompt = lambda bench, variant=None: prompt if bench == 'robolab' else original(bench, variant)
    cfg = manifest['configuration']
    layout_args = []
    if case.get('layout_file'):
        if hashlib.sha256(Path(case['layout_file']).read_bytes()).hexdigest() != case['layout_sha256']:
            raise ValueError('Frozen layout hash mismatch')
        layout = read_json(case['layout_file'])
        if case.get('task_sha256') and hashlib.sha256(Path(layout['task_file']).read_bytes()).hexdigest() != case['task_sha256']:
            raise ValueError('Frozen task source hash mismatch')
        for name, expected in case.get('task_bundle_sha256', {}).items():
            if hashlib.sha256((Path(layout['task_file']).parent / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f'Frozen task dependency hash mismatch: {name}')
        layout_args = ['--layout-file', case['layout_file']]
    return run(['--bench', 'robolab', '--task', case['task'], '--seed', str(case['seed']),
                '--height-seed', str(case['height_seed']), '--prompt-variant', manifest['prompt_variant'],
                '--python', cfg['simulator_python'], '--sim-socket', case.get('simulation_endpoint', cfg['simulation_endpoint']),
                '--config', str(root / 'agent_config.json'), '--out', str(root / 'episodes' / case['id']),
                '--set', f'api_base={manifest["gateway_url"]}/cases/{case["id"]}/v1', *layout_args])


def load_cases(path, seed=0, height_seed=0):
    from rua_harness.benches.robolab.layout import validate_layout

    cases = read_json(path)
    if not isinstance(cases, list) or not cases:
        raise ValueError('Cases file must contain a nonempty list')
    seen = set()
    jobs = []
    for case in cases:
        if any(not re.fullmatch(r'[A-Za-z0-9_]+', case[k]) for k in ('id', 'task')):
            raise ValueError('Invalid case id or task class')
        if case['id'] in seen:
            raise ValueError('Case ids must be distinct')
        seen.add(case['id'])
        path = Path(case['layout_file']).resolve(strict=True)
        layout = read_json(path)
        validate_layout(layout, case['task'])
        if layout.get('case_id') != case['id']:
            raise ValueError('Layout case_id does not match case id')
        jobs.append(dict(id=case['id'], task=case['task'], label=case.get('label', case['id']),
                         task_group=case.get('task_group', case['task']), layout_id=case.get('layout_id', case['id']),
                         repetition=int(case.get('repetition', 1)),
                         seed=int(case.get('seed', seed)), height_seed=int(case.get('height_seed', height_seed)),
                         layout=layout, layout_source=str(path)))
    return jobs


def freeze_jobs(specs, root):
    jobs = []
    for spec in specs:
        job = dict(spec, root=str(root), status='pending')
        if 'layout' in job:
            layout = dict(job.pop('layout'))
            if layout.get('task_file'):
                source = Path(layout['task_file']).resolve(strict=True)
                task_hash = hashlib.sha256(source.read_bytes()).hexdigest()
                # Keep sibling imports and Path(__file__).with_suffix('.goal.json') valid.
                dependencies = sorted(p for p in source.parent.iterdir() if p.is_file() and p.suffix in ('.py', '.json'))
                hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in dependencies}
                bundle = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
                target = root / 'frozen/tasks' / bundle / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                for dependency in dependencies:
                    (target.parent / dependency.name).write_bytes(dependency.read_bytes())
                job.update(task_source=str(source), task_sha256=task_hash, task_bundle_sha256=hashes)
                layout['task_file'] = str(target)
            path = root / 'frozen/layouts' / (job['id'] + '.json')
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, layout)
            job.update(layout_file=str(path), layout_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        jobs.append(job)
    return jobs


def simulation_servers(cfg, concurrency):
    servers = cfg.get('simulation_servers') or [dict(id='default', endpoint=cfg['simulation_endpoint'],
                                                   tls_dir=cfg['tls_dir'], capacity=concurrency)]
    if len({s['id'] for s in servers}) != len(servers) or any(int(s['capacity']) < 1 for s in servers):
        raise ValueError('Simulator server ids must be distinct and capacities positive')
    return servers


def available_server(servers, active_jobs):
    counts = {s['id']: sum(j.get('simulation_server') == s['id'] for j in active_jobs) for s in servers}
    candidates = [s for s in servers if counts[s['id']] < s['capacity']]
    return min(candidates, key=lambda s: counts[s['id']] / s['capacity']) if candidates else None


def resume_batch(root, config, concurrency=None):
    root = root.resolve()
    manifest = read_json(root / 'launch.json')
    proc = Path('/proc') / str(manifest['pid']) / 'cmdline'
    if proc.exists() and proc.read_bytes():
        raise RuntimeError('The previous collector is still alive')
    jobs = manifest['jobs']
    if any(j['status'] not in ('pending', 'finished') for j in jobs):
        raise RuntimeError('Resume requires every previously running case to finish')
    cfg = read_json(config)
    allowed = {'concurrency', 'simulation_servers'}
    if {k:v for k,v in cfg.items() if k not in allowed} != {k:v for k,v in manifest['configuration'].items() if k not in allowed}:
        raise ValueError('Resume may only change concurrency and server capacities')
    concurrency = cfg['concurrency'] if concurrency is None else concurrency
    servers = simulation_servers(cfg, concurrency)
    if concurrency < 1 or sum(s['capacity'] for s in servers) < concurrency:
        raise ValueError('Invalid resume concurrency')
    for server in servers:
        status = health(server['endpoint'], Path(server['tls_dir']))
        if not status.get('ok') or status['available_slots'] < server['capacity']:
            raise RuntimeError('Resume requires drained simulator services')
    prompt = (root / 'frozen/system_prompt.md').read_text()
    assert hashlib.sha256(prompt.encode()).hexdigest() == manifest['prompt_sha256']
    case_prompts = {j['id']: Path(j['prompt_file']).read_text() for j in jobs}
    assert all(hashlib.sha256(case_prompts[j['id']].encode()).hexdigest() == j['prompt_sha256'] for j in jobs)
    cases = {j['id']: {k:j[k] for k in ('id','task','seed','height_seed','label','layout_file','layout_sha256',
        'prompt_file','prompt_sha256','task_skill','task_group','layout_id','repetition') if k in j} for j in jobs}
    gateway = CaptureGateway(root, cases, prompt, case_prompts=case_prompts, api_key=Path(cfg['api_key_file']).read_text().strip(),
        upstream=cfg['upstream'], proxy=cfg['api_proxy'], resume=True)
    manifest.setdefault('resumes', []).append(dict(previous_pid=manifest['pid'], previous_configuration=manifest['configuration'],
        at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), pending=sum(j['status']=='pending' for j in jobs)))
    manifest.update(status='running', pid=os.getpid(), configuration=cfg, simulation_servers=servers,
        gateway_url=f'http://127.0.0.1:{gateway.server_port}')
    write_json(root / 'launch.json', manifest)
    return dispatch(root, cfg, manifest, jobs, gateway, concurrency, servers)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=ROOT / 'config/robolab_collection.json')
    parser.add_argument('--task', action='append', help='Repeat to select tasks instead of the configured batch')
    parser.add_argument('--cases', type=Path, help='Explicit case list with per-episode layout_file')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--height-seed', type=int, default=0)
    parser.add_argument('--prompt-variant')
    parser.add_argument('--concurrency', type=int)
    parser.add_argument('--out', type=Path, help='New batch directory under results/robolab')
    parser.add_argument('--resume', type=Path, help='Resume only pending cases in a fully drained batch')
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--export', type=Path, help='Rebuild SFT files from an existing captured batch')
    args = parser.parse_args(argv)
    if args.resume:
        return resume_batch(args.resume, args.config, args.concurrency)
    if args.worker:
        return worker(args.worker)
    if args.export:
        print(json.dumps(export_batch(args.export), ensure_ascii=False))
        return 0
    cfg = read_json(args.config)
    variant = args.prompt_variant or cfg['prompt_variant']
    tasks = args.task or cfg['tasks']
    if args.cases and args.task:
        parser.error('--cases and --task cannot be combined')
    if not tasks or len(set(tasks)) != len(tasks) or any(not re.fullmatch(r'[A-Za-z0-9_]+', t) for t in tasks):
        parser.error('Tasks must be distinct task class names')
    specs = (load_cases(args.cases, args.seed, args.height_seed) if args.cases else
             [dict(id=f'{task}_s{args.seed}_h{args.height_seed}_p01', task=task,
                   seed=args.seed, height_seed=args.height_seed) for task in tasks])
    concurrency = args.concurrency if args.concurrency is not None else cfg['concurrency']
    if concurrency < 1:
        parser.error('Concurrency must be positive')
    servers = simulation_servers(cfg, concurrency)
    if sum(s['capacity'] for s in servers) < min(concurrency, len(specs)):
        raise ValueError('Requested concurrency exceeds configured simulator capacity')
    for server in servers:
        status = health(server['endpoint'], Path(server['tls_dir']))
        if not status.get('ok') or status['available_slots'] < min(server['capacity'], concurrency, len(specs)):
            raise RuntimeError(f'Simulator {server["id"]} does not have enough available slots: {status}')
    from rua_harness.runtime.card import system_prompt
    if not (ROOT / f'prompts/robolab/system_prompt.{variant}.md').is_file():
        raise ValueError('Prompt variant does not exist')
    prompt = system_prompt('robolab', variant)
    key = Path(cfg['api_key_file']).read_text().strip()
    if not key:
        raise ValueError('Empty upstream API key')
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d-%H%M%S')
    root = (args.out or ROOT / f'results/robolab/capture-{stamp}').resolve()
    if not root.is_relative_to(ROOT / 'results/robolab'):
        raise ValueError('Output must be under the remote service shared record root: results/robolab')
    root.mkdir(parents=True, exist_ok=False)
    (root / 'frozen').mkdir()
    (root / 'frozen/system_prompt.md').write_text(prompt)
    source_files = [ROOT / 'scripts/collect_robolab.py', ROOT / 'rua_harness/benches/robolab/backend.py',
                    ROOT / 'rua_harness/benches/robolab/daemon.py',
                    ROOT / 'rua_harness/benches/robolab/server.py',
                    ROOT / 'rua_harness/benches/session.py',
                    ROOT / 'rua_harness/benches/robolab/tool_compat.py',
                    ROOT / 'rua_harness/benches/robolab/layout.py',
                    ROOT / 'rua_harness/benches/robolab/session.py', ROOT / 'rua_harness/benches/run.py',
                    ROOT / 'rua_harness/benches/robolab/table_height_config.json',
                    ROOT / 'rua_harness/benches/robolab/supplemental_cases.json',
                    ROOT / 'rua_harness/benches/robolab/fr3_cameras.json',
                    ROOT / 'rua_harness/vision/wrist_image.py',
                    *sorted((ROOT / 'rua_harness/collection').rglob('*.py'))]
    write_json(root / 'frozen/source_manifest.json', {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files})
    # Local agents do not receive the upstream credential.
    local_key = root / 'gateway.key'
    local_key.write_text('local-capture-only\n')
    local_key.chmod(0o600)
    jobs = freeze_jobs(specs, root)
    skill_options = {'skills_dir': Path(cfg['task_skills_dir'])} if cfg.get('task_skills_dir') else {}
    case_prompts = freeze_case_prompts(root, jobs, prompt, **skill_options)
    cases = {j['id']: {k: j[k] for k in ('id', 'task', 'seed', 'height_seed', 'label',
                                       'layout_file', 'layout_sha256', 'prompt_file', 'prompt_sha256',
                                       'task_skill', 'task_group', 'layout_id', 'repetition') if k in j} for j in jobs}
    gateway = CaptureGateway(root, cases, prompt, case_prompts=case_prompts,
                             api_key=key, upstream=cfg['upstream'], proxy=cfg['api_proxy'])
    manifest = dict(status='running', batch=root.name, pid=os.getpid(), local_agent_host=socket.gethostname(),
                    simulation_endpoint=cfg['simulation_endpoint'], configuration=cfg,
                    simulation_servers=servers,
                    model='gpt-6-astra', reasoning_effort='xhigh', prompt_variant=variant,
                    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                    gateway_url=f'http://127.0.0.1:{gateway.server_port}', jobs=jobs)
    write_json(root / 'launch.json', manifest)
    return dispatch(root, cfg, manifest, jobs, gateway, concurrency, servers)


def dispatch(root, cfg, manifest, jobs, gateway, concurrency, servers):
    local_key = root / 'gateway.key'
    agent = dict(model='gpt-6-astra', api='openai', responses=False, stream=False, history_reasoning=False,
                 api_key_file=str(local_key), api_proxy='', reasoning_effort='xhigh', max_tokens=8192,
                 request_timeout_s=900, max_turns=60, budget_s=1800, skills=False, ladder=False,
                 depth=True, images_max=20, images_low=14, images_bytes_max=10_000_000,
                 sam3_url=cfg['sam3_url'])
    write_json(root / 'agent_config.json', agent)
    env = {k: v for k, v in os.environ.items() if not k.startswith('RUA_HARNESS_')}
    env.pop('OPENAI_API_KEY', None)
    env.update(PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    thread = threading.Thread(target=gateway.serve_forever, daemon=True)
    thread.start()
    pending, active = deque(j for j in jobs if j['status'] == 'pending'), {}
    print(root, flush=True)
    try:
        while pending or active:
            changed = False
            for process, job in list(active.items()):
                if process.poll() is None:
                    continue
                job.update(status='finished', returncode=process.returncode)
                records = list((root / 'episodes' / job['id']).glob('*/result.json'))
                if records:
                    result = read_json(records[0])
                    job.update({k: result.get(k) for k in ('success', 'infrastructure_valid', 'turns', 'end')})
                    job['record'] = str(records[0].parent)
                del active[process]
                changed = True
            # Refill each free slot before rebuilding exports; no wave-level barrier.
            while pending and len(active) < concurrency:
                if (root / 'admission_hold.json').exists():
                    break
                server = available_server(servers, active.values())
                if server is None:
                    break
                job = pending.popleft()
                job.update(simulation_server=server['id'], simulation_endpoint=server['endpoint'])
                tls = Path(server['tls_dir'])
                worker_env = dict(env, RUA_HARNESS_SIM_CA=str(tls / 'ca.crt'),
                                  RUA_HARNESS_SIM_CERT=str(tls / 'client.crt'), RUA_HARNESS_SIM_KEY=str(tls / 'client.key'))
                folder = root / 'case_state' / job['id']
                folder.mkdir(parents=True)
                write_json(folder / 'case.json', job)
                with (folder / 'launch.log').open('wb') as log:
                    process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker',
                                                str(folder / 'case.json')], cwd=ROOT, env=worker_env,
                                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                job.update(status='running', pid=process.pid)
                active[process] = job
                write_json(root / 'launch.json', manifest)
            if changed:
                write_json(root / 'launch.json', manifest)
                try:
                    report = export_batch(root)
                    manifest['export'] = {k: report[k] for k in ('rows', 'successful_action_rows', 'images')}
                    manifest.pop('export_error', None)
                except Exception as exc:
                    manifest['export_error'] = f'{type(exc).__name__}: {exc}'
                write_json(root / 'launch.json', manifest)
            if active or pending:
                time.sleep(2)
        manifest['status'] = 'complete' if all(j.get('infrastructure_valid') for j in jobs) else 'needs_attention'
    finally:
        for process in active:
            process.terminate()
        for process in active:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        gateway.shutdown()
        gateway.server_close()
        thread.join(timeout=5)
        if active or pending:
            manifest['status'] = 'interrupted'
        write_json(root / 'launch.json', manifest)
    return int(manifest['status'] != 'complete' or 'export_error' in manifest)


if __name__ == '__main__':
    raise SystemExit(main())
