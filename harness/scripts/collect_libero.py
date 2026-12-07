"""Run every supported LIBERO-PRO task once, preserving failures and per-call timings."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rua_harness.benches.libero.protocol import NO_INIT_STATES, test_tasks
from collect_robodojo import summarize, write_json


def run_one(args, task):
    folder = args.output / task
    status_path = folder / 'collection.json'
    if status_path.exists():
        return json.loads(status_path.read_text())
    if (folder / 'episodes').exists() and any((folder / 'episodes').iterdir()):
        raise RuntimeError(f'Unfinished episode exists; inspect before restarting: {folder}')
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, '-u', '-m', 'rua_harness.benches.run', '--bench', 'libero',
           '--task', task, '--seed', str(args.seed), '--out', str(folder / 'episodes'),
           '--python', args.sim_python, '--env-file', args.env_file, '--egl', args.gpu]
    for setting in [f'model={args.model}', f'api_base={args.api_base}', 'api_proxy=',
                    f'api_key_file={args.key_file}', 'api=openai', 'responses=no',
                    'reasoning_effort=low', 'history_reasoning=yes', 'skills=yes',
                    'max_tokens=8192', 'max_turns=40', 'budget_s=7200',
                    'sam3_url=http://127.0.0.1:18300']:
        cmd.extend(['--set', setting])
    write_json(folder / 'command.json', cmd)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith('RUA_HARNESS_') and k not in
           ('OPENAI_API_KEY', 'EASYROUTER_API_KEY', 'CUDA_VISIBLE_DEVICES',
            'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy')}
    env.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
    started = time.monotonic()
    status = {'task': task, 'seed': args.seed, 'gpu': args.gpu}
    print('START', task, flush=True)
    proc = None
    try:
        with (folder / 'policy.log').open('w') as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        status['process_exit'] = proc.wait(timeout=15000)
        paths = list((folder / 'episodes').glob('*/result.json'))
        if len(paths) != 1:
            raise RuntimeError(f'Expected one result, found {len(paths)}; see policy.log')
        result = json.loads(paths[0].read_text())
        status.update(status='collected', success=result['success'], end=result['end'],
                      turns=result['turns'], steps=result.get('step'),
                      episodes=[str(paths[0].relative_to(args.output))])
        if result['end'] in ('error', 'gateway_error') or (result.get('verdict') or {}).get('failure'):
            status.update(status='infrastructure_error', error=result.get('errors') or result['end'])
    except Exception as exc:
        status.update(status='infrastructure_error', error=f'{type(exc).__name__}: {exc}')
    finally:
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        status['wall_s'] = round(time.monotonic() - started, 3)
        write_json(status_path, status)
    print('RESULT', json.dumps(status), flush=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/libero_eval')
    parser.add_argument('--sim-python', default=str(ROOT / '.venvs/bench-libero/bin/python'))
    parser.add_argument('--env-file', default=str(ROOT / '.bench-data/libero-pro/env.sh'))
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=20)
    parser.add_argument('--model', default='fast-rua-qwen27b')
    parser.add_argument('--api-base', default='http://127.0.0.1:48710/v1')
    parser.add_argument('--key-file', default='~/.config/rua_harness/api-key')
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = test_tasks()
    first = 'libero_goal_swap_t0'
    tasks = [first] + [t for t in tasks if t != first]
    manifest = {'bench': 'libero', 'tasks': tasks, 'seed': args.seed, 'model': args.model,
                'checkpoint': os.environ.get('MODEL_PATH', 'Qwen/Qwen3.8-27B'), 'skills': True,
                'api': 'chat', 'api_base': args.api_base, 'reasoning_effort': 'low',
                'history_reasoning': True, 'max_model_len': 262144, 'max_tokens': 8192,
                'max_turns': 40, 'trials_per_task': 1, 'workers': args.workers, 'gpus': [args.gpu],
                'cameras': ['agentview', 'wrist'], 'depth': 'native LIBERO-PRO RGB-D for both cameras',
                'excluded_missing_initial_states': sorted(NO_INIT_STATES),
                'simulator_python': args.sim_python, 'simulator_env': args.env_file}
    manifest_path = args.output / 'manifest.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest, 'Existing run settings differ'
    else:
        write_json(manifest_path, manifest)
    # The first task validates the full stack and counts as its single retained episode.
    first_result = run_one(args, first)
    summarize(args.output)
    if first_result['status'] == 'infrastructure_error':
        raise RuntimeError('First task hit an infrastructure error; batch halted, see collection.json')
    halt = threading.Event()

    def slot(group):
        for task in group:
            if halt.is_set():
                return
            result = run_one(args, task)
            if result['status'] == 'infrastructure_error':
                halt.set()
                print('HALTING new tasks after infrastructure error:', task, flush=True)
                return

    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(slot, tasks[1:][i::args.workers]) for i in range(args.workers)]
        while not all(j.done() for j in jobs):
            summarize(args.output)
            time.sleep(10)
        for job in jobs:
            job.result()
    summary = summarize(args.output)
    print('FINISHED', json.dumps({k: summary[k] for k in ['collected', 'successes']}), flush=True)


if __name__ == '__main__':
    main()
