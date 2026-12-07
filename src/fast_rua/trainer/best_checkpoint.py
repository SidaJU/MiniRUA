"""Protect complete checkpoints outside rolling retention, using same-filesystem hard links."""
import fcntl
import json
import logging
import math
import os
from pathlib import Path
import shutil
import time
import uuid

METRIC = 'training/initial_state_sampling/success_rate_skip_imputed'
LOG = logging.getLogger(__name__)


def _write_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def preserve_best(run_dir, checkpoint_root, step, score, metric=METRIC):
    """Keep one managed best plus manually pinned checkpoints. Ties keep the earlier step.

    Score is the training rollout metric associated with this saved update, not a
    separate evaluation of the saved weights. The completion tracker is mandatory.
    """
    run_dir, checkpoint_root = Path(run_dir), Path(checkpoint_root)
    if not math.isfinite(score):
        return None
    archive = run_dir / 'best_checkpoints'
    archive.mkdir(parents=True, exist_ok=True)
    with (archive / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = archive / 'best.json'
        previous = json.loads(manifest.read_text()) if manifest.exists() else None
        if previous and previous['metric'] != metric:
            raise ValueError('Best-checkpoint metric changed; use a separate archive/run')
        if previous and score <= previous['score']:
            return None
        tracker = checkpoint_root / 'latest_checkpointed_iteration.txt'
        if not tracker.exists() or int(tracker.read_text().strip() or '-1') < step:
            return None
        source = checkpoint_root / f'global_step_{step}'
        destination = archive / source.name
        # A manual protected copy can survive the rolling source being deleted.
        candidate = destination if destination.is_dir() else source
        if not (candidate / 'data.pt').is_file() or not list((candidate / 'actor').glob('model*.pt')):
            return None
        if not destination.exists():
            temporary = archive / f'.{source.name}.{uuid.uuid4().hex}.tmp'
            try:
                shutil.copytree(source, temporary, copy_function=os.link)
                source_files = {p.relative_to(source): p.stat() for p in source.rglob('*') if p.is_file()}
                copied = {p.relative_to(temporary): p.stat() for p in temporary.rglob('*') if p.is_file()}
                if source_files.keys() != copied.keys() or any(
                    (v.st_ino, v.st_dev, v.st_size) !=
                    (copied[k].st_ino, copied[k].st_dev, copied[k].st_size)
                    for k, v in source_files.items()
                ):
                    raise RuntimeError('Checkpoint changed while being protected')
                _write_json(temporary / '.auto_best.json', {'step': step, 'metric': metric, 'score': score})
                temporary.rename(destination)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
        record = {'step': step, 'score': score, 'metric': metric, 'path': str(destination),
                  'score_semantics': 'Training rollout associated with saved step; not saved-weight evaluation',
                  'updated_unix': time.time()}
        _write_json(manifest, record)
        # Only delete archives owned by this helper, after the replacement is published.
        # Manual copies (including explicitly pinned step32) are never removed.
        if previous and previous['step'] != step:
            old = archive / f"global_step_{previous['step']}"
            if (old / '.auto_best.json').is_file() and not (old / '.pinned').exists():
                shutil.rmtree(old)
        LOG.info('Protected best checkpoint step=%d score=%.6f path=%s', step, score, destination)
        return record

