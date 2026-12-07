"""Split an exact input JSONL using a verified reference's IDs, splits and token lengths."""
import argparse
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


def prepare(source, reference, output, extra_reference=None, extra_id_prefixes=()):
    source, reference, output = [Path(p).resolve() for p in (source, reference, output)]
    if output.exists():
        raise FileExistsError(output)
    index_raw = (reference / 'data.index.jsonl').read_bytes()
    index_rows = [json.loads(line) for line in index_raw.splitlines()]
    indexed = {r['id']: r for r in index_rows}
    assert len(indexed) == len(index_rows)
    locations = {key: (reference, reference / 'data.jsonl') for key in indexed}
    extra_indices = {}
    if bool(extra_reference) != bool(extra_id_prefixes):
        raise ValueError('Extra reference and ID prefixes must be supplied together')
    if extra_reference is not None:
        extra_reference = Path(extra_reference).resolve()
        for split in ('train', 'val'):
            path = extra_reference / f'{split}.index.jsonl'
            raw_index = path.read_bytes()
            extra_indices[str(path)] = hashlib.sha256(raw_index).hexdigest()
            for raw in raw_index.splitlines():
                row = json.loads(raw)
                if row['id'].startswith(tuple(extra_id_prefixes)) and row.get('weight', 1) > 0:
                    assert row['id'] not in indexed
                    indexed[row['id']] = dict(row, split=split)
                    locations[row['id']] = (extra_reference, extra_reference / f'{split}.jsonl')
    @lru_cache(maxsize=None)
    def resolve_parent(parent):
        return Path(parent).resolve()
    def image_path(path, root):
        full = root / path
        return str(resolve_parent(str(full.parent)) / full.name)
    def payload(row, root):
        # Only these fields reach the processor; source bookkeeping metadata can differ.
        paths = [c['image'] for m in row['messages'] if isinstance(m['content'], list)
                 for c in m['content'] if c.get('type') == 'image']
        assert paths == row['images']
        for m in row['messages']:
            if isinstance(m['content'], list):
                for c in m['content']:
                    if c.get('type') == 'image':
                        c['image'] = image_path(c['image'], root)
        return dict(messages=row['messages'], tools=row['tools'],
                    images=[image_path(p, root) for p in row['images']])
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f'.{output.name}-', dir=output.parent))
    writers, counts, seen = {}, Counter(), set()
    episodes = {'train': set(), 'val': set()}
    source_digest = hashlib.sha256()
    try:
        for split in episodes:
            writers[split] = ((temp / f'{split}.jsonl').open('wb'),
                              (temp / f'{split}.index.jsonl').open('w'))
        with source.open('rb') as stream, ExitStack() as refs:
            originals = {}
            for raw in stream:
                source_digest.update(raw)
                row = json.loads(raw)
                key = row['id']
                assert key not in seen
                seen.add(key)
                entry = indexed[key]
                reference_root, reference_file = locations[key]
                if reference_file not in originals:
                    originals[reference_file] = refs.enter_context(reference_file.open('rb'))
                original = originals[reference_file]
                original.seek(entry['offset'])
                previous = json.loads(original.read(entry['bytes']))
                assert previous['id'] == key
                assert row['meta']['episode'] == previous['meta']['episode']
                # The new file already has absolute image paths, so raw rows remain portable.
                assert all(Path(p).is_absolute() for p in row['images'])
                assert payload(row, source.parent) == payload(previous, reference_root), f'Changed model input: {key}'
                split = entry['split']
                episodes[split].add(row['meta']['episode'])
                data, index = writers[split]
                index.write(json.dumps(dict(entry, offset=data.tell(), bytes=len(raw))) + '\n')
                data.write(raw)
                counts[split] += 1
        for data, index in writers.values():
            data.close()
            index.close()
        assert seen == set(indexed)
        assert not episodes['train'] & episodes['val']
        (temp / 'fixed_val.jsonl').symlink_to('val.jsonl')
        manifest = dict(source=str(source), source_sha256=source_digest.hexdigest(),
                        reference=str(reference), reference_index_sha256=hashlib.sha256(index_raw).hexdigest(),
                        extra_reference=str(extra_reference) if extra_reference else None,
                        extra_id_prefixes=list(extra_id_prefixes), extra_indices_sha256=extra_indices,
                        rows=dict(counts), episodes={s: len(v) for s, v in episodes.items()},
                        source_rows_copied_verbatim=True, all_model_inputs_verified_against_reference=True,
                        split_policy='Preserve reference train/validation assignment by row ID and complete episode',
                        optimizer_steps_per_epoch=(counts['train'] + 31) // 32,
                        total_optimizer_steps_2_epochs=2 * ((counts['train'] + 31) // 32))
        (temp / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        temp.rename(output)
    except BaseException:
        for data, index in writers.values():
            data.close()
            index.close()
        shutil.rmtree(temp)
        raise
    print(json.dumps(dict(output=str(output), **manifest)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--extra-reference', type=Path)
    parser.add_argument('--extra-id-prefix', action='append', default=[])
    args = parser.parse_args()
    prepare(args.source, args.reference, args.output, args.extra_reference, args.extra_id_prefix)
