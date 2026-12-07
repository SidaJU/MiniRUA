"""Snapshot sampled training conversations from the downloaded OneVision parquet shards."""
import argparse
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import random
import re
import shutil
from tempfile import TemporaryDirectory

from PIL import Image

from vqa_grounding import align_pair, SOURCES


def normalize(turns, image_name, subset=None, grounding_counts=None):
    cleaned = []
    messages = []
    markers = 0
    roles = {'user': 'user', 'human': 'user', 'gpt': 'assistant', 'assistant': 'assistant', 'system': 'system'}
    stripped = 0
    for turn in turns:
        role = roles.get(turn.get('role') or turn.get('from'))
        text = turn.get('content') or turn.get('value')
        if not role or not isinstance(text, str) or not text.strip():
            raise ValueError('missing_role_or_text')
        if role == 'assistant':
            text, count = re.subn(r'^\s*<think>.*?</think>\s*', '', text, count=1, flags=re.I | re.S)
            stripped += count
        if not text.strip() or re.search(r'</?think>|<\|[^\n<>]+\|>', text, re.I):
            raise ValueError('ambiguous_control_tokens')
        cleaned.append([role, text])
    if image_name and subset in SOURCES:
        for before, after in zip(cleaned, cleaned[1:]):
            if before[0] == 'user' and after[0] == 'assistant':
                before[1], after[1], kind = align_pair(subset, before[1], after[1])
                if grounding_counts is not None and kind != 'plain':
                    grounding_counts['grounding/' + subset + '/' + kind] += 1
    for role, text in cleaned:
        if '<image>' in text:
            if role != 'user' or not image_name:
                raise ValueError('unmatched_image_marker')
            content = []
            for i, piece in enumerate(text.split('<image>')):
                if i:
                    markers += 1
                    content.append({'type': 'image', 'image': image_name})
                if piece:
                    content.append({'type': 'text', 'text': piece})
        else:
            content = text
        messages.append({'role': role, 'content': content})
    dialog = messages[1:] if messages and messages[0]['role'] == 'system' else messages
    if not dialog or len(dialog) % 2 or any(m['role'] != ('user', 'assistant')[i % 2] for i, m in enumerate(dialog)):
        raise ValueError('invalid_dialog_order')
    if image_name and not markers:
        first = dialog[0]
        first['content'] = [{'type': 'image', 'image': image_name}, {'type': 'text', 'text': first['content']}]
        markers = 1
    return messages, [image_name] * markers, stripped


def prepare(source, output, count, seed, workers, manifests=None):
    import pyarrow.parquet as pq

    manifests = manifests or ['download-manifest.json']
    documents = [json.loads((source / name).read_text()) for name in manifests]
    if len({(m['repo'], m['revision']) for m in documents}) != 1:
        raise ValueError('OneVision manifests must refer to the same repository and revision')
    items = {}
    for document in documents:
        for record in document['files']:
            if record['path'] in items and items[record['path']] != record:
                raise ValueError(f"Conflicting shard metadata: {record['path']}")
            items[record['path']] = record
    files = []
    for item in sorted(items.values(), key=lambda x: x['path']):
        path = source / item['path']
        if not path.match('*/train-*.parquet'):
            continue
        if not path.is_file() or path.stat().st_size != item['bytes']:
            raise ValueError(f'Download incomplete: {path}')
        files.append((path, pq.read_metadata(path).num_rows))
    total = sum(n for _, n in files)
    if count <= 0 or not total:
        raise ValueError('Expected training conversations in the source manifest')
    selected = sorted(random.Random(seed).sample(range(total), min(count, total)))
    tasks = []
    begin = 0
    for i, (path, n) in enumerate(files):
        indices = [j - begin for j in selected[bisect_left(selected, begin):bisect_left(selected, begin+n)]]
        if indices:
            tasks.append((i, path, indices))
        begin += n
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f'Choose a fresh output directory: {output}')
    with TemporaryDirectory(dir=output.parent, prefix='.onevision-') as tmp:
        folder = Path(tmp) / 'snapshot'
        folder.mkdir()

        def extract(task):
            i, path, indices = task
            parquet = pq.ParquetFile(path, memory_map=True)
            counts = Counter()
            image_dir = folder / 'images' / str(i)
            image_dir.mkdir(parents=True)
            with (folder / f'{i}.jsonl').open('w') as out:
                offset = 0
                for group in range(parquet.num_row_groups):
                    end = offset + parquet.metadata.row_group(group).num_rows
                    if bisect_left(indices, end) == bisect_left(indices, offset):
                        offset = end
                        continue
                    for batch in parquet.iter_batches(batch_size=32, row_groups=[group],
                                                       columns=['id', 'image', 'conversations']):
                        limit = offset + len(batch)
                        for j in indices[bisect_left(indices, offset):bisect_left(indices, limit)]:
                            row = batch.slice(j-offset, 1).to_pylist()[0]
                            img = row['image']
                            name = f'images/{i}/{j}.img' if img is not None else None
                            try:
                                grounding_counts = Counter()
                                messages, images, stripped = normalize(row['conversations'], name, path.parent.name,
                                                                        grounding_counts)
                                size = None
                                if img is not None:
                                    with Image.open(BytesIO(img['bytes'])) as picture:
                                        picture.load()
                                        size = picture.size
                                    (folder / name).write_bytes(img['bytes'])
                            except (ValueError, SyntaxError, Image.DecompressionBombError) as exc:
                                counts['skipped/' + str(exc)[:80]] += 1
                                continue
                            except OSError as exc:
                                if exc.errno is not None:  # Disk and filesystem errors must abort publication.
                                    raise
                                counts['skipped/image_decode'] += 1
                                continue
                            result = dict(id=f'{path.parent.name}/{path.stem}/{j}', source_id=row['id'],
                                          messages=messages, images=images, image_size=size, tools=[])
                            out.write(json.dumps(result, ensure_ascii=False) + '\n')
                            counts.update(grounding_counts)
                            counts['subset/' + path.parent.name] += 1
                            counts['conversations'] += 1
                            counts['image' if images else 'text'] += 1
                            counts['stripped_thinking'] += stripped
                        offset = limit
            return counts

        counts = Counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for stats in pool.map(extract, tasks):
                counts.update(stats)
        if not counts['conversations']:
            raise ValueError('No eligible conversations')
        with (folder / 'conversations.jsonl').open('wb') as out:
            for i, _, _ in tasks:
                part = folder / f'{i}.jsonl'
                with part.open('rb') as src:
                    shutil.copyfileobj(src, out)
                part.unlink()
        info = dict(source=str(source), revision=documents[0]['revision'], manifests=[str(p) for p in manifests],
                    subsets=sorted({p.parent.name for p, _ in files}),
                    shards=len(files), source_rows=total, sampled=len(selected), seed=seed, counts=counts)
        (folder / 'source.json').write_text(json.dumps(info, indent=2))
        folder.rename(output)
    print(json.dumps(info), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--manifest', action='append', help='Repeat to combine manifests from the same revision')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--count', type=int, default=36000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    prepare(args.source, args.output, args.count, args.seed, args.workers, args.manifest)
