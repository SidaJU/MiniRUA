"""Export native last-turn generation prompts, excluding the held-out assistant answer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow.parquet as pq
from prepare_onevision import normalize


def export_questions(snapshot, source):
    with (snapshot / 'conversations.jsonl').open('rb') as rows, (snapshot / 'qwen27b.index').open() as index:
        selected = []
        for line in index:
            offset, length = map(int, line.split())
            rows.seek(offset)
            row = json.loads(rows.readline())
            shard, number = row['id'].rsplit('/', 1)
            selected.append((shard, int(number), row['source_id'], row['images'], length))

    def read_shard(items):
        shard = items[0][0]
        table = pq.ParquetFile(source / (shard + '.parquet')).read(columns=['id', 'conversations'])
        raw = table.take([item[1] for item in items]).to_pylist()
        result = []
        for (_, number, source_id, images, length), original in zip(items, raw, strict=True):
            if source_id != original['id']:
                raise ValueError(f'Source ID mismatch at {shard}/{number}')
            # No box conversion or task instructions derived from the reference answer.
            messages, markers, _ = normalize(original['conversations'], images[0] if images else None)
            if markers != images:
                raise ValueError(f'Image order mismatch at {shard}/{number}')
            assert messages[-2]['role'] == 'user' and messages[-1]['role'] == 'assistant'
            prompts = messages[:-1]
            result.append(dict(id=f'{shard}/{number}', messages=prompts, images=images, length_estimate=length))
        return result

    groups = (list(items) for _, items in groupby(selected, key=lambda item: item[0]))
    dest = snapshot / 'native-last-prompts.jsonl'
    count = turns = 0
    with NamedTemporaryFile(mode='w', dir=snapshot, delete=False) as out:
        tmp = Path(out.name)
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for batch in pool.map(read_shard, groups):
                    for row in batch:
                        out.write(json.dumps(row, ensure_ascii=False) + '\n')
                        count += 1
                        turns += sum(m['role'] == 'user' for m in row['messages'])
            if not count:
                raise ValueError('No eligible OneVision questions')
            out.flush()
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    print(f'{dest}: {count} conversations, {turns} user turns including history', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--snapshot', type=Path, required=True)
    ap.add_argument('--source', type=Path, required=True)
    args = ap.parse_args()
    export_questions(args.snapshot, args.source)
