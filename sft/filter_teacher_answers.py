"""Create a separate teacher snapshot, dropping whole answers over a token limit."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


def filter_answers(source, output, max_answer_tokens):
    source, output = Path(source).resolve(), Path(output).resolve()
    if max_answer_tokens < 1:
        raise ValueError('max_answer_tokens must be positive')
    if output.exists():
        raise FileExistsError(f'Refusing to replace {output}')
    meta = json.loads((source / 'source.json').read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f'.{output.name}-', dir=output.parent))
    topics, efforts = Counter(), Counter()
    removed, kept, maximum = [], 0, 0
    try:
        shutil.copy2(source / 'source.json', temp / 'original-source.json')
        (temp / 'images').symlink_to((source / 'images').resolve(), target_is_directory=True)
        with (source / 'answers.jsonl').open('rb') as data, \
                (source / 'answers.index').open() as index, \
                (temp / 'answers.jsonl').open('wb') as answers, \
                (temp / 'answers.index').open('w') as filtered_index:
            for entry in index:
                offset, total, topic = entry.split()
                data.seek(int(offset))
                raw = data.readline()
                row = json.loads(raw)
                length = len(row['teacher_ids'])
                if length > max_answer_tokens:
                    removed.append(dict(id=row['id'], topic=topic,
                                        reasoning_effort=row['reasoning_effort'],
                                        answer_tokens=length, total_tokens=int(total),
                                        reason='teacher_answer_too_long'))
                    continue
                filtered_index.write(f'{answers.tell()} {total} {topic}\n')
                answers.write(raw)
                kept += 1
                maximum = max(maximum, length)
                topics[topic] += 1
                efforts[row['reasoning_effort']] += 1
        if kept + len(removed) != meta['trainable'] or not kept:
            raise ValueError('Source index count does not match metadata, or no rows remain')
        excluded = source / 'excluded.jsonl'
        previous = excluded.read_bytes() if excluded.exists() else b''
        if previous and not previous.endswith(b'\n'):
            previous += b'\n'
        dropped = ''.join(json.dumps(row) + '\n' for row in removed).encode()
        (temp / 'filtered-out.jsonl').write_bytes(dropped)
        (temp / 'excluded.jsonl').write_bytes(previous + dropped)
        excluded_topics = Counter(meta.get('excluded_topics', {}))
        excluded_topics.update(row['topic'] for row in removed)
        excluded_reasons = Counter(meta.get('excluded_reasons', {}))
        excluded_reasons['teacher_answer_too_long'] += len(removed)
        meta.update(trainable=kept, topics=dict(topics), reasoning_effort_counts=dict(efforts),
                    publication_policy='successful-only-answer-length-filtered-v1',
                    excluded_count=meta.get('excluded_count', 0) + len(removed),
                    excluded_topics=dict(excluded_topics), excluded_reasons=dict(excluded_reasons),
                    excluded_sha256=hashlib.sha256(previous + dropped).hexdigest(),
                    answer_length_filter=dict(source=str(source), max_answer_tokens=max_answer_tokens,
                                              removed=len(removed), max_retained_answer_tokens=maximum))
        (temp / 'source.json').write_text(json.dumps(meta, indent=2) + '\n')
        temp.rename(output)
    except BaseException:
        shutil.rmtree(temp)
        raise
    return dict(output=str(output), kept=kept, removed=len(removed), max_answer_tokens=maximum)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--max-answer-tokens', type=int, default=32768)
    args = parser.parse_args()
    print(json.dumps(filter_answers(args.source, args.output, args.max_answer_tokens)))
