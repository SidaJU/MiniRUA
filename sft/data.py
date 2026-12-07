"""One deployment prompt and one target per robot-use decision, with lazy image loading."""
import json
import random
from functools import cached_property
from itertools import chain
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler


class RandomLengthGroupSampler(Sampler):
    """Emit one shared order. Accelerate distributes each group across the ranks."""
    def __init__(self, lengths, group_size, seed):
        self.lengths = lengths
        self.group_size = group_size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        count = len(self.lengths)
        return count + (-count % self.group_size)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        order = list(range(len(self.lengths)))
        rng.shuffle(order)
        # Pad before grouping so the last distributed step is also length-matched.
        count = len(order)
        order.extend(order[i % count] for i in range(len(self) - count))
        window_size = 20 * self.group_size
        groups = []
        for start in range(0, len(order), window_size):
            window = sorted(order[start:start + window_size], key=self.lengths.__getitem__)
            for offset in range(0, len(window), self.group_size):
                group = window[offset:offset + self.group_size]
                rng.shuffle(group)
                groups.append(group)
        rng.shuffle(groups)
        return chain.from_iterable(groups)


class Decisions(Dataset):
    def __init__(self, path, processor, max_length=65536, *, length_index=None):
        self.path = Path(path)
        self.length_index = Path(length_index) if length_index is not None else None
        self.processor = processor
        self.max_length = max_length
        self.offsets = []
        with self.path.open('rb') as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(offset)
        if not self.offsets:
            raise ValueError(f'Empty dataset: {path}')

    def __len__(self):
        return len(self.offsets)

    def row(self, index):
        with self.path.open('rb') as stream:
            stream.seek(self.offsets[index])
            return json.loads(stream.readline())

    @cached_property
    def grouping_lengths(self):
        if self.length_index is not None:
            audit = self.length_index
        else:
            default_idx = self.path.with_name(f'{self.path.stem}.index.jsonl')
            audit = default_idx if default_idx.is_file() else self.path.with_name(f'{self.path.stem}_encoding_audit_27b.jsonl')
        if not audit.is_file():
            if self.length_index is not None:
                raise FileNotFoundError(audit)
            return [self[i]['input_ids'].numel() for i in range(len(self))]
        with audit.open() as stream:
            by_id = {row['id']: row['total_tokens'] for row in map(json.loads, filter(str.strip, stream))}
        with self.path.open('rb') as stream:
            ids = [json.loads(line)['id'] for line in stream if line.strip()]
            if self.length_index is not None and set(ids) != set(by_id):
                raise ValueError(f'Length index IDs do not match {self.path}: {audit}')
            return [by_id[key] if key in by_id else self[i]['input_ids'].numel()
                    for i, key in enumerate(ids)]

    def __getitem__(self, index):
        row = self.row(index)
        messages = row['messages']
        if messages[-1]['role'] != 'assistant' or messages[-1].get('reasoning_content'):
            raise ValueError(f"{row['id']}: expected a final assistant decision without reasoning")
        options = dict(tools=row['tools'], enable_thinking=False, tokenize=False)
        prompt = self.processor.apply_chat_template(messages[:-1], add_generation_prompt=True, **options)
        full = self.processor.apply_chat_template(messages, add_generation_prompt=False, **options)
        if not prompt.endswith('<think>\n\n</think>\n\n') or not full.startswith(prompt):
            raise ValueError(f"{row['id']}: training and non-thinking inference prefixes differ")
        tokenizer = self.processor.tokenizer
        answer, end, trailing = full[len(prompt):].rpartition('<|im_end|>')
        if not answer or not end or trailing.strip() or '<think>' in answer or '</think>' in answer:
            raise ValueError(f"{row['id']}: malformed target")
        image_paths = [p['image'] for m in messages if isinstance(m['content'], list)
                       for p in m['content'] if p.get('type') == 'image']
        if image_paths != row['images']:
            raise ValueError(f"{row['id']}: image order differs from conversation")
        images = []
        for path in image_paths:
            with Image.open(self.path.parent / path) as image:
                images.append(image.convert('RGB'))
        batch = dict(self.processor(text=[full], images=images or None, return_tensors='pt', padding=False))
        ids = batch['input_ids'][0]
        if len(ids) > self.max_length:
            raise ValueError(f"{row['id']}: {len(ids)} tokens exceed {self.max_length}")
        # Check both sides of the BPE boundary against the actual image-expanded sequence.
        tail = tokenizer.encode('</think>\n\n', add_special_tokens=False)
        target = tokenizer.encode(answer + end, add_special_tokens=False)
        rest = tokenizer.encode(trailing, add_special_tokens=False)
        start = len(ids) - len(rest) - len(target)
        if ids[start-len(tail):].tolist() != tail + target + rest:
            raise ValueError(f"{row['id']}: tokenizer merged across the supervision boundary")
        labels = torch.full_like(batch['input_ids'], -100)
        labels[0, start:start + len(target)] = ids[start:start + len(target)]
        batch['labels'] = labels
        return batch
