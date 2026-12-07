"""Qwen-native OneVision conversation encoding and distributed SFT sampling."""
import argparse
import json
import math
from collections import Counter
from itertools import chain
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset, Sampler
from transformers import AutoProcessor

from trainer_utils import assistant_spans


def render(processor, row):
    return processor.apply_chat_template(row['messages'], tokenize=False, enable_thinking=False,
                                         preserve_thinking=True, add_generation_prompt=False)


def target_spans(ids, tokenizer, messages):
    spans = assistant_spans(ids, tokenizer)
    answers = [m for m in messages if m['role'] == 'assistant']
    prefix = tokenizer.encode('<think>\n\n</think>\n\n', add_special_tokens=False)
    if len(spans) != len(answers) or not spans:
        raise ValueError('Assistant turn count mismatch')
    targets = []
    for start, end in spans:
        body = start + len(prefix)
        if ids[start:body].tolist() != prefix or body >= end - 1:
            raise ValueError('Missing empty thinking prefix or empty answer')
        targets.append((body, end))
    return targets


def index_snapshot(root, model, max_length):
    processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    tokenizer = processor.tokenizer
    stats = Counter()
    with (root / 'conversations.jsonl').open('rb') as source, NamedTemporaryFile(
            mode='w', dir=root, delete=False) as output:
        tmp = Path(output.name)
        try:
            while True:
                offset = source.tell()
                line = source.readline()
                if not line:
                    break
                row = json.loads(line)
                ids = tokenizer.encode(render(processor, row), add_special_tokens=False)
                images = len(row['images'])
                if ids.count(processor.image_token_id) != images:
                    raise ValueError(f"Image count mismatch for {row['id']}")
                length = len(ids)
                if images:
                    width, height = row['image_size']
                    try:
                        patches = processor.image_processor.get_number_of_image_patches(height, width)
                    except ValueError:
                        stats['unsupported_image_shape'] += 1
                        continue
                    length += images * (patches // processor.image_processor.merge_size ** 2 - 1)
                if length > max_length:
                    stats['overlength'] += 1
                    continue
                spans = target_spans(torch.tensor(ids), tokenizer, row['messages'])
                output.write(f'{offset} {length}\n')
                stats['indexed'] += 1
                stats['assistant_turns'] += len(spans)
                stats['with_images' if images else 'text_only'] += 1
            if not stats['indexed']:
                raise ValueError('No trainable OneVision rows')
            output.flush()
            tmp.replace(root / 'qwen27b.index')
        finally:
            tmp.unlink(missing_ok=True)
    print(json.dumps(stats), flush=True)


class OneVision(Dataset):
    def __init__(self, root, processor, max_length):
        self.path = root / 'conversations.jsonl'
        self.processor = processor
        self.max_length = max_length
        with (root / 'qwen27b.index').open() as stream:
            entries = (map(int, line.split()) for line in stream)
            self.rows = [(offset, length) for offset, length in entries if length <= max_length]
        if not self.rows:
            raise ValueError(f'Empty OneVision index for max_length={max_length}')

    def __len__(self):
        return len(self.rows)

    def row(self, index):
        with self.path.open('rb') as stream:
            stream.seek(self.rows[index][0])
            return json.loads(stream.readline())

    def __getitem__(self, index):
        row = self.row(index)
        images = []
        for path in row['images']:
            with Image.open(self.path.parent / path) as picture:
                images.append(picture.convert('RGB'))
        batch = dict(self.processor(text=[render(self.processor, row)], images=images or None,
                                    return_tensors='pt', padding=False))
        ids = batch['input_ids'][0]
        if len(ids) != self.rows[index][1]:
            raise ValueError(f"{row['id']}: Qwen-encoded length {len(ids)} differs from indexed length {self.rows[index][1]}")
        labels = torch.full_like(batch['input_ids'], -100)
        for start, end in target_spans(ids, self.processor.tokenizer, row['messages']):
            labels[0, start:end] = ids[start:end]
        batch['labels'] = labels
        return batch


class CotrainSampler(Sampler):
    """One epoch covers all robot-action rows. Consecutive world_size indices form a distributed batch."""
    def __init__(self, action_lengths, general_lengths, world_size, seed, general_pools=None, *, teacher_sample_percent=25):
        self.action = action_lengths
        self.general = general_lengths
        self.pools = general_pools or [range(len(general_lengths))]
        self.world_size = world_size
        self.seed = seed
        self.epoch = 0
        if teacher_sample_percent not in (25, 50):
            raise ValueError('teacher_sample_percent must be 25 or 50')
        # Each sampling unit contains whole distributed batches and an exact source ratio.
        denominator = 100 // teacher_sample_percent
        self.unit = math.lcm(denominator, world_size)
        self.per_general = self.unit // denominator
        self.per_action = self.unit - self.per_general
        self.units = math.ceil(len(self.action) / self.per_action)
        self.general_count = self.units * self.per_general

    def __len__(self):
        return self.unit * self.units

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        action = list(range(len(self.action)))
        rng.shuffle(action)
        action += [action[i % len(self.action)] for i in range(self.units * self.per_action - len(action))]
        # Rotate through shuffled general-data permutations without replacement until exhausted.
        general = []
        begin = self.epoch * self.general_count
        pool_count = len(self.pools)
        for number, indices in enumerate(self.pools):
            # Deal draws round-robin across task pools, continuing where the last epoch ended.
            start = (begin + pool_count - 1 - number) // pool_count
            stop = (begin + self.general_count + pool_count - 1 - number) // pool_count
            while start < stop:
                cycle, offset = divmod(start, len(indices))
                perm = list(indices)
                random.Random(self.seed + 1000003 * (cycle * pool_count + number)).shuffle(perm)
                drawn = perm[offset:offset + stop - start]
                general.extend(drawn)
                start += len(drawn)
        rng.shuffle(general)
        groups = []
        per_general = self.per_general
        per_action = self.per_action
        for i in range(0, self.units, 20):
            end = min(i + 20, self.units)
            zs = sorted(action[i*per_action:end*per_action], key=self.action.__getitem__)
            gs = sorted(general[i*per_general:end*per_general], key=self.general.__getitem__)
            for j in range(end-i):
                group = zs[j*per_action:(j+1)*per_action]
                group.extend(len(self.action) + k for k in gs[j*per_general:(j+1)*per_general])
                z_chunk, g_chunk = group[:per_action], group[per_action:]
                micro_steps = self.unit // self.world_size
                unit = []
                for step in range(micro_steps):
                    g0, g1 = step * per_general // micro_steps, (step + 1) * per_general // micro_steps
                    micro = z_chunk[step*self.world_size-g0:(step+1)*self.world_size-g1] + g_chunk[g0:g1]
                    rng.shuffle(micro)
                    unit.extend(micro)
                groups.append(unit)
        rng.shuffle(groups)
        return chain.from_iterable(groups)


class CotrainDataset(ConcatDataset):
    def __init__(self, datasets, *, teacher_sample_percent=25):
        super().__init__(datasets)
        self.teacher_sample_percent = teacher_sample_percent

    def __getitem__(self, index):
        item = dict(super().__getitem__(index))
        if index < 0:
            index += len(self)
        # Metadata for separate token normalization; never forwarded to the model.
        item['loss_source'] = int(index >= self.cumulative_sizes[0])
        return item

    def sampler(self, world_size, seed):
        action, general = self.datasets
        return CotrainSampler(action.grouping_lengths, [length for _, length in general.rows], world_size, seed,
                              getattr(general, 'sampling_pools', None), teacher_sample_percent=self.teacher_sample_percent)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', required=True, type=Path)
    parser.add_argument('--model', default='Qwen/Qwen3.8-27B')
    parser.add_argument('--max-length', type=int, default=65536)
    args = parser.parse_args()
    index_snapshot(args.index, args.model, args.max_length)
