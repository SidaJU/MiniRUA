"""Native last-turn Qwen prompts and fixed teacher-token SFT samples."""
import hashlib
import json
from pathlib import Path
import re

from PIL import Image
import torch
from torch.utils.data import Dataset

PROMPTS = 'native-last-prompts.jsonl'
THINKING_SUPERVISION = 'full-thinking-v1'
VISUAL_TASKS = {'alfworld', 'vg', 'sherlock', 'vsr', 'gqa', 'aokvqa', 'visual7w',
                'svit-part-06-of-10', 'svit-part-09-of-10', 'CLEVR', 'Super-CLEVR'}
OPERATION = re.compile(
    r'\b(?:grasp\w*|grab\w*|pick(?:ing|ed)? up|put(?:ting)?|plac(?:e|ing|ed)|lift\w*|'
    r'hold(?:s|ing)?|held|push\w*|pull\w*|pour\w*|stack\w*|insert\w*|remov(?:e|ing|ed)|'
    r'open(?:ing|ed)?|clos(?:e|ed|ing)|turn(?:ed|ing)? (?:on|off)|switch(?:ed|ing)? (?:on|off)|'
    r'attach\w*|detach\w*|grip\w*|handl(?:e|ing)|tool(?:s)?|utensils?|'
    r'used (?:for|to)|use .* to|what .* doing|interact(?:ing|ion)? with)\b', re.I)
SPATIAL = re.compile(
    r'\b(?:where|left|right|above|below|under(?:neath)?|behind|beside|between|inside|outside|'
    r'in front of|on top of|next to|closest|nearest|farthest|position|location|locate|'
    r'bounding box|region|coordinates?|spatial)\b|\[\s*\d*\.\d+\s*,', re.I)


def topic(row):
    subset = row['id'].split('/', 1)[0]
    if not row['images'] or subset not in VISUAL_TASKS:
        return None
    content = row['messages'][-1]['content']
    question = content if isinstance(content, str) else ' '.join(p['text'] for p in content if p['type'] == 'text')
    if subset == 'alfworld' or OPERATION.search(question):
        return 'operation'
    if subset == 'vsr' or SPATIAL.search(question):
        return 'spatial'
    return None


def encode_prompt(processor, root, row, *, thinking=False):
    if row['messages'][-1]['role'] != 'user':
        raise ValueError(f"{row['id']}: final generation prompt must end with a user turn")
    if thinking:
        effort = row.get('reasoning_effort')
        if effort not in ('low', 'medium', 'xhigh'):
            raise ValueError(f"Missing or invalid teacher reasoning effort in {row['id']}")
        # Match the rollout template options, including history rendering.
        options = dict(reasoning_effort=effort)
    else:
        options = dict(preserve_thinking=True, enable_thinking=False)
    prompt = processor.apply_chat_template(row['messages'], tokenize=False, add_generation_prompt=True, **options)
    prefix = '<think>\n' if thinking else '<think>\n\n</think>\n\n'
    if not prompt.endswith(prefix):
        raise ValueError('Unexpected Qwen generation prefix')
    images = []
    for name in row['images']:
        with Image.open(root / name) as source:
            images.append(source.convert('RGB'))
    return dict(processor(text=[prompt], images=images or None, return_tensors='pt', padding=False))


def prompt_digest(encoded):
    return hashlib.sha256(encoded['input_ids'].contiguous().numpy().tobytes()).hexdigest()


def with_teacher_labels(encoded, answer):
    tokens = torch.tensor([answer], dtype=encoded['input_ids'].dtype)
    if not tokens.numel():
        raise ValueError('Empty teacher continuation')
    labels = torch.full_like(encoded['input_ids'], -100)
    encoded['labels'] = torch.cat((labels, tokens), dim=1)
    encoded['input_ids'] = torch.cat((encoded['input_ids'], tokens), dim=1)
    for key, value in [('attention_mask', 1), ('mm_token_type_ids', 0)]:
        if key in encoded:
            extension = encoded[key].new_full(tokens.shape, value)
            encoded[key] = torch.cat((encoded[key], extension), dim=1)
    return encoded



class TeacherAnswers(Dataset):
    def __init__(self, root, processor, max_length):
        root = Path(root)
        self.path = root / 'answers.jsonl'
        self.processor = processor
        meta = json.loads((root / 'source.json').read_text())
        if meta.get('format') != 'qwen-native-last-answer-v1':
            raise ValueError(f'Expected a published native teacher dataset at {root}')
        self.thinking = meta.get('teacher_supervision') == THINKING_SUPERVISION
        if meta.get('focus') == 'round1' and not self.thinking:
            raise ValueError('Round-one SFT requires full-thinking teacher answers. Run vqa_rollout.py publish first.')
        self.rows = []
        pools = {}
        with (root / 'answers.index').open() as data:
            for line in data:
                offset, length, kind = line.split()
                if int(length) <= max_length:
                    pools.setdefault(kind, []).append(len(self.rows))
                    self.rows.append((int(offset), int(length)))
        if meta.get('focus') == 'round1' and len(self.rows) != meta['trainable']:
            raise ValueError(f'Round-one SFT requires all {meta["trainable"]} teacher answers. Check max_length and the index.')
        if not self.rows:
            raise ValueError('No teacher answers within the configured context length')
        self.sampling_pools = list(pools.values()) if meta['focus'] == 'manipulation' else None

    def __len__(self):
        return len(self.rows)

    def row(self, index):
        with self.path.open('rb') as stream:
            stream.seek(self.rows[index][0])
            return json.loads(stream.readline())

    def __getitem__(self, index):
        row = self.row(index)
        if row['messages'][-1]['role'] != 'assistant':
            raise ValueError(f"Missing teacher answer in {row['id']}")
        prompt = dict(row, messages=row['messages'][:-1])
        encoded = encode_prompt(self.processor, self.path.parent, prompt, thinking=self.thinking)
        if prompt_digest(encoded) != row['prompt_sha256']:
            raise ValueError(f"Teacher/student prompt mismatch in {row['id']}")
        result = with_teacher_labels(encoded, row['teacher_ids'])
        if result['input_ids'].shape[1] != self.rows[index][1]:
            raise ValueError(f"Teacher/student length mismatch in {row['id']}")
        return result
