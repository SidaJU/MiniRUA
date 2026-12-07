"""Index the separate teacher rollout and student SFT prompts for the same questions."""
from array import array
import argparse
import hashlib
import json
from pathlib import Path
import random

from prepare_vqa_mix import atomic, checkpoint_digest, jsonl, lines, locked


# Use the 27B MMMU decoding settings with a seeded, per-question choice of reasoning effort.
TEACHER_CONFIG = {
    'teacher_prompt_mode': 'qwen3-random-reasoning-effort-v1',
    'teacher_reasoning_efforts': ['low', 'medium', 'xhigh'],
    'teacher_max_length': 139264,
    'teacher_max_new_tokens': 81920,
    'teacher_sampling': dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0),
}
FLASH_BACKEND = 'qwen4_exp_mtp'
# One extra decode slot distinguishes a natural EOS at 4096 from an overlength answer.
FLASH_TEACHER_CONFIG = dict(TEACHER_CONFIG, backend=FLASH_BACKEND, teacher_max_length=65536,
                            teacher_max_new_tokens=4097, max_answer_tokens=4096, draft_tokens=3)


def digest(ids):
    return hashlib.sha256(array('q', ids).tobytes()).hexdigest()


def reasoning_effort(seed, question_id):
    rng = random.Random(f'{seed}/reasoning-effort/{question_id}')
    return rng.choice(TEACHER_CONFIG['teacher_reasoning_efforts'])


def native_prompt(processor, row, seed):
    if row['messages'][-1]['role'] != 'user':
        raise ValueError(f"Expected a final user turn for {row['id']}")
    options = dict(tokenize=False, add_generation_prompt=True)
    effort = reasoning_effort(seed, row['id'])
    teacher = processor.apply_chat_template(row['messages'], **options, reasoning_effort=effort)
    student = processor.apply_chat_template(row['messages'], **options, preserve_thinking=True, enable_thinking=False)
    if not teacher.endswith('<think>\n') or not student.endswith('<think>\n\n</think>\n\n'):
        raise ValueError(f"Unexpected Qwen generation prefix for {row['id']}")
    w, h = row['image_size']
    vision = processor.image_processor
    count = vision.get_number_of_image_patches(h, w) // vision.merge_size**2
    img = processor.image_token_id

    def expanded_ids(text):
        ids = processor.tokenizer.encode(text, add_special_tokens=False)
        if ids.count(img) != 1 or len(row['images']) != 1:
            raise ValueError(f"Expected one image in {row['id']}")
        i = ids.index(img)
        ids[i:i+1] = [img] * count
        return ids

    teacher_ids, student_ids = expanded_ids(teacher), expanded_ids(student)
    return dict(id=row['id'], reasoning_effort=effort, prompt=teacher, prompt_tokens=len(teacher_ids), prompt_sha256=digest(teacher_ids),
                sft_prompt_tokens=len(student_ids), sft_prompt_sha256=digest(student_ids))


def index(root, question_bank, flash_next_model=None):
    root, question_bank = root.resolve(), question_bank.resolve()
    if root == question_bank:
        raise ValueError('Use a separate TEACHER_DATA directory for native-thinking rollouts')
    recipe = dict(json.loads((question_bank/'recipe.json').read_text()), **TEACHER_CONFIG, question_bank=str(question_bank))
    if flash_next_model is not None:
        model = Path(flash_next_model).resolve()
        if json.loads((model/'config.json').read_text())['model_type'] != 'qwen4_exp':
            raise ValueError(f'Expected a Flash-Next teacher at {model}')
        recipe.update(FLASH_TEACHER_CONFIG, model=str(model), checkpoint_config_sha256=checkpoint_digest(model))
    root.mkdir(parents=True, exist_ok=True)
    with locked(root/'.native-index.lock'):
        config = root/'recipe.json'
        if flash_next_model is not None and (root/'source.json').is_file():
            published = json.loads((root/'source.json').read_text())
            identity = ('backend', 'model', 'checkpoint_config_sha256', 'questions_sha256', 'max_answer_tokens')
            if not config.is_file() or any(published.get(k) != recipe[k] for k in identity):
                raise ValueError(f'Existing teacher snapshot at {root} cannot be used as this Flash-Next rollout directory')
        if config.is_file() and json.loads(config.read_text()) != recipe:
            raise ValueError(f'Existing teacher recipe differs. Choose a fresh TEACHER_DATA directory: {root}')
        if not config.exists():
            atomic(config, json.dumps(recipe, indent=2))
        for name in ('images', 'questions'):
            link = root/name
            if not link.exists():
                link.symlink_to(question_bank/name, target_is_directory=True)
            if link.resolve() != (question_bank/name).resolve():
                raise ValueError(f'Unexpected question bank at {link}')
        (root/'parts').mkdir(exist_ok=True)
        dest = root/'native_prompts'
        dest.mkdir(exist_ok=True)
        signature = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
        if (dest/'ready').is_file():
            if (dest/'ready').read_text() != signature:
                raise ValueError('Native prompt index differs from rollout recipe')
            return
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(recipe['model'], local_files_only=True)
        paths = sorted((root/'questions').glob('*.jsonl'))
        for number, path in enumerate(paths, start=1):
            out = dest/path.name
            if out.exists():
                continue
            rows = [native_prompt(processor, q, recipe['seed']) for q in lines(path)]
            if any(r['prompt_tokens'] + recipe['teacher_max_new_tokens'] > recipe['teacher_max_length']
                   or r['sft_prompt_tokens'] + 2 > recipe['max_length'] for r in rows):
                raise ValueError(f'{path}: insufficient context for the teacher or student')
            atomic(out, jsonl(rows))
            if number % 200 == 0:
                print(f'Indexed native prompts: {number}/{len(paths)} parts', flush=True)
        atomic(dest/'ready', signature)
        print(f"Ready for rollout: {recipe['target']} questions in {len(paths)} parts.", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('output', type=Path)
    ap.add_argument('--questions-from', type=Path, required=True)
    ap.add_argument('--flash-next-model', type=Path)
    args = ap.parse_args()
    index(args.output, args.questions_from, args.flash_next_model)
