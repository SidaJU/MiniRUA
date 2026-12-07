"""Offline Fast-RUA MTP generation, restartable by question part."""
import argparse
import asyncio
from collections import Counter
from contextlib import asynccontextmanager
import fcntl
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from prepare_vqa_mix import atomic, checkpoint_digest, jsonl, lines, locked
from vqa_native_index import FLASH_BACKEND, FLASH_TEACHER_CONFIG, TEACHER_CONFIG, digest, reasoning_effort


MAX_IN_FLIGHT = 32
THINKING_SUPERVISION = 'full-thinking-v1'
FLASH_EXCLUSIONS = {'teacher_answer_too_long', 'invalid_thinking_boundary', 'empty_final_answer'}


async def engine(model, recipe):
    from vllm import AsyncEngineArgs, AsyncLLMEngine
    from fast_rua.models.kernels import RolloutKernels
    from fast_rua.rollout.vllm_patches import Fp32Modules

    weights = json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    if recipe.get('backend') == FLASH_BACKEND:
        if not {'mtp.fc_embedding.weight', 'mtp.fc_hidden.weight'} <= weights.keys():
            raise ValueError(f'Missing Flash-Next MTP weights at {model}')
        Fp32Modules.export(['A_log'])
        args = AsyncEngineArgs(
            model=str(model), dtype='bfloat16', load_format='auto', tensor_parallel_size=8,
            distributed_executor_backend='mp', max_model_len=recipe['teacher_max_length'],
            max_num_seqs=MAX_IN_FLIGHT, max_num_batched_tokens=8192, gpu_memory_utilization=.80,
            enforce_eager=True, async_scheduling=False, enable_extensible_kv_cache=False,
            prefix_cache_retention_interval=None, numa_bind=False, safetensors_load_strategy='prefetch',
            mm_device_do_normalize=False, mm_encoder_attn_backend='TORCH_SDPA',
            limit_mm_per_prompt={'image':1, 'video':0}, disable_log_stats=False,
            worker_extension_cls='fast_rua.rollout.worker_extension.PearVLLMWorkerExtension',
            speculative_config=dict(method='mtp', model=str(model), num_speculative_tokens=recipe['draft_tokens']))
        llm = AsyncLLMEngine.from_engine_args(args)
        try:
            spec = llm.vllm_config.speculative_config
            if spec is None or spec.method != 'mtp' or spec.num_speculative_tokens != recipe['draft_tokens']:
                raise RuntimeError(f'Expected native Flash-Next MTP3, got {spec}')
            await llm.collective_rpc('check_fp32_modules', args=(['A_log'],))
        except BaseException:
            llm.shutdown()
            raise
        print(f'Async Flash-Next native MTP enabled: TP=8, draft_tokens=3, model={model}', flush=True)
        return llm
    if not any(k.startswith('mtp.layers.0.') for k in weights) or 'mtp.fc.weight' not in weights:
        raise ValueError(f'The teacher checkpoint lacks native MTP parameters: {model}')
    Fp32Modules.export(['visual','A_log'])
    kernels = RolloutKernels.export('fast_rua.models.qwen3_5.rollout.rollout_kernels.Qwen3_5RolloutKernels')
    compilation = {}
    sequences, token_budget = MAX_IN_FLIGHT, 2048
    kernels.configure_server(compilation,sequences,token_budget)
    kernels.register()
    args = AsyncEngineArgs(model=str(model), dtype='bfloat16', load_format='auto', tensor_parallel_size=2,
              distributed_executor_backend='mp', max_model_len=recipe['teacher_max_length'],
              max_num_seqs=sequences, max_num_batched_tokens=token_budget, gpu_memory_utilization=.85,
              enable_prefix_caching=True, enable_chunked_prefill=True, mamba_cache_mode='align',
              mm_encoder_attn_backend='TORCH_SDPA', hf_overrides={'head_dtype':'float32'},
              limit_mm_per_prompt={'image':1,'video':0}, compilation_config=compilation,
              logprobs_mode='processed_logprobs', max_logprobs=32, disable_log_stats=False,
              worker_extension_cls='fast_rua.rollout.worker_extension.PearVLLMWorkerExtension',
              speculative_config=dict(method='fast_rua_mtp', num_speculative_tokens=recipe['draft_tokens'],
                                      model=str(model), draft_load_config={'load_format':'auto'}))
    llm = AsyncLLMEngine.from_engine_args(args)
    try:
        active = llm.vllm_config.speculative_config
        if active is None or (active.custom_method or active.method) != 'fast_rua_mtp' or active.num_speculative_tokens != 3:
            raise RuntimeError(f'Expected Fast-RUA MTP with three draft tokens in the running engine, got {active}')
        await llm.collective_rpc('check_kernels')
    except BaseException:
        llm.shutdown()
        raise
    print(f'Async Fast-RUA MTP enabled: TP=2, draft_tokens=3, max_in_flight={sequences}.', flush=True)
    return llm


def completed(native, response, gen, tokenizer):
    ids = list(response.outputs[0].token_ids)
    part = response.outputs[0]
    if len(response.prompt_token_ids) != native['prompt_tokens'] or digest(response.prompt_token_ids) != native['prompt_sha256']:
        raise ValueError(f"vLLM and the indexed teacher prompt have different image/text tokens in {native['id']}")
    if part.finish_reason != 'stop' or not ids or ids[-1] not in gen['eos_token_id']:
        return {'finish':part.finish_reason or 'no_eos'}
    close = tokenizer.convert_tokens_to_ids('</think>')
    if ids.count(close) != 1 or tokenizer.convert_tokens_to_ids('<think>') in ids:
        return {'finish': 'invalid_thinking_boundary'}
    boundary = ids.index(close)
    start = boundary + 1
    # The student prompt already supplies the template's blank line after </think>.
    # Remove only whole separator tokens, keeping the original final-answer token IDs.
    for separator in ('\n\n', '\n'):
        sep_ids = tokenizer.encode(separator, add_special_tokens=False)
        if ids[start:start+len(sep_ids)] == sep_ids:
            start += len(sep_ids)
            if separator == '\n' and ids[start:start+len(sep_ids)] == sep_ids:
                start += len(sep_ids)
            break
    decode_options = dict(skip_special_tokens=False, clean_up_tokenization_spaces=False)
    final_ids = ids[start:]
    answer = tokenizer.decode(final_ids[:-1], **decode_options)
    if not answer.strip():
        return {'finish': 'empty_final_answer'}
    return dict(finish='eos', teacher_ids=final_ids, answer=answer, reasoning_effort=native['reasoning_effort'],
                generation_ids=ids, final_start=start, reasoning_content=tokenizer.decode(ids[:boundary], **decode_options),
                prompt_tokens=native['prompt_tokens'], prompt_sha256=native['prompt_sha256'],
                sft_prompt_tokens=native['sft_prompt_tokens'], sft_prompt_sha256=native['sft_prompt_sha256'])


def load_image(path):
    with Image.open(path) as image:
        return image.convert('RGB')


def recover_progress(journal):
    """A worker killed mid-append can leave one unterminated JSON line."""
    progress = {}
    journal.seek(0)
    while True:
        start = journal.tell()
        line = journal.readline()
        if not line:
            break
        if not line.endswith(b'\n'):
            journal.truncate(start)
            break
        record = json.loads(line)
        progress[record['id']] = record
    return progress


async def answer_question(llm, root, row, native, recipe, gen, progress, journal, slots):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    key = row['id']
    try:
        image = await asyncio.to_thread(load_image, root / row['images'][0])
        prompt = dict(prompt=native['prompt'], multi_modal_data={'image': image})
        first = progress.get(key, {}).get('attempt', 0)
        for attempt in range(first, first + 3):
            seed = int.from_bytes(hashlib.sha256(f"{recipe['seed']}/{key}/{attempt}".encode()).digest()[:4], 'big')
            params = SamplingParams(**recipe['teacher_sampling'], seed=seed, max_tokens=recipe['teacher_max_new_tokens'],
                                    stop_token_ids=gen['eos_token_id'], output_kind=RequestOutputKind.FINAL_ONLY)
            final = None
            async for response in llm.generate(prompt, params, request_id=f'{key}/{attempt}'):
                if response.finished:
                    final = response
            if final is None:
                raise RuntimeError(f'Teacher request ended without a final output for {key}')
            result = completed(native, final, gen, llm.get_tokenizer())
            if recipe.get('backend') == FLASH_BACKEND and (final.outputs[0].finish_reason == 'length'
                    or len(final.outputs[0].token_ids) > recipe['max_answer_tokens']):
                result = {'finish': 'teacher_answer_too_long'}
            if result['finish'] == 'eos' and result['sft_prompt_tokens'] + len(result['teacher_ids']) > recipe['max_length']:
                result = {'finish': 'final_answer_exceeds_student_context'}
            record = dict(result, id=key, attempt=attempt + 1)
            # One event loop owns this part. Append and flush before releasing the slot or retrying.
            journal.write(jsonl([record]).encode())
            journal.flush()
            progress[key] = record
            if record['finish'] in ('eos', 'teacher_answer_too_long'):
                break
    finally:
        slots.release()


@asynccontextmanager
async def part_lock(path):
    # Another launch may be finishing this part. Keep serving our in-flight requests while waiting.
    with path.open('a') as stream:
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(1)
        yield


async def generate_part(llm, root, path, recipe, gen, slots, submitted):
    out = root / 'parts' / path.name
    partial = out.with_suffix('.partial')
    async with part_lock(out.with_suffix('.lock')):
        if out.exists():
            submitted.set()
            return True
        rows = lines(path)
        native = lines(root / 'native_prompts' / path.name)
        if [r['id'] for r in native] != [r['id'] for r in rows]:
            raise ValueError(f'Native question index mismatch at {path}')
        with partial.open('a+b') as journal:
            progress = recover_progress(journal)
            async with asyncio.TaskGroup() as group:
                for row, prompt in zip(rows, native, strict=True):
                    if progress.get(row['id'], {}).get('finish') in ('eos', 'teacher_answer_too_long'):
                        continue
                    await slots.acquire()
                    group.create_task(answer_question(llm, root, row, prompt, recipe, gen, progress, journal, slots))
                # The next part can fill free slots while long answers in this one are still decoding.
                submitted.set()
        results = [progress[r['id']] for r in rows]
        counts = Counter(r['finish'] for r in results)
        print(f'{path.name}: {dict(counts)}', flush=True)
        allowed = {'eos'} | (FLASH_EXCLUSIONS if recipe.get('backend') == FLASH_BACKEND else set())
        if set(counts) - allowed:
            print(f'Unfinished answers retained in {partial}', flush=True)
            return False
        atomic(out, jsonl(results))
        partial.unlink()
        return True


async def worker(root, replica, replicas):
    from vllm.v1.metrics.reader import get_metrics_snapshot

    recipe = json.loads((root/'recipe.json').read_text())
    config = FLASH_TEACHER_CONFIG if recipe.get('backend') == FLASH_BACKEND else TEACHER_CONFIG
    if any(recipe.get(k) != v for k,v in config.items()):
        raise ValueError('Rollout requires the native-thinking index. Run the current launcher with --prepare-only.')
    model = Path(recipe['model'])
    paths = [p for p in sorted((root/'questions').glob('*.jsonl')) if int(p.stem)%replicas==replica]
    remaining = [p for p in paths if not (root/'parts'/p.name).exists()]
    if not remaining:
        return
    print(f'Replica {replica}/{replicas}: loading {model} with Fast-RUA MTP; {len(remaining)} parts pending.', flush=True)
    gen = json.loads((model/'generation_config.json').read_text())
    llm = await engine(model, recipe)
    try:
        slots = asyncio.Semaphore(MAX_IN_FLIGHT)
        parts = {}
        async with asyncio.TaskGroup() as group:
            for path in remaining:
                submitted = asyncio.Event()
                parts[path] = group.create_task(generate_part(llm, root, path, recipe, gen, slots, submitted))
                await submitted.wait()
        failures = [path.name for path, task in parts.items() if not task.result()]
        metrics = {m.name:m.value for m in get_metrics_snapshot() if m.name in
                   ('vllm:spec_decode_num_drafts','vllm:spec_decode_num_draft_tokens','vllm:spec_decode_num_accepted_tokens')}
        print(f'replica {replica} MTP {metrics}', flush=True)
        if failures:
            raise RuntimeError(f'Incomplete parts on replica {replica}: {failures}. Relaunch to retry pending answers.')
    finally:
        llm.shutdown()


def publication_answers(root, filename, questions, drop_incomplete):
    path = root/'parts'/filename
    if path.exists() or not drop_incomplete:
        return lines(path)
    progress = {}
    expected = {q['id'] for q in questions}
    # Do not publish a snapshot while a worker is still writing this part.
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        partial = path.with_suffix('.partial')
        if partial.exists():
            with partial.open('rb') as stream:
                for line in stream:
                    if not line.endswith(b'\n'):
                        break  # A killed worker may leave one incomplete trailing record.
                    record = json.loads(line)
                    if record['id'] not in expected:
                        raise ValueError(f'Unexpected question in {partial}: {record["id"]}')
                    progress[record['id']] = record
    return [progress.get(q['id']) for q in questions]


def publish(root, drop_incomplete=False):
    with locked(root/'.publish.lock'):
        recipe = json.loads((root/'recipe.json').read_text())
        flash_next = recipe.get('backend') == FLASH_BACKEND
        if flash_next and drop_incomplete:
            raise ValueError('Flash-Next publication requires a finished result for every question')
        if ((root/'source.json').exists()
                and json.loads((root/'source.json').read_text()).get('teacher_supervision') == THINKING_SUPERVISION):
            check(root,Path(recipe['model']),Path(recipe['action_data']))
            return
        eos = json.loads((Path(recipe['model'])/'generation_config.json').read_text())['eos_token_id']
        counts = Counter()
        efforts = Counter()
        seen = set()
        question_ids = set()
        excluded = []
        bank_digest = hashlib.sha256()
        with TemporaryDirectory(dir=root) as tmp:
            temp = Path(tmp)
            with (temp/'answers.jsonl').open('wb') as data, (temp/'answers.index').open('w') as index:
                for i in range(math.ceil(recipe['target']/recipe['part_size'])):
                    filename = f'{i:05d}.jsonl'
                    raw = (root/'questions'/filename).read_bytes()
                    bank_digest.update(raw)
                    questions = [json.loads(line) for line in raw.splitlines()]
                    answers = publication_answers(root,filename,questions,drop_incomplete)
                    prompts = lines(root/'native_prompts'/filename)
                    for q,a,p in zip(questions,answers,prompts,strict=True):
                        if q['id'] != p['id'] or q['id'] in question_ids:
                            raise ValueError(f'Invalid question index {q["id"]}')
                        question_ids.add(q['id'])
                        if ((drop_incomplete and (a is None or a.get('finish') != 'eos'))
                                or (flash_next and a['finish'] in FLASH_EXCLUSIONS)):
                            if a is not None and a['id'] != q['id']:
                                raise ValueError(f'Invalid teacher record {q["id"]}')
                            excluded.append(dict(id=q['id'],topic=q['topic'],
                                reason=a.get('finish','unknown') if a else 'not_completed',
                                attempt=a.get('attempt',0) if a else 0))
                            continue
                        tokens = a['teacher_ids']
                        if (q['id']!=a['id'] or q['id']!=p['id'] or q['id'] in seen or q['messages'][-1]['role']!='user'
                                or a['finish']!='eos' or not a['answer'].strip() or len(tokens)<2 or tokens[-1] not in eos
                                or a['prompt_sha256']!=p['prompt_sha256'] or a['prompt_tokens']!=p['prompt_tokens']
                                or a['reasoning_effort'] != p['reasoning_effort']
                                or p['reasoning_effort'] != reasoning_effort(recipe['seed'], q['id'])
                                or a['sft_prompt_sha256']!=p['sft_prompt_sha256']
                                or a['sft_prompt_tokens']!=p['sft_prompt_tokens']
                                or not 0 < a['final_start'] < len(a['generation_ids'])
                                or a['generation_ids'][a['final_start']:] != tokens):
                            raise ValueError(f'Invalid teacher record {q["id"]}')
                        # Keep the exact rollout continuation, including reasoning and its closing boundary.
                        tokens = a['generation_ids']
                        if flash_next and len(tokens) > recipe['max_answer_tokens']:
                            raise ValueError(f"Overlength Flash-Next answer {q['id']}")
                        length = p['prompt_tokens']+len(tokens)
                        if length>recipe['teacher_max_length']:
                            raise ValueError(f'{q["id"]} exceeds student context')
                        seen.add(q['id'])
                        counts[q['topic']]+=1
                        efforts[a['reasoning_effort']] += 1
                        index.write(f"{data.tell()} {length} {q['topic']}\n")
                        q['messages'].append(dict(role='assistant',content=a['answer'],reasoning_content=a['reasoning_content']))
                        q.update(teacher_ids=tokens,prompt_sha256=p['prompt_sha256'],reasoning_effort=a['reasoning_effort'])
                        data.write(jsonl([q]).encode())
            excluded_topics = Counter(q['topic'] for q in excluded)
            if (counts+excluded_topics!=recipe['quotas'] or len(question_ids)!=recipe['target']
                    or len(seen)+len(excluded)!=recipe['target'] or not seen
                    or bank_digest.hexdigest()!=recipe['questions_sha256']):
                raise ValueError(f'Question bank or answer quotas differ: {counts}')
            exclusions = jsonl(excluded)
            atomic(temp/'excluded.jsonl',exclusions)
            for filename in ('answers.jsonl','answers.index','excluded.jsonl'):
                (temp/filename).replace(root/filename)
            atomic(root/'source.json',json.dumps(dict(recipe,trainable=len(seen),topics=counts,reasoning_effort_counts=efforts,
                    teacher_supervision=THINKING_SUPERVISION,max_length=recipe['teacher_max_length'],
                    publication_policy='successful-only-v1' if drop_incomplete or flash_next else 'complete-v1',
                    excluded_count=len(excluded),excluded_topics=excluded_topics,
                    excluded_reasons=Counter(q['reason'] for q in excluded),
                    excluded_sha256=hashlib.sha256(exclusions.encode()).hexdigest()),indent=2))
        print(f'Published {len(seen)} teacher answers to {root}; excluded {len(excluded)} unfinished answers.',flush=True)


def check(root,model,data=None,*,expected_backend=None):
    meta = json.loads((root/'source.json').read_text())
    if expected_backend is not None and meta.get('backend') != expected_backend:
        raise ValueError(f"Expected teacher backend {expected_backend}; found {meta.get('backend')} at {root}")
    recipe = json.loads((root/'recipe.json').read_text())
    excluded = []
    if meta.get('excluded_count',0):
        raw = (root/'excluded.jsonl').read_bytes()
        excluded = [json.loads(line) for line in raw.splitlines()]
        if (meta.get('publication_policy') != 'successful-only-v1'
                or hashlib.sha256(raw).hexdigest()!=meta.get('excluded_sha256')
                or len(excluded)!=meta['excluded_count'] or len({q['id'] for q in excluded})!=len(excluded)
                or Counter(q['topic'] for q in excluded)!=meta['excluded_topics']
                or Counter(q['reason'] for q in excluded)!=meta['excluded_reasons']):
            raise ValueError(f'Invalid excluded-answer manifest: {root}')
    flash_next = recipe.get('backend') == FLASH_BACKEND
    config = FLASH_TEACHER_CONFIG if flash_next else TEACHER_CONFIG
    if (any(meta.get(k) != v or recipe.get(k) != v for k, v in config.items())
            or meta.get('teacher_supervision') != THINKING_SUPERVISION or meta['max_length'] != recipe['teacher_max_length']
            or meta.get('focus') != 'round1' or meta.get('backend') != recipe.get('backend')
            or meta.get('backend') not in ('fast_rua_mtp', FLASH_BACKEND)
            or (flash_next and (meta['checkpoint_config_sha256'] != checkpoint_digest(model)
                                or recipe['checkpoint_config_sha256'] != meta['checkpoint_config_sha256']))
            or Counter(meta['topics'])+Counter(q['topic'] for q in excluded)!=recipe['quotas']
            or meta['questions_sha256']!=recipe['questions_sha256']
            or meta['trainable']<=0 or meta['trainable']+len(excluded)!=recipe['target']
            or sum(meta['topics'].values())!=meta['trainable']
            or sum(meta['reasoning_effort_counts'].values())!=meta['trainable']
            or recipe['target']!=3*meta['action_train']
            or str(model.resolve())!=meta['model'] or recipe['model']!=meta['model']
            or (data is not None and str(data.resolve())!=meta['action_data'])
            or not all((root/n).stat().st_size for n in ('answers.jsonl','answers.index'))):
        raise ValueError(f'SFT requires the completed round-one teacher bank for this checkpoint and action split: {root}')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['worker','publish','check'])
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--model',type=Path)
    ap.add_argument('--data',type=Path)
    ap.add_argument('--replica',type=int)
    ap.add_argument('--replicas',type=int)
    ap.add_argument('--drop-incomplete',action='store_true',help='Publish successful answers and record exclusions; use only after stopping rollout')
    args=ap.parse_args()
    if args.drop_incomplete and args.mode!='publish': ap.error('--drop-incomplete is only valid with publish')
    if args.mode=='worker': asyncio.run(worker(args.output,args.replica,args.replicas))
    elif args.mode=='check': check(args.output,args.model,args.data)
    else: publish(args.output,drop_incomplete=args.drop_incomplete)
