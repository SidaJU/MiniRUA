"""Prepare the nine-source round-one offline teacher question bank on the shared filesystem."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
from fractions import Fraction
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile

from PIL import Image
from prepare_onevision import normalize
from vqa_grounding import SHORT, UNITS

PRIMARY = ('objects365_qa', 'sherlock', 'spatialsense', 'Super-CLEVR', 'ai2d', 'chartqa')
AUX = ('vsr', 'gqa', 'docvqa_train')
FINE = {'objects365_qa', 'spatialsense', 'vsr'}
PART = 96
DEFAULT_OUTPUT = Path('./work/datasets/vqa-teacher-seed42')
DEFAULT_DATA = Path('./work/datasets/action-sft')
MODEL = Path('Qwen/Qwen3.8-27B')
GRASP = re.compile(r'\b(?:cups?|mugs?|bottles?|bowls?|cans?|plates?|kniv(?:es|e)|knife|forks?|spoons?|scissors|tools?|pens?|pencils?|toys?|books?|boxes|box|bags?|phones?|remotes?|keys?|brush(?:es)?|balls?|apples?|oranges?|bananas?|towels?|kettles?|pans?|pots?|glasses|shoe[s]?|hats?|watches|mouse|keyboards?)\b', re.I)
ATTRIBUTE = re.compile(r'\b(?:left|right|above|below|under(?:neath)?|on top of|behind|beside|next to|between|front of|where|near(?:est)?|closest|farthest|further|foreground|background|surrounding|relative to|located|location|position(?:ed|ing)?|orientation|side of|color(?:ed|s)?|colour(?:ed|s)?|shape(?:d|s)?|materials?|made (?:of|from)|size|height|texture|pattern|holding|wearing)\b', re.I)
CATEGORY = re.compile(r'^Yes, there (?:is|are) (?:one|\d+) (.+?) at the following', re.I)
BOX = re.compile(r'\(\s*\d*\.\d+\s*,')
LOCATE = re.compile(r'coordinat|region|bounding box|locate|localiz|area in', re.I)
BOX_REQUEST = UNITS + ' Return a JSON array with a bbox_2d field for each target.'


@contextmanager
def locked(path):
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def atomic(path, content):
    with NamedTemporaryFile('w', encoding='utf8', dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(content)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def jsonl(rows):
    return ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)


def lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def apportion(weights, total, cap):
    available = {n: min(w, cap[n] if isinstance(cap, dict) else cap) for n, w in weights.items()}
    if sum(available.values()) < total:
        raise ValueError(f'Insufficient unique source rows for {total} samples: {available}')
    quota = {}
    while len(quota) < len(weights):
        names = [n for n in weights if n not in quota]
        remaining = total - sum(quota.values())
        scale = Fraction(remaining, sum(weights[n] for n in names))
        capped = [n for n in names if weights[n] * scale >= available[n]]
        if capped:
            quota.update({n: available[n] for n in capped})
            continue
        ideal = {n: weights[n] * scale for n in names}
        quota.update({n: int(ideal[n]) for n in names})
        for n in sorted(names, key=lambda n: ideal[n] - quota[n], reverse=True)[:total-sum(quota.values())]:
            quota[n] += 1
    return quota


def inventory(fine, one):
    import pyarrow.parquet as pq
    shards = defaultdict(list)
    revisions = {}
    for root, manifests in [(fine, ['download-manifest.json']), (one, ['download-manifest.json', 'manipulation-download-manifest.json'])]:
        files = {}
        for manifest in manifests:
            doc = json.loads((root / manifest).read_text())
            if revisions.setdefault(doc['repo'], doc['revision']) != doc['revision']:
                raise ValueError(f'Conflicting revisions at {root}')
            for record in doc['files']:
                if files.setdefault(record['path'], record) != record:
                    raise ValueError(f'Conflicting manifests for {record["path"]}')
        for name in (*PRIMARY, *AUX):
            if (name in FINE) != (root == fine):
                continue
            records = sorted((p, r) for p, r in files.items() if Path(p).match(f'{name}/train-*.parquet'))
            for idx, (p, r) in enumerate(records):
                path = root / p
                if path.stat().st_size != r['bytes'] or path.stem != f'train-{idx:05d}-of-{len(records):05d}':
                    raise ValueError(f'Incomplete shard set at {path}')
                shards[name].append((path, pq.read_metadata(path).num_rows))
            if not records:
                raise ValueError(f'Missing {name} train shards')
    return shards, revisions


def selection(name, raw):
    if name in FINE:
        pairs = [(p['user'], p['assistant']) for p in raw]
    else:
        turns = [(t.get('role') or t.get('from'), t.get('content') or t.get('value')) for t in raw]
        roles = [('human','user'), ('gpt','assistant')]
        if len(turns) < 2 or len(turns) % 2 or any(r not in roles[i % 2] for i,(r,_) in enumerate(turns)):
            raise ValueError('invalid_dialog')
        pairs = [(turns[i][1], turns[i+1][1]) for i in range(0,len(turns),2)]
    if not pairs or any(not isinstance(q,str) or not q.strip() for q,_ in pairs):
        raise ValueError('empty_question')
    score, idx = 0, len(pairs)-1
    if name == 'objects365_qa':
        # The category answers identify their own category and instance count. The summary
        # answer lists several categories. None of these answers is copied into the prompt.
        ranked = []
        for i, (_, answer) in enumerate(pairs):
            category = CATEGORY.match(answer) if isinstance(answer, str) else None
            if category and BOX.search(answer):
                manipulable = bool(GRASP.search(category[1]))
                multiple = len(BOX.findall(answer)) > 1
                ranked.append((1 + 2 * manipulable + multiple, i))
        if not ranked:
            raise ValueError('no_category_grounding')
        score, idx = max(ranked)
    elif name == 'sherlock':
        ranked = [i for i,(q,a) in enumerate(pairs) if LOCATE.search(q) and isinstance(a,str) and re.search(r'\[\s*\d', a)]
        if ranked:
            score, idx = 1, ranked[-1]
    elif name == 'gqa':
        score = int(bool(ATTRIBUTE.search(pairs[-1][0])))
    start = idx if name == 'objects365_qa' else 0
    history = []
    for i in range(start,idx):
        history.extend([dict(role='user',content=pairs[i][0]),dict(role='assistant',content=pairs[i][1])])
    q = pairs[idx][0]
    if name == 'objects365_qa' or (name == 'sherlock' and score):
        q = SHORT.sub('',q).strip() + '\n' + BOX_REQUEST
    history.append(dict(role='user',content=q))
    return score, idx, history


def get_rows(shards, indices, columns, handle, workers):
    """Read only necessary row groups. Seek image data only after selecting candidates."""
    import pyarrow.parquet as pq
    tasks = []
    offset = 0
    for k,(path,count) in enumerate(shards):
        chosen = indices[bisect_left(indices,offset):bisect_left(indices,offset+count)]
        if chosen:
            tasks.append((k,path,offset,chosen))
        offset += count

    def read(task):
        k,path,base,wanted = task
        parquet = pq.ParquetFile(path, memory_map=True)
        found = []
        for group in range(parquet.num_row_groups):
            end = base + parquet.metadata.row_group(group).num_rows
            if bisect_left(wanted,base) != bisect_left(wanted,end):
                table = parquet.read_row_group(group, columns=columns, use_threads=False)
                selected = wanted[bisect_left(wanted,base):bisect_left(wanted,end)]
                for j,row in zip(selected,table.take([j-base for j in selected]).to_pylist(),strict=True):
                    value = handle(j,k,path,row)
                    if value is not None:
                        found.append(value)
            base = end
        return found
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [item for part in pool.map(read,tasks) for item in part]


def sample_source(root,name,shards,quota,seed,workers):
    size = sum(n for _,n in shards)
    rng = random.Random(f'{seed}/{name}')
    preferred = name in ('objects365_qa','sherlock','gqa')
    initial = min(size, max(quota+256, quota*(5 if name=='objects365_qa' else 2 if preferred else 1)))
    if name == 'gqa':
        initial = size  # Inspect every final GQA turn before filling the attribute/spatial quota.
    candidates = rng.sample(range(size),initial)
    textcol, imgcol = ('texts','images') if name in FINE else ('conversations','image')
    scores = {}
    def score(j,k,path,row):
        try:
            return j, selection(name,row[textcol])[0]
        except ValueError:
            return None
    def rank(candidates):
        if preferred:
            scores.update(get_rows(shards,sorted(candidates),[textcol],score,workers))
            return sorted((i for i in candidates if i in scores),key=scores.get,reverse=True)
        return candidates

    def extract(j,k,path,row):
        data = row[imgcol] if name in FINE else [row[imgcol]]
        if not data or len(data)!=1 or not data[0] or not data[0].get('bytes'):
            return None
        image = data[0]['bytes']
        name_on_disk = f'images/{name}/{k:04d}/{j}.img'
        try:
            priority, turn, history = selection(name,row[textcol])
            # normalize checks the alternating conversation, then we discard its structural sentinel.
            messages, images, _ = normalize(history + [dict(role='assistant',content='_')],name_on_disk)
            if len(images)!=1:
                return None
            with Image.open(BytesIO(image)) as picture:
                w,h = picture.size
                if min(w,h)<1 or max(w,h)/min(w,h)>200:
                    return None
                picture.load()
        except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
            return None
        dest = root / name_on_disk
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(image)
        return dict(id=f'{name}/{path.stem}/{j-sum(n for _,n in shards[:k])}',topic=name,
                    source_turn=turn,priority=priority,messages=messages[:-1],images=images,image_size=[w,h])

    queue = rank(candidates)
    accepted = []
    while len(accepted)<quota:
        needed = quota-len(accepted)
        if not queue:
            unused = sorted(set(range(size)).difference(candidates))
            if not unused:
                raise ValueError(f'{name}: only {len(accepted)} eligible rows for quota {quota}')
            rng.shuffle(unused)
            candidates.extend(unused)
            queue = rank(unused)
        batch,queue = queue[:needed],queue[needed:]
        accepted.extend(get_rows(shards,sorted(batch),[textcol,imgcol],extract,workers))
    print(name, 'ready',len(accepted),'priority',dict(Counter(r['priority'] for r in accepted)),flush=True)
    return accepted


def checkpoint_digest(model):
    stamp = hashlib.sha256()
    for name in ('config.json','generation_config.json','model.safetensors.index.json','chat_template.jinja',
                 'tokenizer.json','tokenizer_config.json','preprocessor_config.json'):
        stamp.update((model/name).read_bytes())
    return stamp.hexdigest()


def prepare(args):
    shards,revisions = inventory(args.fine,args.one)
    weights = {n:sum(k for _,k in shards[n]) for n in (*PRIMARY,*AUX)}
    with (args.data/'train.jsonl').open('rb') as f:
        num_train = sum(1 for row in f if row.strip())
    target = num_train*3
    main = (4*target+2)//5
    quotas = {}
    caps = {name: target // (8 if name in ('objects365_qa', 'sherlock') else 5) for name in weights}
    for group,count in [(PRIMARY,main),(AUX,target-main)]:
        quotas.update(apportion({n:weights[n] for n in group},count,caps))
    recipe = dict(format='qwen-native-last-answer-v1',focus='round1', seed=args.seed, model=str(args.model.resolve()),
                  action_train=num_train,action_data=str(args.data.resolve()), target=target,quotas=quotas,source_caps=caps,
                  source_rows=weights,revisions=revisions,roots=[str(args.fine.resolve()),str(args.one.resolve())],
                  part_size=PART,backend='fast_rua_mtp',draft_tokens=3,max_length=65536)
    recipe['checkpoint_config_sha256'] = checkpoint_digest(args.model)
    print(json.dumps(recipe),flush=True)
    if args.counts: return
    root = args.output
    root.mkdir(parents=True,exist_ok=True)
    with locked(root/'.prepare.lock'):
        config = root/'sampling.json'
        if config.exists() and json.loads(config.read_text())!=recipe:
            raise ValueError(f'Existing sampling configuration differs at {root}')
        atomic(config,json.dumps(recipe,indent=2))
        if (root/'recipe.json').is_file(): return
        banks = root/'subsets'
        banks.mkdir(exist_ok=True)
        rows = []
        for name in (*PRIMARY,*AUX):
            path = banks/f'{name}.jsonl'
            if not path.exists():
                items = sample_source(root,name,shards[name],quotas[name],args.seed,args.workers)
                atomic(path,jsonl(items))
            subset = lines(path)
            if len(subset)!=quotas[name] or any(r['topic']!=name for r in subset):
                raise ValueError(f'Invalid completed subset {path}')
            rows.extend(subset)
        if len({r['id'] for r in rows})!=target:
            raise ValueError('Duplicate source rows in the question bank')
        random.Random(args.seed).shuffle(rows)
        for folder in ('questions','parts'):
            (root/folder).mkdir(exist_ok=True)
        digest = hashlib.sha256()
        for i in range(0,target,PART):
            content = jsonl(rows[i:i+PART])
            atomic(root/'questions'/f'{i//PART:05d}.jsonl',content)
            digest.update(content.encode())
        atomic(root/'recipe.json', json.dumps(dict(recipe,questions_sha256=digest.hexdigest()),indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=DEFAULT_DATA)
    ap.add_argument('--model',type=Path,default=MODEL)
    ap.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    ap.add_argument('--fine',type=Path,default=Path('./data/FineVision'))
    ap.add_argument('--one',type=Path,default=Path('./data/LLaVA-OneVision-1.5-Instruct-Data'))
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--counts',action='store_true')
    prepare(ap.parse_args())
