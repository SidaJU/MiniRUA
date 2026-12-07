"""Convert normalized source boxes in the four audited OneVision subsets."""
import json
import re
from decimal import Decimal, ROUND_HALF_UP

SOURCES = {'vg', 'sherlock', 'svit-part-06-of-10', 'svit-part-09-of-10'}
NUMBER = r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)'
BOX = re.compile(r'\[\s*' + r'\s*,\s*'.join([f'({NUMBER})'] * 4) + r'\s*\]')
ONLY_BOXES = re.compile(r'[\s,;.\[\]]*')
UNITS = 'Box coordinates use [xmin, ymin, xmax, ymax], with each axis normalized to integers from 0 to 1000.'
SHORT = re.compile(r'(?:Respond with just one word or a short phrase|Give your answer in one word or a phrase|Reply using only a word or a phrase|'
                   r'Answer concisely with one word or phrase|Provide a single-word or phrase answer|'
                   r'Answer the question using a single word or phrase)\.?\s*$', re.I)
CUE = re.compile(r'box|region|coordinate|locate', re.I)

REFERENT = [
    re.compile(r"where '(.*)' and give me the region coordinates", re.I | re.S),
    re.compile(r"for the '(.*)' information within this image", re.I | re.S),
    re.compile(r"finding the '(.*)' in this image", re.I | re.S),
    re.compile(r'the region this sentence describes:\s*(.+)$', re.I | re.S),
]


def referred_phrase(question):
    for pattern in REFERENT:
        match = pattern.search(question)
        if match:
            return match[1].strip().rstrip('.').strip()
    return ''


def box1000(match):
    numbers = [Decimal(x) for x in match.groups()]
    if not all(0 <= x <= 1 for x in numbers):
        raise ValueError('grounding_coordinate_out_of_range')
    rect = [int((x * 1000).to_integral_value(rounding=ROUND_HALF_UP)) for x in numbers]
    if rect[0] >= rect[2] or rect[1] >= rect[3]:
        raise ValueError('grounding_degenerate_box')
    return rect


def align_pair(subset, question, answer):
    if subset not in SOURCES:
        return question, answer, 'plain'
    inputs = list(BOX.finditer(question))
    targets = list(BOX.finditer(answer))
    if not (inputs or targets):
        return question, answer, 'plain'
    # A numeric list in ordinary SVIT mathematics/QA is not a localization label.
    if subset.startswith('svit') and not CUE.search(question + ' ' + answer) and not any(
            '.' in n for m in inputs + targets for n in m.groups()):
        return question, answer, 'plain'
    query = BOX.sub(lambda m: json.dumps(box1000(m)), question)
    if targets and ONLY_BOXES.fullmatch(BOX.sub('', answer)) and CUE.search(question):
        query = SHORT.sub('', query).rstrip()
        label = referred_phrase(query)
        target = [{'bbox_2d': box1000(m)} for m in targets]
        if label:
            for entry in target:
                entry['label'] = label
        body = ',\n'.join('\t' + json.dumps(entry, ensure_ascii=False) for entry in target)
        query += '\n' + UNITS + ' Return a JSON array with one bbox_2d field per referred region.'
        return query, '```json\n[\n' + body + '\n]\n```', 'localize'
    response = BOX.sub(lambda m: json.dumps(box1000(m)), answer)
    input_boxes = {tuple(box1000(m)) for m in inputs}
    extra_boxes = any(tuple(box1000(m)) not in input_boxes for m in targets)
    if extra_boxes or (targets and re.search(r'bounding boxes of|coordinates for each', question, re.I)):
        return query + '\n' + UNITS + ' Include the relevant coordinates alongside the descriptions.', response, 'inline'
    prefix = 'The input box uses 0–1000 coordinates (left, top, right, bottom). Answer the question in words.'
    if query.startswith('<image>'):
        query = '<image>\n' + prefix + '\n' + query[len('<image>'):].lstrip()
    else:
        query = prefix + '\n' + query
    return query, response, 'region'
