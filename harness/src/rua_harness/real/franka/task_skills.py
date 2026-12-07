"""Explicit task notes for the physical FR3; never executable motion scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TASK_SKILLS = (
    'write_whiteboard_math',
    'hanoi_three_disks',
    'sort_color_drawers',
    'classify_by_color_tube',
    'solve_equation',
    'insert_pen',
    'christmas_tree_upright',
)


def load_task_skill(name, *, robolab):
    if name is None:
        return None
    if name not in TASK_SKILLS:
        raise ValueError(f'Unknown FR3 task skill: {name}')
    if not robolab:
        raise ValueError('FR3 task skills require the robolab control profile')
    path = ROOT / 'skills/franka' / f'{name}.md'
    text = path.read_text(encoding='utf-8').strip()
    if not text:
        raise ValueError(f'Empty FR3 task skill: {path}')
    return {'name': name, 'path': str(path), 'text': text}
