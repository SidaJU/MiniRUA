"""Freeze the base prompt plus exactly the skill matching each RoboLab task class."""
from pathlib import Path

from .gateway import digest

SKILLS = Path(__file__).resolve().parents[3] / 'skills/robolab'


def freeze_case_prompts(root, jobs, base_prompt, skills_dir=SKILLS):
    root, skills_dir = Path(root), Path(skills_dir)
    prompts, tasks = {}, {}
    for job in jobs:
        task = job['task']
        if not task.isidentifier():
            raise ValueError('Invalid task class for skill lookup')
        if task not in tasks:
            source = skills_dir / f'{task}.md'
            prompt, skill = base_prompt, None
            if source.is_file():
                raw = source.read_bytes()
                text = raw.decode('utf-8').strip()
                if text:
                    frozen = root / 'frozen/skills' / source.name
                    frozen.parent.mkdir(parents=True, exist_ok=True)
                    frozen.write_bytes(raw)
                    skill = dict(source=str(source), file=str(frozen), sha256=digest(raw))
                    prompt = base_prompt.rstrip() + '\n\n' + text + '\n'
            path = root / 'frozen/prompts' / f'{task}.md'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(prompt)
            tasks[task] = (prompt, dict(prompt_file=str(path), prompt_sha256=digest(prompt.encode()),
                                      task_skill=skill))
        prompt, metadata = tasks[task]
        job.update(metadata)
        prompts[job['id']] = prompt
    return prompts
