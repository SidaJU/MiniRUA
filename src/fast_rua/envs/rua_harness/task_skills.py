"""Optional task advice for base LIBERO tasks, independent of the upstream PRO skills."""

import hashlib
from pathlib import Path


SKILL_ROOT = Path(__file__).with_name("skills") / "four_tasks_v1"
TASK_FILES = {
    ("libero_goal", 3): "libero_goal_t3.md",
    ("libero_goal", 5): "libero_goal_t5.md",
    ("libero_spatial", 4): "libero_spatial_t4.md",
    ("libero_spatial", 9): "libero_spatial_t9.md",
}


def validate_skill_mode(mode):
    if mode not in ("off", "four_tasks_v1"):
        raise ValueError(f"Unknown task skill mode {mode!r}; expected off or four_tasks_v1")
    return mode


def append_task_skill(card, suite, task_id, mode="off"):
    """Return the model-visible card and an audit record; off leaves the card byte-identical."""
    validate_skill_mode(mode)
    audit = {"mode": mode, "task": f"{suite}/task_{task_id}", "applied": False}
    filename = TASK_FILES.get((suite, task_id))
    if mode == "off" or filename is None:
        return card, audit
    # Missing/empty selected advice is a deployment error, not a silent no-skill rollout.
    common = (SKILL_ROOT / "common.md").read_text(encoding="utf-8").strip()
    advice = (SKILL_ROOT / filename).read_text(encoding="utf-8").strip()
    if not common or not advice:
        raise ValueError(f"Empty task skill: {SKILL_ROOT / filename}")
    text = common + "\n\n" + advice
    audit.update(applied=True, files=["common.md", filename],
                 sha256=hashlib.sha256(text.encode("utf-8")).hexdigest())
    return card.rstrip() + "\n\n## Notes for this task\n\n" + text + "\n", audit
