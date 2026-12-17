"""The host side of ``robot.*`` in LIBERO-PRO: the arm, gripper and cameras of
:class:`~rua_harness.benches.armhost.ArmHost` for a Panda whose base does not move.

Poses cross to the server as 4x4 tool poses in the arm frame (see :mod:`.sim`).  ``home`` returns
to the pose the hand started in.
"""

from __future__ import annotations

from ..armhost import ARM_CALLS, ArmHost, camera_checker, describe  # noqa: F401  (describe: for the session)
from . import protocol as P

PUBLIC = ARM_CALLS + ("recall",)
CAMS = tuple(P.CAMERAS)
ALIASES = {"agent": "agentview", "agent_view": "agentview", "front": "agentview", "eye_in_hand": "wrist",
           "robot0_eye_in_hand": "wrist", "hand": "wrist"}
check_cam = camera_checker(CAMS, ALIASES)
#: the gap between the finger pads when fully open (m)
FINGER_STROKE_M = 0.08


class LiberoHost(ArmHost):
    public = PUBLIC
    cams = CAMS
    aliases = ALIASES
    finger_stroke_m = FINGER_STROKE_M
    step_s = P.STEP_S
    unreachable_note = ("the arm cannot get there (its base does not move): ask for another pitch or height, or a "
                        "point nearer the arm")
    stalled_advice = "ask for another pitch, or come from nearer the arm"
    stretched_advice = "aim at a point nearer the arm, or at another pitch"
    jammed_advice = "to get there, come from another side or pitch, or aim nearer the arm"

    def __init__(self, session, opened, **kwargs):
        if opened.get("facts", {}).get("embodiment") == "droid":
            self.finger_stroke_m = .085
        super().__init__(session, opened, **kwargs)
        self._mem_start: dict[str, list[float]] | None = None

    # -- oracle scene memory (experiments: Settings.oracle_memory) ------------------------------------
    def _objects(self) -> list[dict]:
        objs = list(self._call("objects").get("objects") or [])
        if self._mem_start is None:
            self._mem_start = {o["name"]: list(o["xyz"]) for o in objs}
        return objs

    def memory_lines(self, name: str | None = None) -> list[str]:
        objs = self._objects()
        if name:
            key = str(name).lower().replace(" ", "_")
            objs = [o for o in objs if key in o["name"].lower()] or objs
        lines = []
        for o in objs:
            x, y, z = o["xyz"]
            line = f"{o['name']} ({o['kind']}) at ({x:.3f}, {y:.3f}, {z:.3f})"
            s = (self._mem_start or {}).get(o["name"])
            if s is not None and sum((a - b) ** 2 for a, b in zip(s, o["xyz"])) ** 0.5 > 0.02:
                line += f", moved from its start ({s[0]:.3f}, {s[1]:.3f}, {s[2]:.3f})"
            lines.append(line)
        return lines

    def memory_note(self, mode: str = "oracle", turn: int = 0) -> str | None:
        self.scene_memory.set_turn(turn)
        m = (mode or "oracle").strip().lower()
        if m in ("spatial", "episodic", "dual"):
            return super().memory_note(mode=m, turn=turn)
        oracle_sp = (
            "[Scene memory] Where every object is now (arm frame, metres; body origin, not a grasp point - "
            "use robot.measure for grasping). It stays valid even for objects you cannot see:\n- "
            + "\n- ".join(self.memory_lines())
        )
        if m == "oracle_dual":
            ep = self.scene_memory.format_episodic_note()
            return f"{oracle_sp}\n\n{ep}" if ep else oracle_sp
        return oracle_sp

    def _recall(self, name=None):
        return "\n".join(self.memory_lines(name))
