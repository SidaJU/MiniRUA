"""Episode geometry descriptions shared by simulator diagnostics and the harness."""
import numpy as np


def geometry_prompt(f: dict) -> str:
    """Episode geometry, used in both the task card and the RL system prompt."""
    environment = f.get("environment", "libero_robotiq" if f.get("embodiment") == "droid" else "libero")
    name = environment + (" (Panda + Robotiq 2F-85)" if f.get("embodiment") == "droid" else " (original Panda gripper)")
    lines = [f"Environment: {name}."]
    calibration = f.get("camera_calibration")
    selection = calibration.get("selection", {}) if calibration else {}
    view = selection.get("view")
    if view:
        words = {"front": "front: original LIBERO agentview pose, with calibrated optics",
                 "right": "robot RIGHT side (negative base y): supplied calibrated extrinsics",
                 "left": "robot LEFT side (positive base y): mirrored right-camera pose across base x-z"}
        lines.append(f"This episode's fixed external agentview is {words[view]}. It stays fixed during the episode.")
    if calibration:
        lines.append("All images use each camera's own calibrated K and image size. Camera placement left/right "
                     "is relative to the robot; benchmark instruction left/right retains its original meaning.")
    eef = f.get("eef")
    if eef:
        offset = float(np.asarray(eef["T_flange_tcp"])[2, 3])
        lines.append(f"Motions target the grasp point between the fingers, {offset * 100:.2f} cm from the flange; "
                     "finger clearance depends on the gripper and opening.")
        if "T_tcp_wrist_optical" in eef:
            angles = f.get("initial_tool_angles")
            wrist = f.get("initial_camera_poses_cv", {}).get("wrist")
            direction = ""
            if angles and wrist is not None:
                r = np.asarray(wrist)[:3, :3]
                # Do not attach the new convention to legacy diagnostics or a different mount.
                if r[0, 1] > .9 and r[1, 0] > .9:
                    yaw = round(float(angles[1])) + 0
                    direction = (f"With the hand pointing straight down at yaw {yaw} (the initial yaw), "
                                 "up in its picture is approximately -x and right is +y. ")
            lines.append("The wrist camera sits on the hand, looking where the fingers point. "
                         + direction +
                         "The camera and hand move together, so the hand stays fixed in the wrist picture "
                         "apart from the fingers opening and closing. "
                         "Use robot.camera('wrist') for the exact current view.")
    return "\n".join(lines)


def camera_words(f: dict) -> dict[str, str]:
    """Short camera descriptions in the original task-card Pictures line."""
    view = f["camera_calibration"]["selection"]["view"]
    return {"agentview": {
        "front": "across the workspace, facing the robot and looking down at the table in front of it",
        "right": "on the robot's right (-y), looking toward the workspace",
        "left": "on the robot's left (+y), looking toward the workspace",
    }[view], "wrist": "on the hand, looking where the fingers point"}


def render_prompt(prompt: str, f: dict) -> str:
    """Fill existing geometry sentences; do not append a new section or calibration block."""
    cameras = f["camera_calibration"]["cameras"]
    sizes = {cam: " x ".join(str(v) for v in c["image_size"]) for cam, c in cameras.items()}
    size = next(iter(sizes.values())) if len(set(sizes.values())) == 1 else "; ".join(
        f"{cam}: {value}" for cam, value in sizes.items())
    values = {
        "gripper_name": "Robotiq 2F-85" if f["embodiment"] == "droid" else "Panda",
        "agentview_description": "stands " + camera_words(f)["agentview"],
        "initial_yaw": str(round(float(f["initial_tool_angles"][1])) + 0),
        "image_size": size,
    }
    for key, value in values.items():
        token = "{{" + key + "}}"
        if token not in prompt:
            raise ValueError(f"Missing LIBERO prompt field: {token}")
        prompt = prompt.replace(token, value)
    return prompt
