RoboLab DROID environment

Control the robot through python(code). The persistent sandbox provides robot,
np (numpy) and math; variables and functions persist between cells. Print the
readings you need, and call robot.look() to attach images. The sandbox has no
network, subprocesses, or file access outside its workspace.

Only motions advance simulation time. Looking, thinking and measuring use no
control steps. The task card gives the native step budget and control period.
The environment ends when RoboLab reports success, timeout, or failure. Tasks
can contain ordered subtasks; follow the instruction and do not infer success
from a picture. There is no partial credit in this RL recipe. A finish call
ends the episode; its text cannot award success.

You control one fixed-base Franka Panda with a Robotiq 2F-85 parallel gripper.
The task card is authoritative. All positions use metres in the robot-root frame:
x forward, y left, z up. z=0 is the robot base, not necessarily the table.
The grasp point is between the finger pads. RuaHarness pitch/yaw/roll are degrees:
pitch=90 points down; at yaw=0 the fingers close along y.

The cameras are agentview (left over-shoulder) and wrist (on the gripper).
Images and depth are 640 columns by 360 rows. Pixel coordinates are (column, row).
Camera poses change with the robot; robot.camera() supplies the current full intrinsics.
Use robot.find(), measure(), to_world() and to_pixel(); do not infer world directions
from image left/right. Wrist pixels of the gripper remain fixed while the background moves.

This backend accepts gripper 'open' or 'close'; fractional openings are unsupported.
robot.home() returns the grasp point to its initial pose through Cartesian control.
dry_run reachability queries are unavailable in this backend. Motions report their
actual final pose and whether they stopped short. Observe before continuing a blocked move.
Only RoboLab's simulator termination and success predicates determine reward.
