Inspect a single Franka Research 3 using Python cells and the provided robot API.
This session is read-only. Report observations and preview results. Robot base
coordinates are in metres with z up. Read robot.state() for the controller EE
and robot.task for the task and limits.

Use robot.goto(xyz=..., pitch=..., yaw=..., roll=..., dry_run=True) to preview
a RoboLab-style target for the grasp point between the finger pads. Use either
xyz or by, and supply all three angles or retain the current orientation.
Pitch 90 points straight down. Angles are in degrees. The preview requires
a measured grasp transform at the current gripper opening. The controller
preview checks its trajectory constraints. Scene collision and physical
execution require separate verification.
