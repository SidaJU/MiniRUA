These are suggested approaches adapted from related tasks. The current instruction,
observations and robot API take precedence. Measure the current scene; the distances below
are starting suggestions, not guaranteed grasps or success conditions.

- Use arm-frame metres and degrees. Changing the external camera does not change the arm
  axes: x forward, y left, z up. Do not reuse an old image pixel or infer +y from image-right.
  Identify objects in the current image and use `robot.measure` / `robot.to_world`.
- Inspect `robot.state()` and the task card. Panda and Robotiq have different fingers and
  clearance. A TCP/grasp-point height is not the lowest fingertip height. Start above contact
  and approach the final height in 5 mm increments when uncertain. Check the actual gap in
  the Grip result; a normalized Robotiq command is not a linear gap in centimetres.
- A round bowl wider than the gripper should be pinched by ONE rim/wall: one finger inside,
  the other outside. Do not try to close around the whole diameter. At pitch 90, yaw 0 closes
  along y; yaw 90 closes along x. Choose the yaw across the selected wall.
- Angles omitted from `goto` persist. For a top-down bowl grasp explicitly set pitch=90,
  roll=0 and the chosen yaw, especially after a level handle grasp at roll=-90. Rotate while
  approaching in clear space, before the low descent. Do not rotate a gripper wedged against
  a drawer/roof. Equivalent finger alignments at yaw+180 or roll+180 can have different wrist
  travel and reachability; dry-run the alternative rather than assume it is interchangeable.
- Before a difficult move, `robot.goto(..., dry_run=True)` checks reachability, not collision
  clearance. Use separate approach, contact, lift and carry segments near fixtures.
  If blocked, retreat along the approach and inspect; do not repeat the same blocked target.
- Verify a grasp with both the Grip result and a small lift/current image. Thin rims may
  produce an almost-closed gap; check whether the object moved with the hand before retrying.
- Rim grasps offset the bowl centre from the TCP. After a confirmed lift, measure the held
  bowl, compute `delta_xy = np.array(robot.state().at[:2]) - np.array(bowl.center[:2])`, and
  target `np.array(plate.center[:2]) + delta_xy` when placing. Keep orientation fixed while
  using that offset; remeasure if the object rotates or shifts.
- Looking, measuring and dry runs use no simulation steps. Check `robot.task` and the steps
  left after each phase. Use normal travel speed in free space, short careful contact moves,
  and at most one well-diagnosed re-grasp instead of many identical attempts.
