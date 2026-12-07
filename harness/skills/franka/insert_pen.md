## Task skill: pick up a lying pen and insert it upright into a pen holder / cup (real FR3 / RoboLab)

Pick up the lying pen at **`pitch=60`**, flip it upright at low height (**`pitch=60 → 120`**),
**immediately lift purely vertically straight up to `above_cup_z` in the same cell**, transit
horizontally over the cup, then **use the `wrist` RGB image directly to move the pen tip into the
cup opening center, descend vertically, and release**.

### Stage 1 — Single-turn measurement of lying pen & cup, then grasp at `pitch=60`
- From initial `over_shoulder` + `wrist` (before moving):
  1. Read `table_z = robot.task()['table_height_m']` (or measure from bare tabletop;
     `cup_floor_z ≈ table_z + 0.010 m`) and measure the lying pen's **lower end to insert downward**
     (`insert_end_xyz`) and **upper end** (`top_end_xyz`).
  2. Measure the **cup's rough center `(cup_cx, cup_cy)` and rim height `cup_rim_z`** from a few
     pixels on the top rim in `over_shoulder` (filtering `s.xyz is not None and s.xyz[2] > table_z + 0.06`).
- Compute the directed yaw from `top_end_xyz` toward `insert_end_xyz`:
  `d_vec = insert_end_xyz[:2] - top_end_xyz[:2]`
  `u_yaw = d_vec / np.linalg.norm(d_vec)`
  `yaw = math.degrees(math.atan2(u_yaw[1], u_yaw[0])) % 360`
  `roll = 0 if 90 <= yaw <= 270 else 180`
- Grasp on the **upper-middle barrel** (~55–70% from `insert_end_xyz` toward `top_end_xyz`),
  record `grasp_to_tip = math.hypot(gx - insert_end_xyz[0], gy - insert_end_xyz[1])`.
- Approach open (`grip='open'`) at **`pitch=60`**, refine `(gx, gy)` in `wrist`, descend to
  **`grasp_z = max(pen.top - 0.008, table_z + 0.021)`**, call `g = robot.gripper('close')`, and
  verify `g.holding` (`g.width_m >= 0.006 m`).

### Stage 2 — Low-height flip (`pitch=60 → 120`) + IMMEDIATE vertical lift to `above_cup_z` (ONE cell)
- Compute analytic rigid-body offset for `dp = math.radians(120 - 60)`:
  - `tip_drop = grasp_to_tip * math.sin(dp)` (`≈ 0.866 * grasp_to_tip`)
  - `off_xy = grasp_to_tip * math.cos(dp) * u_yaw` (`≈ 0.50 * grasp_to_tip * u_yaw`)
  - `above_cup_z = cup_rim_z + tip_drop + 0.055`
  - `target_xy = np.array([cup_cx, cup_cy]) - off_xy`
- In **ONE continuous cell**:
  1. Lift vertically to `z ≈ 0.26–0.27 m` at `pitch=60`.
  2. Flip **`pitch=60 → 120`** at that low height (`x ≈ 0.44–0.46 m`, keeping `yaw, roll`).
  3. **IMMEDIATELY** lift **purely vertically** (`dx = 0, dy = 0`) straight up to `above_cup_z`.
  4. Move **purely horizontally** (`dz = 0`) at `above_cup_z` to `(target_xy[0], target_xy[1], above_cup_z)`.
  5. Call `robot.look('wrist', grid=True)` (ready for Stage 3 RGB alignment).

### Stage 3 — Direct `wrist` RGB visual alignment into the cup mouth → vertical drop & release
- Look directly at the **`wrist` RGB image (`grid=True`)**: read the pixel of the **pen's lower tip
  `tip_px = (tu, tv)`** and the pixel of the **open cup mouth center `mouth_px = (mu, mv)`**.
- **CRITICAL — Align the PEN'S BOTTOM TIP (NOT TCP) to the cup mouth WITHOUT parallax error**:
  Project `tip_px` onto the **pen tip's actual height `z_tip = robot.state().at[2] - tip_drop`**
  (NEVER onto `cup_rim_z`, which creates an oblique parallax error), and project `mouth_px` onto
  **`z = cup_rim_z`**:
  ```python
  z_tip = robot.state().at[2] - tip_drop
  p_tip = np.array(robot.to_world('wrist', tip_px, z=z_tip).xyz)
  p_mouth = np.array(robot.to_world('wrist', mouth_px, z=cup_rim_z).xyz)
  delta_xy = p_mouth[:2] - p_tip[:2]  # true XY error from pen bottom tip to cup mouth center
  ```
- **Deadband (do NOT move if already aligned)**:
  - If **`np.linalg.norm(delta_xy) < 0.015`** (pen tip is already within 1.5 cm of the cup mouth
    center), **DO NOT move horizontally at all** — proceed immediately to vertical insertion.
  - Only if `np.linalg.norm(delta_xy) >= 0.015`, nudge horizontally by `delta_xy` (clamped
    `<= 0.06 m`) at `above_cup_z`, then insert directly without over-correcting.
- **Once visually centered over the cup opening in `wrist` RGB, IMMEDIATELY insert and release in
  ONE cell**:
  - `release_z = max(cup_rim_z + 0.025, cup_floor_z + tip_drop + 0.025)`
  - Descend **purely vertically** (`dx = 0, dy = 0`) to `release_z` (keeping `pitch=120, yaw, roll`),
    immediately call **`robot.gripper('open')`** to drop the pen cleanly into the cup, then
    withdraw **purely vertically (`dz = +0.12 m`)** clear above the pen.
  - Take a final `robot.look('all', tile=True)` confirming the pen stands inside the cup.
