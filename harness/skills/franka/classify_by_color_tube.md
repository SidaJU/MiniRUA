## Task skill: classify tubes by cap color into colored boxes (real FR3 / RoboLab)

Sort every tube on the table by its **cap color** into the matching open-top box (read exact cap
colors and target boxes from the task instruction).

### Stage 0 — Single-turn inventory: measure both boxes and every tube by cap color
In **one initial cell** from `over_shoulder`:
- Read `table_z = robot.task()['table_height_m']` (or measure from the bare tabletop).
1. **Measure both target boxes**:
   - Measure each box's interior center `(bx, by)`, interior bounds, **rim height `rim_z`** (from
     top rim edges, NOT empty interior depth), and **longer interior axis heading `box_long_yaw`**
     (wrapped into `[90, 270]`).
   - Compute the **fixed carry/drop height**:
     **`carry_z = max(box1_rim_z, box2_rim_z) + 0.050`** (50 mm above the taller box rim — clears
     both rims cleanly while holding a horizontal tube and lets us release directly without an extra
     descent step).
2. **Count and classify EVERY tube outside the boxes** (never assume a fixed count):
   - **CRITICAL CAP-COLOR RULE**: Classify strictly by the **opaque colored CAP** seen directly in
     RGB (zoom crop if needed), NEVER by a blind segmentation query on clear plastic bodies.
   - Record each tube's cap color, cap 3D point `p_cap`, lower body/tip point `p_bot` (if clear
     plastic depth is noisy or missing, project onto `z = table_z + 0.012` via
     `robot.to_world(cam, xy_bot, z=table_z + 0.012)`), grasp point
     `p_grasp = 0.65 * p_cap + 0.35 * p_bot` (cap-side upper-middle body, NEVER the tapered tip),
     and narrow-axis grasp heading
     `grasp_yaw = math.degrees(math.atan2(p_bot[1] - p_cap[1], p_bot[0] - p_cap[0]))` wrapped into
     `[90, 270]` (`pitch = 90, roll = 0` closes fingers perpendicular to the tube).

### Stage 1 — Fast 2-turn cycle per tube (direct overhead → combined micro-adjust+descend → lift to `rim+50mm` → translate → direct open)
Repeat for every remaining tube (re-checking `over_shoulder` after each drop in case a nearby tube
rolled):

#### Turn A — Move directly above the target tube & inspect in `wrist`
- Move open (`grip='open'`) **directly to overhead pre-grasp `(gx, gy, pre_grasp_z)`** with
  `pitch = 90, yaw = grasp_yaw, roll = 0`, where `pre_grasp_z = max(table_z + 0.12, carry_z)`.
- Call `robot.look('wrist')` to verify exact tube center & angle.

#### Turn B — Simultaneous XY/yaw micro-adjust during Z descent → grasp → lift to `box_rim + 50 mm` → translate → release directly (ALL in ONE cell)
1. From the `wrist` view, compute the refined `(gx_ref, gy_ref)` (and refined `grasp_yaw` if
   slightly off).
2. **Combined micro-adjust + vertical descent in ONE move** (do NOT stop horizontally first):
   - For a lying tube, set `grasp_z = max(cap_top - 0.015, table_z + 0.023)`.
   - Descend **directly in one smooth move** to `(gx_ref, gy_ref, grasp_z)` with the refined `yaw`
     (`pitch = 90, roll = 0`), applying the small XY/yaw correction on the way down so fingers land
     squarely around the tube in one shot.
3. Close gripper: `g = robot.gripper('close')`.
   - Check **`g.holding and g.width_m >= 0.010`**. If missed (`not g.holding` or `g.width_m < 0.010`),
     immediately `robot.gripper('open')`, lift to `pre_grasp_z`, re-measure in `wrist`, and retry —
     do NOT transit empty.
4. **Fixed `rim + 50 mm` lift → horizontal transit → direct release (NO extra descent)**:
   - Lift vertically to the fixed carry height **`carry_z = max(box1_rim_z, box2_rim_z) + 0.050`**
     (`robot.goto(by=(0, 0, carry_z - grasp_z))`).
   - Translate horizontally straight over the matching box center `(drop_x, drop_y, carry_z)`,
     setting **`yaw = box_long_yaw`** (wrapped into `[90, 270]`, `pitch = 90, roll = 0`) **in that
     same horizontal move** so the long tube rotates parallel to the box's longer interior side
     during transit. (For 2nd+ tubes in the same box, offset `(drop_x, drop_y)` by `±2–3 cm`
     perpendicular to the box's long axis, staying `>= 3–4 cm` inside every wall.)
   - **Immediately call `robot.gripper('open')` right at `carry_z`** — NO extra vertical descent
     and NO extra look before releasing.
   - Take one `robot.look('over_shoulder')` at the end of the cell to confirm the tube landed inside
     the box and pick the next remaining tube immediately.

### Stage 2 — Finish & verify
- Once **zero** tubes remain outside their matching boxes (and none are perched on a rim), lift
  clear (`z >= carry_z + 0.08`) and take a final `robot.look('all', tile=True)` confirming every
  tube is in its matching box.
