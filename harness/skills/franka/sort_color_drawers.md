## Task skill: sort colored objects into matching colored drawers (real FR3 / RoboLab)

This skill extends the single-drawer open → pick-and-place → close workflow to a two-tier
color-sorting cabinet (**FIRST: top drawer** for all matching tabletop objects of its color,
**THEN: lower drawer** for all matching tabletop objects of its color). Read the exact colors and
targets from the task instruction.

### Stage 0 — Initial inventory & shared outward pull axis (`u_out`)
- Read `table_z = robot.task()['table_height_m']` (or measure from bare tabletop).
- From the initial `over_shoulder` view, **carefully count and list EVERY tabletop object by its
  exact color** (there may be 1, 2, or more objects of each color — NEVER assume a fixed count).
  Verify each object's true color directly in RGB before building the per-color lists.
- Measure the **cabinet roof center** (`cabinet_top_xyz`), the **top drawer handle**
  (`top_handle_xyz`), and the **lower drawer handle** (`lower_handle_xyz`, directly below the top
  drawer).
- **Compute and verify `u_out = (ux, uy, 0)` in code once** (NEVER guess its sign from the image
  alone):
  1. Compute `v = top_handle_xyz[:2] - cabinet_top_xyz[:2]` (pointing from the cabinet body OUT
     through the drawer handle into open table space).
  2. Align unit vector `u_out` normal to the drawer front face and assert
     `u_out[0]*v[0] + u_out[1]*v[1] > 0` so `handle + 0.10 * u_out` lies in open air in front of
     the drawers.
  3. Set `yaw_out = math.degrees(math.atan2(u_out[1], u_out[0]))`. Both drawers slide along the
     **same `u_out` and `yaw_out`**.

### Repeat the 4-phase drawer cycle for EACH color in order:
**Cycle 1 (FIRST): Top drawer → MUST be completely closed flush before starting Cycle 2!**
**Cycle 2 (SECOND): Lower drawer → close flush and verify!**

#### Phase 1 — Open the current target drawer
- **Pre-check handle grasp & pull with `dry_run=True` (FR3 singularity guard)**:
  - Always run a fresh `dry_run=True` check on BOTH `handle_xyz` and a pulled-out point along
    `+u_out` for each drawer (the lower drawer sits lower and has tighter IK clearance):
    - First try **`yaw = yaw_out`**, `roll = 0` with **`pitch` in `(120, 115, 110)`** (avoid
      `pitch > 125` on real FR3 to prevent wrist singularity).
    - If `110–120` fails FR3 IK/singularity preflight, fall back to forward-angled grasp: `pitch`
      in `(45, 35, 25)` with `yaw = yaw_out + 180`.
- **Grasp handle, pull wide open, and clear**:
  1. Move open (`grip='open'`) to `pre_xyz = handle_xyz + 0.10 * u_out` (keeping fingers clear of
     the table), inspect and refine `handle_xyz` closely in `wrist`.
  2. Advance straight onto the refined `handle_xyz`, call `g = robot.gripper('close')`, and verify
     a solid grasp (`g.holding` with substantial grip width; if the fingers only grazed the edge or
     missed, **DO NOT pull** — open, back out ~6 cm along `+u_out`, re-measure `handle_xyz` closely
     in `wrist`, and re-grasp squarely).
  3. Pull straight outward along **`+u_out` (POSITIVE sign — moving back toward `pre_xyz`,
     NEVER `-d * u_out`)** in incremental horizontal segments (`dz = 0`, ~5 cm per leg) until the
     drawer cavity is wide open and clear of the overhang above it (stop early if `blocked`). Save
     `opened_handle_xyz = np.array(robot.state().at)` before releasing the handle.
  4. Call `robot.gripper('open')`, withdraw outward and up (`~5 cm` along `+u_out` and `+10 cm`
     in `z`), then lift clear above the cabinet top (`z >= cabinet_top_z + 0.10 m`) at `pitch = 90`.

#### Phase 2 — Inspect the open drawer cavity & plan centered, non-overlapping drop spots
- From `over_shoulder`, measure the open drawer's **exposed interior cavity** bounds (`x_min..x_max`,
  `y_min..y_max`), the **upper overhang edge** (cabinet roof overhang for the top drawer; closed
  top drawer front face for the lower drawer), the **pulled-out front inner wall**, interior floor
  height `cavity_floor_z`, and top rim height `rim_z`.
- **Place objects squarely in the MIDDLE of the exposed open drawer cavity** — centered between the
  left and right inner walls and safely inside both the upper overhang edge and the pulled-out front
  inner wall.
- For a single object, place at the center `(mid_x, mid_y)`; for 2+ objects in the same drawer,
  spread them along the middle band (**separated by 4–5 cm**) and track placed coordinates in
  `placed_xy = []`.

#### Phase 3 — Pick and place ALL tabletop objects of the current color into the open drawer
- **STRICT TOP-DOWN / GANTRY PnP RULE (NEVER move diagonally or approach at an angle)**:
  - Throughout ALL of Phase 3, keep pure top-down orientation (**`pitch = 90`**, `roll = 0`) and
    move **strictly in separate horizontal-high and vertical-only legs**:
    `lift straight up to safe_z` → `move horizontally at safe_z` → `descend straight down (dx=0, dy=0)`.
  - Define `safe_z = max(cabinet_top_z + 0.10, rim_z + 0.12, 0.36)`.
- Repeat ONLY for verified objects of the current cycle's color. After placing each object, check
  `over_shoulder`: as soon as **zero objects of the current color remain on the tabletop**,
  immediately move to Phase 4 and close the drawer.
1. **Locate & orient**: Measure the object (`robot.find` / `robot.measure`), compute
   `obj_h = max(obj.top - table_z, 0.025)`, align `yaw` with its narrow grasp axis (`grip_yaw`),
   and use strict top-down **`pitch = 90`**, `roll = 0`.
2. **Top-down pre-grasp, refine in `wrist`, and vertical grasp**:
   - Move open (`grip='open'`) **horizontally at `safe_z`** directly over `(obj_x, obj_y)` with
     `pitch = 90, yaw = grip_yaw, roll = 0`, then descend **straight down** to ~10–12 cm above the
     object and refine `(obj_x, obj_y)` in `wrist`.
   - Set **`grasp_z = max(obj.top - min(0.025, 0.55 * obj_h), table_z + 0.023)`** (NEVER grasp at
     or above `obj.top`). Descend **purely vertically** (`dx = 0, dy = 0`) to `(obj_x, obj_y, grasp_z)`,
     call `robot.gripper('close')`, and confirm `holding`.
3. **Vertical lift → high horizontal transit → vertical top-down drop (keep `yaw` FIXED)**:
   - Lift **purely vertically** (`dx = 0, dy = 0`) straight up to `carry_z >= safe_z` BEFORE any
     horizontal motion toward the drawer.
   - Pick an **unoccupied spot** near the middle of the exposed cavity **at least 4–5 cm away**
     from every previously placed object in `placed_xy`.
   - Keep `yaw` FIXED after grasping; move **purely horizontally at `carry_z`** directly above
     `(drop_x, drop_y)`, and confirm empty drawer floor underneath in `wrist`.
   - Account for hang below TCP (`drop_below_tcp = max(0.035, 0.7 * obj_h)`), and set
     **`release_z = max(cavity_floor_z + drop_below_tcp + 0.030, rim_z + 0.015)`**.
   - Descend **purely vertically** (`dx = 0, dy = 0`) to `(drop_x, drop_y, release_z)`, call
     `robot.gripper('open')`, then lift **purely vertically** to `safe_z` (`dz >= +0.10 m`). Verify
     in `over_shoulder` that the object lies completely inside and below `rim_z`.

#### Phase 4 — Close the current drawer completely flush
- Verify in `over_shoulder` that all objects of the current color are inside and below `rim_z`
  (none protruding to jam closure).
- **Re-measure the CURRENT open drawer's center handle (`front_xyz = (fx, fy, fz)`) freshly** in
  `over_shoulder`:
  - Sanity-check `abs(fz - handle_xyz[2]) < 0.03` (to confirm you measured THIS drawer, not the
    other tier) AND `dot(front_xyz[:2] - handle_xyz[:2], u_out[:2]) > 0.05` (near
    `opened_handle_xyz`). If a fresh pixel read fails either check, use `opened_handle_xyz` directly.
- Set **`push_z = fz + 0.010`** (at THIS drawer's handle height, NEVER above THIS drawer's
  `rim_z + 0.01`).
- Pre-check with `dry_run=True` on `pre_push = (fx, fy, push_z) + 0.06 * u_out` and the closed end
  point using closed gripper (`grip='close'`), `yaw = yaw_out`, `pitch` in `(120, 115, 110)` (fall
  back to forward `pitch` in `(45, 35, 30)`, `yaw = yaw_out + 180` if needed).
- Move closed to `pre_push = (fx, fy, push_z) + 0.04 * u_out`, verify in `over_shoulder` + `wrist`
  that fingertips are centered on the handle at handle height, then push straight inward along
  **`-u_out`** (`dz = 0`) in small `4 cm` segments, stopping early on `blocked` OR as soon as the
  fingertips reach within `~0.005 m` of the original closed `handle_xyz` along `u_out`. Look in
  `over_shoulder` after pushing: if a small gap still remains, nudge gently by at most `2 cm` until
  flush without pressing hard into the cabinet.
- Withdraw 6–8 cm outward along `+u_out` and lift clear (`dz = +0.10 m`).
- After Cycle 1 (top drawer closed flush), proceed to Cycle 2 (lower drawer). After Cycle 2 (lower
  drawer closed flush), take a final `robot.look('all', tile=True)` confirming both drawers are
  closed flush and no target objects remain on the table.
