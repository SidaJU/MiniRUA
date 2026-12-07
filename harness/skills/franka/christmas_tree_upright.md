## Task skill: stand a lying Christmas tree upright and place it onto a human's hand (real FR3 / RoboLab)

Pick up the lying Christmas tree, flip it upright (**treetop UP, flat base DOWN**), and gently
place it upright onto the **human's outstretched open hand/palm**.

### Stage 1 — Locate ONLY the lying tree (do NOT measure human hand yet), compute directed `yaw`, and grasp at `pitch=45`
- **CRITICAL**: In Stage 1–2, do **NOT** call `find`/`measure` for the human hand — the hand may
  not be stretched out yet or will move before pickup. Focus 100% on picking up the tree and
  flipping it upright first; measure the human hand **ONLY in Stage 3 after pickup**.
- Read `table_z = robot.task()['table_height_m']` (or measure from bare tabletop). From fresh
  observations (`over_shoulder` + `wrist`), identify the lying Christmas tree's **flat base / pot
  end** (`base_xyz`) and its **pointed treetop / star end** (`top_xyz`).
- Compute the directed yaw from treetop toward the flat base explicitly in Python (NEVER guess sign):
  `yaw = math.degrees(math.atan2(base_xyz[1] - top_xyz[1], base_xyz[0] - top_xyz[0])) % 360`
  Set `roll = 0 if 90 <= yaw <= 270 else 180` (use the other roll in `{0, 180}` only if
  `dry_run=True` hits a joint limit). With this directed `yaw`, rotating **`pitch=45 → 135`**
  swings the **flat base downward** and the **treetop upward**.
- **Grasp point & height on the conical tree**:
  - Choose a grasp point along the **sturdy middle to upper-middle body** (~45–55% of the way from
    `base_xyz` toward `top_xyz`, fitting cleanly inside the open jaws without slipping off the
    pointed tip and leaving clearance above the flat base).
  - Pre-check the pre-grasp, grasp, and flip poses with `dry_run=True`.
  - Approach at **`pitch=45`** with that `yaw` and `roll` (`grip='open'`), refine `(gx, gy)` in
    `wrist`, and set **`grasp_z`** near the tree's horizontal centerline (`tree.top - 0.025` to
    `tree.top - 0.035 m`, keeping `grasp_z >= table_z + 0.025 m`).
  - Descend/advance cleanly onto `(gx, gy, grasp_z)`, call `g = robot.gripper('close')`, and verify
    `g.holding`. Record `grasp_to_base = math.hypot(gx - base_xyz[0], gy - base_xyz[1])`.

### Stage 2 — Low-height upright flip (`pitch=45 → 135`)
- **Flip upright at LOW-TO-MODERATE height (`z ≈ 0.26–0.30 m`) — NEVER lift high (`z > 0.30 m`)
  while still at `pitch=45`!**
  1. After closing on the tree, lift vertically ONLY to **`z ≈ 0.26–0.28 m`** (enough clearance
     for the tree base to swing down clear of the table).
  2. Right at that low height (`z ≈ 0.26–0.30 m`, pulling `x` slightly closer to `0.44–0.46 m` if
     `x > 0.48 m`), keep `yaw` and `roll` unchanged and rotate **`pitch=45 → pitch=135`** in one
     smooth move (full 90° upright flip within `45–135°`; do NOT command `pitch > 135` — in ONE
     cell, loop `for p in (135, 130, 125, 120):` with `dry_run=True` if needed and pick the first
     reachable `p` instead of spending multiple turns).
  3. Inspect the held tree in `over_shoulder` at upright pitch: confirm the **flat base points
     straight down** and the **treetop points straight up** (apply a small `±5–15°` `pitch` or
     `roll` tweak if needed so the flat base is horizontal).

### Stage 3 — Freshly locate the human's outstretched open hand/palm and hand over safely
- **ALWAYS measure the human's hand FRESHLY AFTER flipping upright** (NEVER reuse a stale hand
  position from Stage 1 — the human may extend or adjust their hand after the tree is picked up).
  1. Take `robot.look('over_shoulder', grid=True)` and locate the human's **outstretched open
     palm** (`robot.find('over_shoulder', 'human hand')` / `robot.measure(...)` +
     `robot.to_world('over_shoulder', palm_px)`).
  2. If no outstretched human hand is clearly visible yet in the reachable workspace, hold the
     upright tree at comfortable mid-height (`z ≈ 0.34 m`), call `robot.wait(30)` (~2 s), and look
     again in `over_shoulder` until the open palm is present and steady.
  3. Measure the palm surface center `(palm_x, palm_y, palm_z)` and the held tree's actual base
     bottom height `tree_base_bottom_z` in `over_shoulder`, so
     `drop_below_tcp = cur_tcp_z - tree_base_bottom_z`.
- **Pre-compute safe hover & handover heights BEFORE moving over the human's hand**:
  - `hand_offset = max(grasp_to_base, drop_below_tcp)`
  - **`above_palm_z = palm_z + hand_offset + 0.080`** (clear ~8 cm hover above the palm)
  - **`release_z = palm_z + hand_offset + 0.020`** (~1.5–2 cm safe clearance above the palm;
    **NEVER** command a TCP height below `release_z` and NEVER press into the human's hand).
  - In ONE cell, check `(palm_x, palm_y, above_palm_z)` and `(palm_x, palm_y, release_z)` with
    `dry_run=True` (looping `pitch` in `(135, 130, 125, 120)` if needed; account for any small
    horizontal offset from TCP to the tree base center).
- **Smooth handover & vertical withdrawal**:
  1. Move horizontally at `above_palm_z` so the **tree's actual flat base** sits directly over the
     center of the human's open palm `(palm_x, palm_y)`. Take a quick `over_shoulder` check to
     confirm alignment (if the hand shifted > 3 cm, update `(palm_x, palm_y, palm_z)` first).
  2. Lower **purely vertically** in one smooth move to `release_z`, **immediately call
     `robot.gripper('open')`** to place the upright Christmas tree gently onto the human's palm,
     then **withdraw purely vertically (`dz >= +0.12 m`)** away from the hand and treetop.
  3. Take a final `robot.look('all', tile=True)` confirming the Christmas tree rests upright on the
     human's hand and the arm is clear.
