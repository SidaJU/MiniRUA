## Task skill: pick up a marker, stand it upright, and write the math answer on the whiteboard (real FR3 / RoboLab)

### Stage 0 — Read the whiteboard equation clearly & measure the writing frame
- The whiteboard lies **flat on the table**. If the arm/gripper at the home pose partially hides
  any digit of the equation in `over_shoulder`, first move open (`pitch = 90`, `z ≈ 0.38–0.42 m`)
  slightly aside so the ENTIRE equation on the whiteboard is 100% unobstructed, then crop & zoom
  `over_shoulder` to read every digit, operator, and `=` sign.
- **Inspect ALL math symbols & small notations carefully**: Crop & zoom (`zoom=3..4`) on the
  ENTIRE expression — do NOT assume only `+`, `-`, `×`, `÷`! Look closely for **exponents/squares
  (superscripts like `2²`, `3²`, `x²`), square roots / radicals (`√`, check which digits sit under
  the radical bar!), parentheses `()`, fractions, minus/negative signs, and unknowns (`x`, `X`)**.
  Verify the exact calculation in Python (`math.sqrt`, `**2`, etc.) before picking up the marker.
  If there are multiple `=` signs, locate `eq_xy` at the target `=` with blank space to its right.
- Measure the whiteboard's **2D writing frame** directly from the handwritten equation (BEFORE
  touching the marker):
  1. Measure `board_z` on the clean white surface right next to `=` (average 2–3 depth points).
  2. Measure the 3D world `(x, y)` of the first symbol, the `=` sign center (`eq_xy`), and the
     **top** and **bottom** of one handwritten digit:
     - **`u_right`** (unit 2D vector in `(x, y)`): left-to-right reading direction of the equation
       (pointing from the first digit through the operators and `=` into the blank answer space
       right next to `=`). Normalize: `u_right = d / np.linalg.norm(d)`.
     - **`u_down`** (unit 2D vector in `(x, y)`): top-to-bottom stroke direction of the digits,
       perpendicular to `u_right` (`dot(u_down, u_right) == 0`, pointing from digit top to digit
       bottom).
     - Estimate the handwritten digit height `H` directly from the measured digit top-to-bottom
       span on the board, with `W = 0.60 * H`. ALWAYS pass `grid=True` on zoomed crops and visually
       verify `eq_xy` and `ans_xy` with `marks=...` BEFORE moving.

### Stage 1 — Pick up the lying marker & rotate upright (FR3 `pitch=50 → 120` sequence)
- Locate the whiteboard marker lying flat on the tabletop (read `table_z = robot.task()['table_height_m']`
  or measure from the bare table), and identify which end is the **writing tip (`tip_xyz`)** vs the
  **rear tail (`tail_xyz`)**.
- Compute `u_tip = (tip_xyz[:2] - tail_xyz[:2]) / norm` and `yaw_tip = math.degrees(math.atan2(u_tip[1], u_tip[0])) % 360`.
- **Grasp & stand-upright orientation (`roll = 0`, keep `pitch` within `50..120°`, NEVER `> 120°`)**:
  - **Primary case** (`90° <= yaw_tip <= 270°`):
    1. Approach and grasp at **`pitch = 50`**, **`yaw = yaw_tip`**, **`roll = 0`** (fingers close
       horizontally across the marker barrel).
    2. Grasp near the **middle of the marker barrel** so the writing tip protrudes cleanly below
       the fingers for writing.
    3. Set **`grasp_z = max(marker.top - 0.008, table_z + 0.023)`** (deep enough to grip the barrel
       solidly while keeping open fingertips clear of the tabletop; remember `gripper('close')`
       automatically retracts 13.6 mm along `-approach`). Pre-check with `dry_run=True`, refine in
       `wrist`, descend straight to `grasp_z`, call `robot.gripper('close')`, and verify `holding`.
    4. Lift ONLY to moderate height **`z ≈ 0.26–0.28 m`** (NEVER lift above `0.30 m` while still
       at `pitch = 50`!), pull `x` to `0.45–0.52 m` if far out, and rotate **`pitch = 50 → 120`**
       (keeping `yaw = yaw_tip`, `roll = 0`) in one smooth move. This swings the writing tip DOWN
       to ~70° below horizontal (ideal natural writing posture).
  - **Opposite-tip case** (if `yaw_tip` is outside `[90°, 270°]`): set
    `yaw_g = (yaw_tip + 180) % 360` (inside `90..270°`), verify with `dry_run=True` grasping at
    `pitch = 120, yaw = yaw_g, roll = 0`, lifting to `z ≈ 0.28 m`, and rotating `pitch = 120 → 50`
    so the writing tip points downward.

### Stage 2 — Measure the exact held pen-tip offset (`tip_offset`)
- Hold the upright marker in clear space above the whiteboard (`z ≈ 0.24–0.28 m`), inspect in
  **`over_shoulder`** (crop/zoom on the held marker), and confirm the **writing tip** points
  downward cleanly below the fingers.
- Measure the held marker's **writing tip 3D position** (`tip_now_xyz`) in `over_shoulder` and
  compute the constant TCP-to-tip offset:
  ```python
  tip_offset = tip_now_xyz - np.array(robot.state().at)
  ```
- Keep the upright writing orientation (`pitch, yaw, roll`) **COMPLETELY FIXED** for all strokes!
  For any desired whiteboard tip coordinate `p_tip = (wx, wy, wz)`, command TCP to:
  `tcp_xyz = p_tip - tip_offset`.

### Stage 3 — Write the answer closely to the RIGHT of `=`
- **Answer box location (right next to `=`, never far away and never overlapping `=`)**:
  - Place the 1st answer digit centered closely to the right of `=` along `+u_right`
    (`ans_xy = eq_xy + max(0.035, 0.8 * W) * u_right`).
  - For a 2-digit answer (e.g., `12`), place the 2nd digit at `ans_xy + (W + 0.015) * u_right`.
  - Map normalized digit stroke coordinates `(sr, sd)` (`sr in [-0.5, +0.5]` left→right,
    `sd in [-0.5, +0.5]` top→bottom) to whiteboard 2D coordinates via:
    ```python
    pt_xy(sr, sd) = ans_xy + (sr * W) * u_right + (sd * H) * u_down
    ```
- **Always look up EVERY character of your computed `ans_str` from this normalized `STROKES` table**:
  ```python
  STROKES = {
      '0': [[(-0.35,-0.50),(0.35,-0.50),(0.35,0.55),(-0.35,0.55),(-0.35,-0.50)]],
      '1': [[(0.0,-0.50),(0.0,0.55)]],
      '2': [[(-0.35,-0.50),(0.35,-0.50),(0.35,0.0),(-0.35,0.55),(0.40,0.55)]],
      '3': [[(-0.35,-0.50),(0.35,-0.50),(0.35,0.0),(-0.20,0.0),(0.35,0.0),(0.35,0.55),(-0.35,0.55)]],
      '4': [[(-0.25,-0.50),(-0.40,0.10),(0.45,0.10)], [(0.15,-0.50),(0.15,0.55)]],
      '5': [[(0.35,-0.50),(-0.35,-0.50),(-0.35,0.0),(0.35,0.0),(0.35,0.55),(-0.35,0.55)]],
      '6': [[(0.30,-0.50),(-0.35,-0.50),(-0.35,0.55),(0.35,0.55),(0.35,0.05),(-0.35,0.05)]],
      '7': [[(-0.45,-0.50),(0.45,-0.50),(-0.15,0.65)]],
      '8': [[(-0.35,-0.50),(0.35,-0.50),(0.35,0.55),(-0.35,0.55),(-0.35,-0.50)], [(-0.35,0.0),(0.35,0.0)]],
      '9': [[(0.35,0.0),(-0.35,0.0),(-0.35,-0.50),(0.35,-0.50),(0.35,0.55)]],
      '+': [[(-0.35,0.0),(0.35,0.0)], [(0.0,-0.35),(0.0,0.35)]],
      '-': [[(-0.35,0.0),(0.35,0.0)]],
      '.': [[(0.0,0.45),(0.0,0.55)]],
      '/': [[(0.35,-0.50),(-0.35,0.55)]],
  }
  ```
  - For a multi-character answer (like `"-1"` or `"12"`), iterate `for k, ch in enumerate(ans_str):`
    with character center `char_xy = ans_xy + k * (W + 0.012) * u_right`, lifting `dz = +0.030 m`
    between characters and between strokes.
  - If the whiteboard asks for multiple answers on separate lines (e.g., `x =` and `y =`), write
    each answer right after its corresponding `=`, lifting `dz = +0.04 m` between lines.
- **Gentle compliant touch-down & writing**:
  1. Pre-check the answer box start/end poses with `dry_run=True`.
  2. Hover the pen tip **2.5 cm above** the first stroke start (`z_hover = board_z + 0.025`), and
     confirm visually in `over_shoulder` + `wrist` that the nib sits right next to the right side
     of `=` (NOT on top of `=` and NOT off the whiteboard).
  3. Lower smoothly to **`z_write = board_z - 0.003`** (gentle press for clean ink contact; NEVER
     command below `board_z - 0.008` and keep fingers safely clear above the board). Check
     `over_shoulder`: if a small air gap remains, lower slightly by `0.003–0.004 m`; if
     `blocked=True` triggers early, write at the actual contact `z`.
  4. Trace each stroke waypoint-by-waypoint at **`z = z_write`** (keeping writing `pitch, yaw, roll`
     fixed). Between separate strokes (pen-up), lift vertically `dz = +0.025 m`, move horizontally to
     the next stroke start, and lower back to `z_write`.
  5. After the last stroke, lift vertically clear (`dz = +0.10 m`), withdraw aside so the arm does
     not occlude the whiteboard, and inspect fresh `over_shoulder` (cropped/zoomed on the equation)
     to confirm the written answer digit(s) are clearly visible, legible, and closely to the right
     of `=`.
