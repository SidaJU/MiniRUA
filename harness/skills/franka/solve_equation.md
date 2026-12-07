## Task skill: solve visible arithmetic equation (real FR3 / RoboLab)

### Stage 0 — Read & verify equation BEFORE grasping
- Read `table_z = robot.task()['table_height_m']` (or measure from the bare tabletop).
- Crop/zoom `over_shoulder` around the equation row and candidate pieces. If any digit or operator
  is blurry, small, or uncertain, move open (`pitch = 90`) to `z ≈ 0.30–0.35 m` above the pieces
  to read them clearly in `wrist` before grasping.
- Verify the arithmetic in Python (`left == right`) and confirm the chosen candidate piece's actual
  printed symbol in `wrist` (do NOT guess by color alone).

### Stage 1 — Measure ALL equation pieces & save `blank_xy` BEFORE moving the arm
- **CRITICAL**: Measure the 3D world `(x, y)` of ALL visible equation pieces (`p_0, p_1, ...`) in
  reading order **BEFORE moving the arm away to grasp the candidate** (either from `over_shoulder`
  or from the initial unmoved `wrist` view), and save `blank_xy` in Python right away. **NEVER
  reuse old `wrist` pixel `(u, v)` coordinates after `robot.goto(...)` moves the wrist camera.**
- Sanity-check that adjacent equation pieces are evenly spaced and colinear, then compute the
  **UNIT** line direction `u_line`:
  ```python
  d = row_xy[-1] - row_xy[0]
  u_line = d / np.linalg.norm(d)  # unit vector: norm == 1.0
  step_dist = float(np.mean(np.linalg.norm(np.diff(row_xy, axis=0), axis=1)))
  ```
  - **If the blank is AFTER `=` (e.g., `1 + 3 = □`)**:
    `blank_xy = p_eq[:2] + step_dist * u_line` along the same straight row.
  - **If the blank is BETWEEN two equation pieces (e.g., `3 □ 2 = 5`, `7 − □ = 5`)**:
    `blank_xy = 0.5 * (p_left[:2] + p_right[:2])` — centered right between the two flanking pieces,
    colinear with the row.
  - **If the blank is BEFORE the first piece (e.g., `□ − 4 = 2`)**:
    `blank_xy = p_first[:2] - step_dist * u_line`.

### Stage 2 — Strict top-down gantry PnP (`pitch = 90`, `roll = 0`)
- Move strictly in separate high-horizontal and pure-vertical legs (`safe_z ≈ 0.28–0.32 m`):
  hover high over the candidate piece → descend straight down (`dx = 0, dy = 0`) to ~10 cm above
  and refine `(x, y)` in `wrist` → descend straight down to `grasp_z`.
- Set **`grasp_z = max(obj.top - min(0.020, 0.55 * obj_h), table_z + 0.023)`** (deep enough to grip
  thin blocks solidly while keeping open fingertips clear of the tabletop; remember
  `gripper('close')` automatically retracts 13.6 mm along `-approach`). Confirm `holding`.

### Stage 3 — Carry high, verify bare tabletop at `blank_xy`, place neatly, and verify
- Lift purely vertically to `safe_z` (`>= 0.25–0.30 m`), keep `yaw` fixed after grasping unless an
  explicit rotation is needed for upright symbol alignment, travel horizontally directly over
  `(blank_x, blank_y)`, and confirm in `wrist` that `(blank_x, blank_y)` is **bare tabletop**
  (`z <= table_z + 0.006`), clear of neighboring pieces, and forms **one straight row** with the
  equation.
- Lower purely vertically to `release_z = max(table_z + drop_below_tcp + 0.015, table_z + 0.025)`
  (`drop_below_tcp = max(0.020, 0.65 * obj_h)`), immediately call `robot.gripper('open')`, lift
  vertically clear (`dz = +0.12 m`), and inspect fresh `over_shoulder` + `wrist` views to confirm
  the completed equation is true, neat, and undisturbed.
