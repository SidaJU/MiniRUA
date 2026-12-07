## Task skill: 3-disk Tower of Hanoi (real FR3 / RoboLab)

### Core Rules
1. **Derive the legal plan FIRST**: Track `stacks = {'A': ['L', 'M', 'S'], 'B': [], 'C': []}`
   (`A` = source peg with 3 disks `L` bottom, `M` middle, `S` top; `B` = middle auxiliary peg;
   `C` = goal peg) and assert Hanoi legality before every move
   (`not stacks[dst] or size[disk] < size[stacks[dst][-1]]`).
2. **Measure the 3 pegs ONCE in Stage 0, then execute deterministically**:
   - In Stage 0, measure the 3 peg centers (`pegs['A']`, `pegs['B']`, `pegs['C']`), the peg top
     height `peg_top_z`, and the base surface height `base_z` directly from calibrated RGB-D
     observations, and verify all 3 peg marks visually on the overhead `wrist` view before moving
     any disk.
   - Define bar-local unit axes `u_along` (along `A → C`) and `u_perp` (perpendicular to the bar),
     and keep top-down orientation **`pitch = 90, yaw = peg_line_yaw, roll = 0`** throughout all
     moves (where `peg_line_yaw` is aligned with `u_along` and wrapped into `[90°, 270°]` so the
     fingers close perpendicular to the bar and clear adjacent pegs).
3. **Safety checks**: Never lift an empty gripper (`verify g.holding`), and never open the gripper
   above `peg_top_z` when placing a disk (`assert robot.state().at[2] <= peg_top_z`).

### Stage-by-stage real-FR3 workflow

#### Stage 0 — Plan & Measure Pegs Once
1. **Derive & print the optimal 7-move Tower of Hanoi sequence** transferring all 3 disks from `A`
   to `C` via `B`, and store it in `plan = [(src, dst), ...]`.
2. From `over_shoulder`, locate the rough center of the Hanoi base, move open (`grip='open'`) to an
   overhead inspection pose (`z ≈ 0.34–0.38 m`, `pitch = 90, roll = 0`), and call
   `robot.look('wrist', grid=True)`.
3. From the overhead `wrist` RGB-D view (and `over_shoulder` for vertical heights), measure:
   - The 3 peg centers `pegs['A']`, `pegs['B']`, `pegs['C']` (check that the 3 pegs are colinear
     and evenly spaced).
   - The peg top height `peg_top_z`, base surface height `base_z`, and disk stack top height
     `stack_top_z` (estimating per-disk thickness `disk_h ≈ (stack_top_z - base_z) / 3`).
   - Safe transit height `carry_z = peg_top_z + 0.10` (well clear of the peg tops while carrying a
     disk).
   - Bar heading `peg_line_yaw = math.degrees(math.atan2(u_along[1], u_along[0]))`, wrapped into
     `[90°, 270°]`.
4. Confirm once with `robot.look('wrist', marks=[('world', pegs['A'], 'A'), ('world', pegs['B'], 'B'), ('world', pegs['C'], 'C')])`
   that all three peg centers are dead-center before starting Moves 1–7.

#### Stage 1 — Execute Legal Moves (1–2 moves per cell)
For each `(src, dst)` move in `plan`:
1. **Pick from `pegs[src]`**:
   - Move open (`grip='open'`) horizontally at `carry_z` to `(pegs[src][0], pegs[src][1], carry_z)`
     with `pitch = 90, yaw = peg_line_yaw, roll = 0`.
   - Descend **purely vertically** (`dx = 0, dy = 0`) to the top disk's grasp height on `src`
     (computed from `base_z`, `disk_h`, and `len(stacks[src])`), call `g = robot.gripper('close')`,
     and verify `g.holding`. If the grasp missed or closed too high, open, adjust height slightly,
     and retry before lifting.
2. **Vertical lift & high horizontal transit**:
   - Lift **purely vertically** (`dx = 0, dy = 0`) to `carry_z` (clearing the peg top cleanly).
   - Move **purely horizontally** at `carry_z` to `(pegs[dst][0], pegs[dst][1], carry_z)` keeping
     `pitch = 90, yaw = peg_line_yaw, roll = 0`.
3. **Straight vertical threading & micro-nudge fallback**:
   - Descend **purely vertically** (`dx = 0, dy = 0`) slowly down onto `dst` to the target stack
     height (computed from `base_z`, `disk_h`, and `len(stacks[dst])`).
   - If contact stops the descent above `peg_top_z` (`robot.state().at[2] > peg_top_z`, meaning the
     disk rim lightly touched the peg tip), lift slightly clear above `peg_top_z`, apply small
     bar-local `(±2–5 mm)` micro-nudges along `u_along` and `u_perp`, and descend vertically again
     until `robot.state().at[2] <= peg_top_z`. If a nudge succeeds, update `pegs[dst][:2]` with the
     threaded center so later placements on `dst` thread on the first try.
   - Only after `robot.state().at[2] <= peg_top_z`, call `robot.gripper('open')`, lift purely
     vertically back to `carry_z`, and update `stacks`.
4. Take a brief `robot.look('over_shoulder')` after every 1–2 moves to verify progress.

#### Stage 2 — Finish & Verify
- Once all 3 disks (`L`, `M`, `S`) sit legally stacked on peg `C` (`stacks['C'] == ['L', 'M', 'S']`)
  and `over_shoulder` confirms them threaded with the gripper open, lift clear and finish.
