### Take the black bowl from the top drawer and put it on the plate

1. Resolve the two similar bowls before acting: choose the black bowl INSIDE the upper
   drawer, below the cabinet roof. Do not choose the bowl sitting ON TOP of the cabinet.
   Inspect all black-bowl masks and their supporting surfaces in the current image; use
   a closer/wrist view when the drawer lip occludes the target. Old absolute bowl heights
   and old pixel locations are not reliable identifiers in a new view.
2. Measure that bowl, the plate and the drawer's front lip. Check whether the drawer is
   already open enough for the fingers and bowl. If needed, open it by its handle first;
   do not try to force a wide gripper through an insufficient opening.
3. Prefer the bowl's -x rim (the side nearer the robot) if it is clear of the drawer wall:
   pitch=90, yaw=90, roll=0 closes across that rim. For a 9-10 cm bowl, start by inspecting a rim
   point about 3.5-4.5 cm toward -x from its measured centre, then refine using the outline.
   This avoids the long/reach-limited +y-rim approach seen in the related task. If -x is
   obstructed, choose a visibly clear rim and rotate the yaw across that wall.
4. Approach vertically above the selected rim, remeasure from the wrist, and descend first
   to just above rim height. Then lower in 5 mm increments to place one finger inside and
   one outside. A depth 5-15 mm below the rim is a starting range, constrained by the actual
   finger geometry and drawer-floor clearance. Close, inspect the gap and perform a small
   lift. Do not repeatedly close on air while the hand is stopped above the drawer lip.
5. Extract upward until the bowl's bottom clears the measured drawer lip by 2-3 cm. If the
   cabinet roof blocks a vertical lift, pull the bowl a short distance through the open
   mouth along the drawer's outward direction, then lift; watch both rim and gripper.
   Never begin a long sideways carry while the bowl is still behind the front panel.
6. With a confirmed grasp, compute the current bowl-to-TCP offset. Carry through a clear
   corridor to put the BOWL centre over the measured plate centre. Keep the orientation
   fixed and descend only after clearing the drawer/cabinet. Lower until the bowl bottom
   is about 1-2 cm above the plate, open, lift clear, and inspect the placement.

The related PRO task used a -x rim grasp and level carry to avoid collision on a slanted
carry-descent. Preserve that clearance idea, not its fixed z=0.188 grasp or z=0.30 carry.
A nearly closed grip or slip warning alone is inconclusive for a thin rim; inspect whether
the bowl remains attached before abandoning the grasp. Do not release at a blocked waypoint.

Set the rim orientation while still above the drawer:
`robot.goto(rim_prepose, pitch=90, yaw=90, roll=0, grip='open')` for the -x rim.
For a clear +y rim alternative, use pitch=90, yaw=0, roll=0 instead. If you first opened
the drawer with a level handle grasp, explicitly restore roll=0 before this descent.
Keep the successful grasp's angles through extraction and placement; otherwise recompute
the held-bowl offset before aiming over the plate.
