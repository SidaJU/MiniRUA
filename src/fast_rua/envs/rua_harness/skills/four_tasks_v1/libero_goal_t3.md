### Open the top drawer and put the bowl inside

1. Identify the TOP drawer handle and the bowl before moving. Point at the handle if a word
   query selects the whole cabinet. Measure handle, bowl rim and visible drawer edges. Choose
   the drawer's outward horizontal direction from its front face; in the standard arrangement
   this is +y. Confirm it in arm coordinates, especially with a different external camera.
2. Grip the handle from the front with a level hand, not by descending vertically onto the
   cabinet. For a face pointing +y, try pitch=0, yaw=-90, roll=-90: the hand approaches toward
   -y and the fingers close vertically across the horizontal bar. Check reachability from a
   pre-pose 5-8 cm outward of the measured handle; approach with the fingers open, then close.
   If this orientation is unreachable, inspect the equivalent roll+180 pose with a dry run.
   Finger and wrist clearance still need visual checking, especially with Robotiq's linkage.
3. Pull along the outward direction for 4-6 cm, look, and confirm that the DRAWER moved.
   If the hand moved but the drawer did not, re-grip rather than continuing an empty pull.
   Continue only until the measured opening can admit the bowl; about 12-15 cm total was a
   useful starting range in the related task. Leave the drawer open and release the handle.
4. Reinspect the bowl: the open drawer may now overhang it. Prefer the rim on the side away
   from the cabinet (usually the +y rim), with pitch=90, yaw=0, roll=0. Explicitly undo the
   handle's roll=-90 while moving to the clear pre-grasp pose, not during the rim descent.
   Measure a rim point rather
   than blindly using the bowl centre. For a roughly 9-10 cm bowl, an offset of 3.5-4.5 cm
   from its centre is only a first estimate; refine it with the current outline/wrist view.
   Approach above that rim, descend toward its top, then cautiously below it until the pads
   straddle the wall. Close and verify. Do not copy the old Panda TCP height of z=0.025.
5. If the drawer overhang blocks lifting, first move the held bowl outward 3-5 cm with only
   a small upward component; inspect clearance, then lift fully. Do not lift into the drawer
   bottom or push against the front panel. Raise the bowl's LOWEST point 2-3 cm above the
   measured front lip before moving back over the drawer.
6. Centre the BOWL, not just the TCP, over the open drawer interior using the measured grasp
   offset. Move across at clearance height; descend vertically into the opening, open when
   supported or just above the drawer floor, and retreat up through the opening. Look to
   verify that the bowl is inside, not perched on a wall. The instruction does not ask you
   to close the drawer. Avoid a low `home()` path that could push it shut.

If the route is too high to reach, first move slightly toward the robot at a clear height
or choose a nearer rim. Do not repeatedly request an unreachable high carry pose. The old
task's 0.30 m carry height was scene-specific; use the current drawer lip and hanging bowl.

Orientation example for a confirmed +y-facing drawer (all xyz are current measurements):
`robot.goto(handle_prepose, pitch=0, yaw=-90, roll=-90, grip='open')`; approach the handle
with those angles, close and pull. After releasing the handle and clearing it:
`robot.goto(bowl_prepose, pitch=90, yaw=0, roll=0, grip='open')`. The old task found the
first roll choice shorter than roll=90; check reachability for the current robot rather
than treating the old step count as a promise. If the face points elsewhere, yaw must point
into that face (opposite the outward pull direction), not blindly remain -90.
