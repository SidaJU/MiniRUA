### Take the black bowl on top of the cabinet and put it on the plate

1. Choose the bowl ON THE CABINET ROOF, not the bowl inside the open top drawer. Confirm
   its support surface and measure it and the plate in the current view. Move to a clear
   pre-grasp position and remeasure with the wrist: a small error in a distant bowl centre
   can put both fingers outside its thin rim.
2. Prefer its +y rim when unobstructed, with pitch=90, yaw=0, roll=0. For a roughly 9-10 cm bowl,
   inspect a rim point 3.5-4.5 cm toward +y from the centre; refine from the actual outline.
   If this offset makes the carry unreachable, dry-run a -x rim approach at yaw=90 instead.
   Decide before grasping; do not turn a dangling rim-held bowl unnecessarily.
3. Approach with the gripper open and TCP 5-8 cm above the measured rim. Descend vertically
   to the rim, then cautiously 5-15 mm below its top, with one finger inside and one outside.
   Keep fingertips clear of the roof. Close and make a small verification lift; use the
   observed object motion as well as the gap to judge whether the rim is held.
4. Lift only enough for the BOWL bottom to clear the roof and nearby edges by 2-3 cm. The
   old skill used an approximately 8 cm lift; use the actual clearance here. If high/far
   poses are near the reach limit, first clear the roof, then move a few centimetres toward
   -x (toward the robot) before the long carry. Do not drag the bowl across the roof.
5. Measure the held bowl and preserve its TCP offset. A +y rim grasp usually requires the
   TCP to finish +y of the plate centre so that the BOWL is centred. Do not place the TCP
   itself at the plate centre and leave the bowl hanging off its edge.
6. Clear the cabinet horizontally before descending. Over clear tabletop, a diagonal
   move toward the plate can save steps if both reachability and the whole path are clear;
   otherwise use a level carry then a short descent. Avoid an unnecessarily high long
   carry at the edge of reach. Lower the bowl bottom to 1-2 cm above the plate, release,
   withdraw and look. Correct an off-centre placement only from its measured new position.

Watch the step budget: unnecessary high lifts, repeated view changes that move the arm,
and a separate home motion can consume the final placement time. Keep free-space travel
at normal speed and reserve short careful motions for grasping, cabinet clearance and release.

Rotation choices: `robot.goto(rim_prepose, pitch=90, yaw=0, roll=0, grip='open')` for a
+y rim; pitch=90, yaw=90, roll=0 for a -x rim. Complete the turn above the roof before
descending. During carry, preserve these angles; turning yaw by 90 degrees while holding
the rim swings the bowl around the TCP and invalidates the placement offset. If reachability
forces a turn, do it clear of the cabinet and remeasure the held bowl before placement.
