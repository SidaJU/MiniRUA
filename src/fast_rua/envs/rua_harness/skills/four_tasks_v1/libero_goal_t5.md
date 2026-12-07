### Push the plate to the front of the stove

1. Measure the PLATE and STOVE separately and locate the cabinet beside the plate. The
   benchmark's stove-front direction is +x in the arm frame, independent of the current
   camera. The intended area is the table in front of the stove, not the stovetop. Plan a
   plate-centre target aligned with the stove in y and just beyond its +x edge, with enough
   room for the plate radius. Use current outlines to estimate that edge and radius, not an
   old absolute coordinate or an assumed numerical success boundary.
2. Follow the requested pushing action: keep the plate supported on the table. The related
   PRO skill lifted and carried the plate; that is not the pushing strategy here. Survey
   a collision-free route first. If the cabinet blocks a straight push, use two short pushes
   via clear tabletop, remeasuring between them. Do not approach through the cabinet side.
3. For each leg, let `d` be the normalized horizontal direction from the measured plate
   centre toward the next waypoint. Position the CLOSED fingers just outside the rim on
   the `-d` side, starting 1-2 cm clear of the rim. Approach there from above, not diagonally
   through the cabinet handles. Start with pitch=90, roll=0. The related plate task found
   yaw=90 more effective than yaw=0 for some low pushes: try yaw=90 first for a mostly x
   directed leg, and consider yaw=0 for a mostly y directed leg if clearance is better.
   These are contact-test candidates, not a guarantee for Robotiq. Turn at the clear
   pre-push pose, descend beside the rim, then hold all angles fixed during the test push.
4. A thin plate is easy to pass over. Measure exposed tabletop beside it and inspect the
   wrist image. Lower the closed fingers beside the rim gradually, until a fingertip side
   overlaps the rim height without digging into the table. Do NOT set the TCP to z=0.004
   just because an old Panda skill did so: the pad geometry and TCP offset may differ.
5. Test contact with a 2 cm horizontal push at fixed height through the plate centreline,
   then remeasure the plate. If the hand moved and the plate barely did, stop: inspect
   whether the fingers passed above the rim, missed its side, or hit the table. Correct the
   height/alignment in small increments. If the plate rotates strongly, recentre the next
   push on its new centre; do not keep pushing tangentially on the edge.
6. Once contact is reliable, push in 3-5 cm legs along clear tabletop. Remeasure and update
   the direction after each leg. Near the stove-front area, shorten to 1-2 cm to avoid
   overshooting or hitting the stove. Retract slightly and inspect that the plate lies flat
   in front of the stove. If another action is requested, use the actual remaining position
   error for a small correction instead of repeating the initial long push.

Repeated long pushes at an ineffective height waste the entire budget. Diagnose a failed
2 cm contact test before spending more steps. Avoid grasping, lifting or dragging a held
plate as a shortcut for a task that asks for a push.

Example orientation: `robot.goto(push_prepose, pitch=90, yaw=90, roll=0, grip='close')`.
After descending to the visually checked contact height, use `robot.goto(by=(dx, dy, 0))`
for the 2 cm test, with dx/dy along the chosen direction. If changing yaw, first retract
from the plate and lift clear: an in-contact wrist rotation can sweep the plate sideways.
