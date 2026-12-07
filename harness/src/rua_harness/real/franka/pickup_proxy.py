"""Pickup task tools plus native observation and dry-run geometry tools."""
from .proxy import Robot as FrankaRobot


class Robot(FrankaRobot):
    def pickup_status(self):
        """Task parameters, immutable plan copy, next stage, checks and trial status."""
        return self._call('pickup_status', (), {})

    def pickup_plan(self, ee_xyz, rpy_deg, *, camera, frame_id, target_evidence, grasp_reference):
        """Propose EE grasp pose in base/metres and Euler xyz/degrees; does NOT move.

        Reference a fresh observed frame and explain target selection and the EE-to-grasp
        offset. Never substitute a point on the object or nominal finger length for a
        measured grasp reference. The harness constructs and checks every task waypoint.
        """
        return self._call('pickup_plan', (ee_xyz, rpy_deg), dict(camera=camera, frame_id=frame_id,
                          target_evidence=target_evidence, grasp_reference=grasp_reference))

    def pickup_step(self, plan_id):
        """Execute exactly the next task stage; requires motion opt-in. No retry after failure."""
        return self._call('pickup_step', (plan_id,), {})

    def pickup_verify(self, target_visible_lifted, note):
        """Record visual assessment after a fresh look; success remains pending human review."""
        return self._call('pickup_verify', (target_visible_lifted, note), {})

    def pickup_abort(self, reason):
        """End this attempt without any release/home/control command."""
        return self._call('pickup_abort', (reason,), {})
