"""Model-facing nominal TCP API for the real coaxial FR3 gripper."""
from .sim2real_proxy import Robot as ObservationRobot
from .proxy import Blocked, Dropped, NotExecuted, RobotError


class Robot(ObservationRobot):
    def state(self):
        """Measured nominal TCP xyz/pitch/yaw/roll; controller EE fields are explicitly named. Dict."""
        return self._call('state', (), {})

    def goto(self, xyz=None, *, by=None, pitch=None, yaw=None, roll=None,
             grip=None, speed=None, duration=None, dry_run=False):
        """Move the nominal TCP in base-frame metres, with pitch/yaw/roll in degrees.

        pitch=90 points down; yaw=0 closes along base Y, yaw=90 along base X.
        Do not add a 15 cm offset yourself: the host maps TCP to controller EE.
        Omit all angles to preserve measured orientation. Partial angles retain
        the last successful request's other angles. rpy_deg is not this API.
        Optional grip runs AFTER successful motion, without pad-advance compensation.
        speed is unsupported; native bounded duration and EE spline are retained.
        dry_run previews only and never changes grip, angle state or hardware.
        """
        return self._call('goto', (xyz,), dict(by=by, pitch=pitch, yaw=yaw, roll=roll,
            grip=grip, speed=speed, duration=duration, dry_run=dry_run))

    def gripper(self, opening):
        """Fully open/close (1/0). No arm compensation for pad advance; width is uncalibrated."""
        return self._call('gripper', (opening,), {})
