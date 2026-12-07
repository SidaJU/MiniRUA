"""Model-facing tools for the read-only FR3 transfer profile."""
from .proxy import Robot as FrankaRobot
from .proxy import Blocked, Dropped, NotExecuted, RobotError


class Robot(FrankaRobot):
    def look(self, cams='all', *, grid=False, marks=None, masks=None, crop=None,
             zoom=None, tile=False, note=None):
        """Show over_shoulder and wrist by default, each at 640x360 before cropping.

        Pass one camera name to request only that view. tile=True returns a single
        side-by-side image when both are requested.
        """
        return super().look(cams, grid=grid, marks=marks, masks=masks, crop=crop,
                            zoom=zoom, tile=tile, note=note)

    def goto(self, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, dry_run=False):
        """Preview a RoboLab grasp-point target in base-frame metres.

        Use dry_run=True with all orientation angles in degrees or omit them all.
        Requires a grasp-point calibration at the current gripper opening.
        """
        return self._call('goto', (xyz,), dict(by=by, pitch=pitch, yaw=yaw, roll=roll, dry_run=dry_run))
