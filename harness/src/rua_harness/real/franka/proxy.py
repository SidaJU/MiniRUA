"""Single-arm Panda/FR3 API. Metres in base frame; Euler xyz angles in degrees."""
from ...robot.proxy import Robot as BaseRobot
from ...robot.proxy import RobotError, NotExecuted, Blocked, Dropped  # noqa: F401


class Robot:
    __init__ = BaseRobot.__init__
    task = BaseRobot.task
    look = BaseRobot.look
    image = BaseRobot.image
    to_pixel = BaseRobot.to_pixel
    find = BaseRobot.find
    measure = BaseRobot.measure
    things = BaseRobot.things

    def state(self):
        """Measured base-frame controller EE, flange, joints and normalized gripper opening; dict."""
        return self._call('state', (), {})

    def goto(self, xyz=None, *, by=None, rpy_deg=None, duration=None, dry_run=False):
        """Move controller EE to xyz or relative by, metres in base frame; Euler xyz in degrees.

        No calibrated fingertip TCP is assumed. Omitted orientation keeps measured orientation.
        dry_run validates the existing controller's spline limits without arming or motion;
        this is not a scene collision/IK guarantee. Read-only mode refuses actual motion.
        No automatic grip, path modification, retries, recovery or return-home.
        """
        return self._call('goto', (xyz,), dict(by=by, rpy_deg=rpy_deg, duration=duration, dry_run=dry_run))

    def gripper(self, opening):
        """open/close or 0..1 (1=open); read-only mode refuses. Physical width is unknown."""
        return self._call('gripper', (opening,), {})

    def home(self, *, duration=None, dry_run=False):
        """Joint trajectory to initial joints; refused while table guard is enabled (path height unknown)."""
        return self._call('home', (), dict(duration=duration, dry_run=dry_run))

    def wait(self, n):
        """Passively wait n*0.04 s (1..200); send no hold/control/gripper command."""
        return self._call('wait', (n,), {})

    def camera(self, cam='head'):
        """Calibrated full K, optical camera-to-base transform, serial and capture metadata; dict."""
        return self._call('camera', (cam,), {})

    def depth(self, cam='head'):
        """Depth image in metres for the cached RGB frame; invalid values remain NaN/inf."""
        return self._call('depth', (cam,), {})

    def to_world(self, cam, xy, *, z=None, pair=None):
        """Pixel (u,v) to base-frame Spot using the cached shown frame: depth, z-plane or a pair."""
        return self._call('to_world', (cam, xy), dict(z=z, pair=pair))

    def __repr__(self):
        return 'FR3: goto, gripper, home, wait | look, image, depth, camera, to_world, to_pixel | state, task'
