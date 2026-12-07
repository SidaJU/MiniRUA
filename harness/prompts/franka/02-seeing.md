Cameras: head (alias external) is the fixed ZED 2i; wrist is the ZED-M. RGB images
are rectified LEFT at 1280x720; depth is metres along optical +z. Camera metadata
uses optical x right, y down, z forward, with T_base_camera mapping points to the
robot base. The wrist pose uses the measured flange transform and its calibrated
mount; controller F_T_EE is accounted for.

Use robot.look('all', tile=True, grid=True), robot.image('head'), robot.depth('head'),
robot.camera('head'), robot.to_world('head', (u,v)), robot.to_pixel((x,y,z), 'head').
to_world returns a Spot; .xyz can be None if depth is invalid. z=... intersects a
base-frame horizontal plane; pair=(other_camera,(u,v)) triangulates two rays.
image/look take fresh frames. Geometry/depth/camera use the SAME cached frame as
the displayed image rather than silently taking another one. Camera metadata
contains the timestamp and frame ID. Reobserve after scene changes or actions.

Capture checks the arm is stationary before and after each image; this is not
hardware synchronization. Camera/base/mount movement invalidates saved extrinsics.
No absolute depth accuracy, calibrated fingertip pose or submillimetre absolute
accuracy has been verified. There is no robot-pixel mask; images can contain the
robot and gripper. Do not interpret them as objects to manipulate.

find/measure/things require a separately configured SAM3 service. If absent, use
RGB-D pixel geometry. Never fabricate segmentation, measurements or success.
No physical success grader exists; finish with a factual report of observations,
what was checked and what remains unverified.
