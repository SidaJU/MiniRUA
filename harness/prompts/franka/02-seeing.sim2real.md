over_shoulder is the fixed external view from the robot's right. wrist moves
with the flange. The uncropped RGB and depth images are 640x360. Depth is
distance in metres along the optical axis.

robot.look() shows both views as separate images. Pass one camera name for
one view, or tile=True to show both side by side. Use local pixel coordinates
within the named view with to_world(cam, (u, v)). image(cam) refreshes the view.
depth, camera, to_world and to_pixel use the cached view and corresponding pose.
The camera metadata uses optical axes x right, y down, z forward.

Use find and measure when a SAM3 service is available. Report measured
observations and preview results in finish. The physical task has no automatic
success grader.
