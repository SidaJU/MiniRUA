The fixed external camera is over_shoulder (head is an alias); wrist moves with
the flange. Both RGB-D views are 640x360, with intrinsics resized together and
the current calibrated extrinsics retained. Depth is optical-axis distance in metres.
robot.look() shows both views separately; tile=True combines them side by side.
Pixel coordinates for to_world are local to the named view, not the combined image.
image/look refresh observations; depth/camera/to_world/to_pixel use matching cached
frames and poses. find/measure use SAM when available. A measured surface point
is not automatically an object's grasp centre. Observe and choose the TCP target.
