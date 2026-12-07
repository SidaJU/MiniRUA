# %%
assert robot.state()['read_only']
assert robot.look()['cameras'] == ['over_shoulder', 'wrist']
robot.look('all', tile=True)

# %%
for cam in ('over_shoulder', 'wrist'):
    assert robot.image(cam).shape == (360, 640, 3)
    depth = robot.depth(cam)
    info = robot.camera(cam)
    assert depth.shape == (360, 640)
    assert (info['width'], info['height']) == (640, 360)
    ys, xs = np.nonzero(np.isfinite(depth) & (depth > 0))
    assert len(xs) > .01 * depth.size
    i = len(xs) // 2
    xy = (int(xs[i]), int(ys[i]))
    point = robot.to_world(cam, xy)
    assert point.xyz is not None
    assert np.linalg.norm(np.asarray(robot.to_pixel(point.xyz, cam)) - xy) < .1
    print(cam, 'valid_depth_fraction', len(xs) / depth.size, 'pixel', xy, 'point', point.xyz)

# %%
try:
    robot.goto(by=(0, 0, .001))
except NotExecuted:
    print('SIM2REAL_READONLY_OK')
else:
    raise AssertionError('Motion was not refused')
