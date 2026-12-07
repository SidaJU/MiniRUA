# %%
s = robot.state()
assert s['read_only'] is True
print(s)
print(robot.task)
robot.look('all', grid=True, tile=True)

# %%
for cam in ('head', 'wrist'):
    rgb = robot.image(cam)
    depth = robot.depth(cam)
    meta = robot.camera(cam)
    assert rgb.shape == (720, 1280, 3)
    assert depth.shape == (720, 1280)
    valid = np.isfinite(depth) & (depth > 0)
    assert valid.mean() > 0.01
    ys, xs = np.nonzero(valid)
    i = len(xs)//2
    xy = (int(xs[i]), int(ys[i]))
    point = robot.to_world(cam, xy)
    assert point.xyz is not None
    back = robot.to_pixel(point.xyz, cam)
    assert np.linalg.norm(np.asarray(back)-xy) < 0.1
    print(cam, meta, 'valid_depth_fraction', float(valid.mean()), 'round_trip_pixel', back)

# %%
preview = robot.goto(by=(0, 0, 0.001), dry_run=True)
assert preview['motion_executed'] is False
print('Controller preview only:', preview)
for name in ('goto', 'home', 'gripper'):
    try:
        if name == 'goto':
            robot.goto(by=(0, 0, 0.001))
        elif name == 'home':
            robot.home()
        else:
            robot.gripper('close')
    except NotExecuted:
        print(name, 'correctly refused by read-only gate before any write RPC')
    else:
        raise AssertionError('Read-only gate failed: '+name)
print('READONLY_SMOKE_OK')
