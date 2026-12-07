# %%
s = robot.state()
assert s['read_only'] and s['tcp_calibrated'] is False
print('TCP state', s)
assert robot.look()['cameras'] == ['over_shoulder', 'wrist']
for cam in ('over_shoulder', 'wrist'):
    assert robot.image(cam).shape == (360, 640, 3)
    assert robot.depth(cam).shape == (360, 640)
    print(cam, robot.camera(cam))

# %%
target = np.asarray(s['xyz']) + [0, 0, .01]
plan = robot.goto(xyz=target, dry_run=True)
print('TCP preview', plan)
assert plan['motion_executed'] is False
assert np.allclose(plan['tcp_target'], target)
assert np.allclose(np.asarray(plan['tcp_conversion']['T_base_ee'])[:3, 3],
                   np.asarray(s['controller_ee_xyz']) + [0, 0, .01])
try:
    robot.goto(by=(0, 0, .001))
except NotExecuted:
    print('NOMINAL_TCP_READONLY_OK')
else:
    raise AssertionError('Read-only motion was not refused')
