# %%
s = robot.state()
print(s)
assert len(s.at) == 3 and len(s.angles) == 3
assert s.width_m >= 0 and s.step == 0
print(robot.task)
robot.look()
for cam in ('over_shoulder', 'wrist'):
    assert robot.image(cam).shape == (360, 640, 3)
    assert robot.depth(cam).shape == (360, 640)
    print(robot.camera(cam))

# %%
try:
    robot.goto(by=(0, 0, .001))
except NotExecuted:
    print('Read-only motion refused')
else:
    raise AssertionError('Read-only motion was not refused')
dry = robot.goto(by=(0, 0, .001), dry_run=True)
assert dry.dry_run and not dry.moved and dry.steps == 0
print('RoboLab dry_run preflight verified:', dry)
print('ROBOLAB_FR3_READONLY_OK')
