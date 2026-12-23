"""Robosuite Lift task in Scenic with procedural variation in cube pose, size, density, and friction."""

model scenic.simulators.robosuite.model

param render = 0
param real_time = 0
param hard_mode = 0

table = new Table
ego = new Robot at robotPositionFor((-0.16 - table.width / 2, 0, 0), -90 deg), facing -90 deg

tableTop = table.position.z + table.height / 2
cubeSize = Range(0.036, 0.052) if globalParameters.hard_mode == 0 else Range(0.032, 0.038)
cubeX = Range(-0.08, 0.08) if globalParameters.hard_mode == 0 else Uniform(Range(-0.12, -0.06), Range(0.06, 0.12))
cubeY = Range(-0.08, 0.08) if globalParameters.hard_mode == 0 else Uniform(Range(-0.12, -0.06), Range(0.06, 0.12))
cubeDens = Range(400, 2500) if globalParameters.hard_mode == 0 else Range(1800, 3000)
cubeFric = Range(0.4, 1.4) if globalParameters.hard_mode == 0 else Range(0.3, 0.6)

cube = new Box with width cubeSize, with length cubeSize, with height cubeSize,
    with density cubeDens,
    with friction (cubeFric, 0.005, 0.0001),
    at (cubeX, cubeY, tableTop + 0.01 + cubeSize / 2),
    facing Range(0, 360) deg

record (1 if cube.position.z > tableTop + 0.04 else 0) as reward
