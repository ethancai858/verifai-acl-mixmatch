"""Robosuite Lift task in Scenic with native VerifAI external parameters (Ethan's Scenic PR)."""

model scenic.simulators.robosuite.model

param render = 0
param real_time = 0

param cubeSize = VerifaiRange(0.036, 0.052)
param cubeX = VerifaiRange(-0.08, 0.08)
param cubeY = VerifaiRange(-0.08, 0.08)
param cubeDens = VerifaiRange(400, 2500)
param cubeFric = VerifaiRange(0.4, 1.4)
param cubeYaw = VerifaiRange(0, 360)

table = new Table
ego = new Robot at robotPositionFor((-0.16 - table.width / 2, 0, 0), -90 deg), facing -90 deg

tableTop = table.position.z + table.height / 2

cube = new Box with width globalParameters.cubeSize,
    with length globalParameters.cubeSize,
    with height globalParameters.cubeSize,
    with density globalParameters.cubeDens,
    with friction (globalParameters.cubeFric, 0.005, 0.0001),
    at (globalParameters.cubeX, globalParameters.cubeY, tableTop + 0.01 + globalParameters.cubeSize / 2),
    facing globalParameters.cubeYaw deg

record (1 if cube.position.z > tableTop + 0.04 else 0) as reward
