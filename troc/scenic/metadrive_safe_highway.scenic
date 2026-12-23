# Benign highway safe-driving scenario on Town06 with 5 randomized ACC+MOBIL traffic cars.
# Exact same MetaDrive simulator, 19D observation, 2D continuous controls, and randomized
# traffic controllers as SIPACL, but with a purely benign safe-driving objective:
# progress + speed + goal completion bonus (+15 at +120m), penalized (-10) for any collision
# or leaving the road, with ZERO reward for causing other vehicles to crash.

import math
import numpy as np
from controllers.acc import AccControl
from controllers.lateral_control import LateralControl

param map = localPath('/Users/ethancai/Projects/Ongoing/SIPACL/Work/CARLA/Town06.xodr')
param carla_map = 'Town06'
param time_step = 1.0/10
model scenic.simulators.metadrive.model
param verifaiSamplerType = 'random'
param render = 0
param use2DMap = True
param hard_mode = 0

TERMINATE_TIME = 25 / globalParameters.time_step
GOAL_DIST = 120.0

def not_zero(x: float, eps: float = 1e-2) -> float:
	if abs(x) > eps:
		return x
	elif x > 0:
		return eps
	else:
		return -eps

def get_vehicle_ahead(id, vehicle, lane, thresholdDistance=25.0):
	closest = None
	minDistance = float('inf')
	objects = simulation().objects
	for obj in objects:
		if not (vehicle can see obj):
			continue
		d = (distance from vehicle.position to obj.position)
		if d < 0.1:
			continue
		if lane != obj._lane:
			continue
		if d < minDistance and d < thresholdDistance:
			minDistance = d
			closest = obj
	return closest

def get_vehicle_behind(id, vehicle, lane, thresholdDistance=25.0):
	closest = None
	minDistance = float('inf')
	objects = simulation().objects
	for obj in objects:
		if not (obj can see vehicle):
			continue
		d = abs(obj.position.x - vehicle.position.x)
		if vehicle == obj or d < 0.1:
			continue
		if lane != obj._lane:
			continue
		if d < minDistance and d < thresholdDistance:
			minDistance = d
			closest = obj
	return closest

def get_adjacent_lane(id, vehicle, direction):
	lane_section = network.laneSectionAt(vehicle.position)
	if lane_section is None:
		return None
	if direction == "left" and lane_section._laneToLeft:
		return lane_section.laneToLeft.lane
	if direction == "right" and lane_section._laneToRight:
		return lane_section.laneToRight.lane
	return None

def check_safety_criterion(current_car, new_follower, long_control, safe_braking):
	if new_follower is None:
		return True
	_, _, new_follower_a = long_control.compute_control([current_car, new_follower], mobil=True)
	return new_follower_a >= safe_braking

def check_incentive_criterion(current_car, new_follower, new_leader, long_control, politeness, accel_threshold):
	accel_self_before = current_car.metaDriveActor.throttle_brake
	accel_new_follower_before = new_follower.metaDriveActor.throttle_brake if new_follower else 0
	accel_self_after = long_control.calculate_hypothetical_acceleration(current_car, new_leader)
	accel_new_follower_after = long_control.calculate_hypothetical_acceleration(new_follower, current_car) if new_follower else 0
	my_gain = accel_self_after - accel_self_before
	their_loss = accel_new_follower_before - accel_new_follower_after
	return my_gain > (politeness * their_loss) + accel_threshold

behavior ACC_MOBIL(id, dt, ego_speed, lane, politeness, safe_braking, accel_threshold, intervehicle_distance):
	long_control = AccControl(id, dt, ego_speed, False, intervehicle_distance)
	long_control_mobil = AccControl(id, dt, ego_speed, False, intervehicle_distance)
	lat_control = LateralControl(dt)
	was_changing_lanes = False
	while True:
		current_lane = network.laneAt(self)
		vehicle_front = get_vehicle_ahead(id, self, current_lane) if current_lane else None
		lat_control.set_target(current_lane, 'keeping')
		if vehicle_front and current_lane:
			for direction in ["left", "right"]:
				adjacent_lane = get_adjacent_lane(id, self, direction)
				if adjacent_lane is None or adjacent_lane == current_lane:
					continue
				adjacent_leader = get_vehicle_ahead(id, self, adjacent_lane)
				adjacent_follower = get_vehicle_behind(id, self, adjacent_lane)
				if check_safety_criterion(self, adjacent_follower, long_control_mobil, safe_braking) and check_incentive_criterion(self, adjacent_follower, adjacent_leader, long_control_mobil, politeness, accel_threshold):
					lat_control.set_target(adjacent_lane, 'changing')
					was_changing_lanes = True
				else:
					lat_control.set_target(current_lane, 'keeping')
		s = lat_control.compute_control(self)
		if was_changing_lanes and lat_control.mode == 'keeping':
			long_control.reset()
			lat_control.reset()
			was_changing_lanes = False
		if lat_control.mode == 'changing':
			b, t = 0.5, 1
		else:
			vehicles_for_control = ([vehicle_front] if vehicle_front else []) + [self]
			b, t, _ = long_control.compute_control(vehicles_for_control)
		take SetThrottleAction(t), SetBrakeAction(b), SetSteerAction(s)

# Randomized traffic parameters (hard_mode=1 creates denser, slower-blocking + aggressive traffic)
traffic_politeness = Range(0.05, 0.30) if globalParameters.hard_mode == 0 else Range(0.02, 0.12)
traffic_safe_braking = Range(-1.2, -0.65)
traffic_accel_threshold = Range(0.05, 0.16)
traffic_intervehicle = Range(6.0, 12.0) if globalParameters.hard_mode == 0 else Range(4.5, 7.0)
traffic_desired_speed = Range(7.0, 18.0) if globalParameters.hard_mode == 0 else Range(6.0, 11.0)

monitor SafeDrivingReward(ego_car, others):
	if not hasattr(ego_car, 'start_x'):
		ego_car.start_x = ego_car.position[0]
		ego_car.last_position = ego_car.position
	step_count = 0
	while True:
		ego_crashed = ego_car.metaDriveActor.crash_vehicle or ego_car.metaDriveActor.crash_object
		ego_off_road = not ego_car._lane
		progress = ego_car.position[0] - ego_car.last_position[0]
		total_dist = ego_car.position[0] - ego_car.start_x

		if ego_crashed or ego_off_road:
			ego_car.reward = -10.0
			ego_car.succeeded = False
			terminate
		elif total_dist >= GOAL_DIST:
			ego_car.reward = 15.0 + progress
			ego_car.succeeded = True
			terminate
		else:
			speed_norm = ego_car.metaDriveActor.speed_km_h / max(ego_car.metaDriveActor.max_speed_km_h, 1.0)
			# Forward progress + speed bonus, small penalty for moving backwards
			ego_car.reward = 0.5 * progress + 0.25 * speed_norm * (1.0 if progress >= 0 else -1.0)
			ego_car.succeeded = False
			ego_car.last_position = ego_car.position
			step_count += 1
			if step_count >= TERMINATE_TIME:
				terminate
			wait

# Ego spawns cleanly on a straight Town06 highway lane with randomized traffic ahead
ego_spawn_pt = (130 @ -244.5)
lane_group = network.laneGroupAt(ego_spawn_pt)
ego_lane = Uniform(*lane_group.lanes)
ego_pt = ego_lane.centerline.project(ego_spawn_pt)
ego = new Car at ego_pt, facing roadDirection

traffic_vehicles = []
num_traffic = 5 if globalParameters.hard_mode == 0 else 7
for i in range(num_traffic):
	lane_i = Uniform(*lane_group.lanes)
	x_i = Range(148.0, 240.0) if globalParameters.hard_mode == 0 else Range(144.0, 225.0)
	pt_i = lane_i.centerline.project((x_i @ -244.5))
	c_i = new Car at pt_i, facing roadDirection,
		with behavior ACC_MOBIL(i + 1, globalParameters.time_step, traffic_desired_speed, lane_i, traffic_politeness, traffic_safe_braking, traffic_accel_threshold, traffic_intervehicle)
	traffic_vehicles.append(c_i)

def true_dist(car1, car2):
	return car1._boundingPolygon.distance(car2._boundingPolygon)

for i in range(num_traffic):
	require true_dist(ego, traffic_vehicles[i]) > 6.0
	for j in range(i + 1, num_traffic):
		require true_dist(traffic_vehicles[i], traffic_vehicles[j]) > 4.0

require monitor SafeDrivingReward(ego, traffic_vehicles)
