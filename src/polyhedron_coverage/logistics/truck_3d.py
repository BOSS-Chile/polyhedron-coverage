"""3D carrier vehicle for logistics simulations."""

import numpy as np


class Truck3D:
    def __init__(self, start_pos, speed, drones, planner=None):
        self.position = np.array(start_pos, dtype=float)
        self.speed = float(speed)
        self.drones = drones
        self.planner = planner
        self.state = "IDLE"
        self.target = None
        self.target_idx = -1

        for drone in self.drones:
            drone.position = self.position.copy()
            drone.start_pos = self.position.copy()
            drone.is_active = False

    def assign_target(self, target, idx):
        self.target = target
        self.target_idx = idx
        self.state = "DRIVING"

    def step(self, dt, min_deploy_battery_pct=0.5):
        for drone in self.drones:
            if not drone.is_active:
                drone.charge(dt)
                if self.state in ["IDLE", "DRIVING", "WAITING_FOR_CHARGE"]:
                    drone.position = self.position.copy()
                    drone.start_pos = self.position.copy()

        if self.state == "DRIVING" and self.target is not None:
            target_pos = self.target.centroid
            direction = target_pos - self.position
            dist = float(np.linalg.norm(direction))
            if dist <= self.speed * dt:
                self.position = target_pos.copy()
                self.state = "WAITING_FOR_CHARGE"
            elif dist > 0:
                self.position += (direction / dist) * self.speed * dt

        elif self.state == "WAITING_FOR_CHARGE":
            all_ready = all(
                drone.current_battery >= drone.max_battery * min_deploy_battery_pct
                for drone in self.drones
            )
            if all_ready:
                self.state = "DEPLOYING"
                if self.planner and self.target:
                    self.planner.reset_for_target(self.target)
                for drone in self.drones:
                    drone.is_active = True
                    drone.start_pos = self.position.copy()
                    drone.distance_traveled = 0.0
                    drone.path = [drone.position.copy()]
