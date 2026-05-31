"""Rechargeable 3D drone agent for logistics simulations."""

import numpy as np


class Agent3D:
    def __init__(self, start_pos, speed=1.0, autonomy_time=60.0, view_radius=1.0, charge_rate=2.0):
        self.start_pos = np.array(start_pos, dtype=float)
        self.position = self.start_pos.copy()
        self.speed = float(speed)
        self.max_battery = float(autonomy_time) * self.speed
        self.current_battery = self.max_battery
        self.view_radius = float(view_radius)
        self.charge_rate = float(charge_rate)
        self.distance_traveled = 0.0
        self.is_active = False
        self.path = [self.position.copy()]

    def charge(self, dt):
        charge_amount = self.charge_rate * dt * self.speed
        self.current_battery = min(self.max_battery, self.current_battery + charge_amount)

    def move_to(self, new_pos, target=None):
        if self.current_battery <= 0:
            return 0.0

        start = self.position.copy()
        new_pos = np.array(new_pos, dtype=float)
        dist = float(np.linalg.norm(new_pos - start))
        if dist == 0.0:
            return 0.0

        if dist > self.current_battery:
            direction = (new_pos - start) / dist
            new_pos = start + direction * self.current_battery
            dist = float(self.current_battery)

        if target is not None:
            step_size = max(0.1, self.view_radius / 2.0)
            num_steps = int(np.ceil(dist / step_size))
            for i in range(1, num_steps + 1):
                interp_pos = start + (new_pos - start) * (i / num_steps)
                target.update_coverage(interp_pos, self.view_radius)

        self.position = new_pos
        self.distance_traveled += dist
        self.current_battery -= dist
        self.path.append(self.position.copy())
        return dist

    def get_distance_to_home(self):
        return float(np.linalg.norm(self.start_pos - self.position))

    def get_remaining_distance(self):
        return max(0.0, float(self.current_battery))

    def is_out_of_battery(self):
        return self.current_battery <= 0.0

    def reset(self):
        self.position = self.start_pos.copy()
        self.distance_traveled = 0.0
        self.current_battery = self.max_battery
        self.is_active = False
        self.path = [self.position.copy()]
