import numpy as np

class Agent2D:
    def __init__(self, start_pos, speed=1.0, autonomy_time=60.0, view_radius=2.0, charge_rate=2.0):
        self.start_pos = np.array(start_pos, dtype=float)
        self.position = self.start_pos.copy()
        
        self.speed = speed
        self.max_battery = autonomy_time * speed
        self.current_battery = self.max_battery
        self.view_radius = view_radius
        self.charge_rate = charge_rate  # Units of distance per tick
        
        self.distance_traveled = 0.0
        self.is_active = False # True when deployed, False when docked
        
        # Keep track of the path for visualization
        self.path = [self.position.copy()]
        
    def charge(self, dt):
        """Recharges battery while docked. dt is time step."""
        charge_amount = self.charge_rate * dt * self.speed
        self.current_battery = min(self.max_battery, self.current_battery + charge_amount)

    def move_to(self, new_pos, polygon=None):
        """
        Moves the agent to new_pos, updating distance traveled.
        Also interpolates along the path to update coverage continuously.
        Returns the actual distance moved.
        """
        if self.current_battery <= 0:
            return 0.0
            
        new_pos = np.array(new_pos, dtype=float)
        dist = np.linalg.norm(new_pos - self.position)
        
        if dist > self.current_battery:
            # Move only as far as battery allows
            direction = (new_pos - self.position) / dist
            new_pos = self.position + direction * self.current_battery
            dist = self.current_battery
            
        self.position = new_pos
        self.distance_traveled += dist
        self.current_battery -= dist
        self.path.append(self.position.copy())
        
        if polygon is not None:
            # Update coverage along the path
            step_size = max(0.1, self.view_radius / 2.0)
            num_steps = int(np.ceil(dist / step_size))
            if num_steps > 0:
                for i in range(1, num_steps + 1):
                    interp_pos = self.position + (new_pos - self.position) * (i / num_steps)
                    polygon.update_coverage(interp_pos, self.view_radius)
        
        return dist

    def get_distance_to_home(self):
        return np.linalg.norm(self.start_pos - self.position)
        
    def get_remaining_distance(self):
        return max(0.0, self.current_battery)

    def is_out_of_battery(self):
        return self.current_battery <= 0.0

    def reset(self):
        self.position = self.start_pos.copy()
        self.distance_traveled = 0.0
        self.path = [self.position.copy()]
