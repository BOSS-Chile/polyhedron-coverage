import numpy as np

class Agent:
    def __init__(self, start_pos, speed, autonomy_time, view_radius):
        self.position = np.array(start_pos, dtype=float)
        self.speed = speed
        self.autonomy_time = autonomy_time
        self.view_radius = view_radius
        
        self.max_distance = self.speed * self.autonomy_time
        self.distance_traveled = 0.0
        
        # Keep track of the path for visualization
        self.path = [self.position.copy()]
        
    def move_to(self, new_pos, polyhedron):
        """
        Moves the agent to new_pos, updating distance traveled.
        Also interpolates along the path to update coverage continuously.
        Returns the actual distance moved (which might be less if max_distance is reached).
        """
        new_pos = np.array(new_pos, dtype=float)
        
        dist = np.linalg.norm(new_pos - self.position)
        if dist == 0:
            return 0.0
            
        # Check if we exceed autonomy
        if self.distance_traveled + dist > self.max_distance:
            # Move only as far as we can
            allowed_dist = self.max_distance - self.distance_traveled
            direction = (new_pos - self.position) / dist
            new_pos = self.position + direction * allowed_dist
            dist = allowed_dist
            
        # Update coverage along the path (interpolate)
        # Choose step size roughly half of view_radius so we don't skip voxels
        step_size = max(0.1, self.view_radius / 2.0)
        num_steps = int(np.ceil(dist / step_size))
        
        if num_steps > 0:
            for i in range(1, num_steps + 1):
                interp_pos = self.position + (new_pos - self.position) * (i / num_steps)
                polyhedron.update_coverage(interp_pos, self.view_radius)
                
        self.position = new_pos
        self.distance_traveled += dist
        self.path.append(self.position.copy())
        
        return dist

    def is_out_of_battery(self):
        return self.distance_traveled >= self.max_distance

    def reset(self, start_pos):
        self.position = np.array(start_pos, dtype=float)
        self.distance_traveled = 0.0
        self.path = [self.position.copy()]
