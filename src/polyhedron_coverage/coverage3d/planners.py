import numpy as np

class BasePlanner:
    def step(self, agent, polyhedron):
        """
        Executes one step of movement for the agent.
        Should return True if moved, False if finished or out of battery.
        """
        raise NotImplementedError

class RandomWalkPlanner(BasePlanner):
    def __init__(self, step_size=1.0):
        self.step_size = step_size
        self.current_direction = self._random_direction()
        
    def _random_direction(self):
        phi = np.random.uniform(0, np.pi * 2)
        costheta = np.random.uniform(-1, 1)
        theta = np.arccos(costheta)
        x = np.sin(theta) * np.cos(phi)
        y = np.sin(theta) * np.sin(phi)
        z = np.cos(theta)
        return np.array([x, y, z])
        
    def step(self, agent, polyhedron):
        if agent.is_out_of_battery():
            return False
            
        proposed_pos = agent.position + self.current_direction * self.step_size
        
        # Check if proposed pos is inside
        if polyhedron.contains_points(proposed_pos)[0]:
            agent.move_to(proposed_pos, polyhedron)
        else:
            # Hit boundary, pick a new random direction (reflection-like)
            for _ in range(10): # Try 10 times to find a valid direction
                self.current_direction = self._random_direction()
                proposed_pos = agent.position + self.current_direction * self.step_size
                if polyhedron.contains_points(proposed_pos)[0]:
                    agent.move_to(proposed_pos, polyhedron)
                    break
        return True


class SweepingPlanner(BasePlanner):
    def __init__(self, bbox_min, bbox_max, sweep_spacing=1.0):
        """
        sweep_spacing: distance between sweeping lines. Usually ~ 1.5 * view_radius
        """
        self.sweep_spacing = sweep_spacing
        self.waypoints = self._generate_waypoints(bbox_min, bbox_max)
        self.current_waypoint_idx = 0
        
    def _generate_waypoints(self, bbox_min, bbox_max):
        waypoints = []
        z_vals = np.arange(bbox_min[2], bbox_max[2], self.sweep_spacing)
        y_vals = np.arange(bbox_min[1], bbox_max[1], self.sweep_spacing)
        
        x_min, x_max = bbox_min[0], bbox_max[0]
        
        direction_x = 1
        direction_y = 1
        
        for z in z_vals:
            # For each z-slice
            y_sweep = y_vals if direction_y == 1 else y_vals[::-1]
            for y in y_sweep:
                if direction_x == 1:
                    waypoints.append(np.array([x_min, y, z]))
                    waypoints.append(np.array([x_max, y, z]))
                else:
                    waypoints.append(np.array([x_max, y, z]))
                    waypoints.append(np.array([x_min, y, z]))
                direction_x *= -1
            direction_y *= -1
            
        return waypoints
        
    def step(self, agent, polyhedron):
        if agent.is_out_of_battery() or self.current_waypoint_idx >= len(self.waypoints):
            return False
            
        target = self.waypoints[self.current_waypoint_idx]
        
        direction = target - agent.position
        dist_to_target = np.linalg.norm(direction)
        
        if dist_to_target < 0.1:
            self.current_waypoint_idx += 1
            return True
            
        direction = direction / dist_to_target
        step_size = min(0.5, dist_to_target)
        proposed_pos = agent.position + direction * step_size
        
        if polyhedron.contains_points(proposed_pos)[0]:
            agent.move_to(proposed_pos, polyhedron)
        else:
            # Hit boundary (since waypoint is on bounding box)
            # This turns the agent around for the next sweeping pass
            self.current_waypoint_idx += 1
            
        return True


class GreedyPlanner(BasePlanner):
    def __init__(self, step_size=1.0, num_samples=30):
        self.step_size = step_size
        self.num_samples = num_samples
        
    def step(self, agent, polyhedron):
        if agent.is_out_of_battery():
            return False
            
        best_pos = None
        best_score = -1
        
        # Uncovered voxels
        uncovered_voxels = polyhedron.inside_voxel_points[~polyhedron.coverage_mask]
        
        if len(uncovered_voxels) == 0:
            return False # Fully covered
            
        for _ in range(self.num_samples):
            phi = np.random.uniform(0, np.pi * 2)
            costheta = np.random.uniform(-1, 1)
            theta = np.arccos(costheta)
            x = np.sin(theta) * np.cos(phi)
            y = np.sin(theta) * np.sin(phi)
            z = np.cos(theta)
            direction = np.array([x, y, z])
            
            proposed_pos = agent.position + direction * self.step_size
            
            if not polyhedron.contains_points(proposed_pos)[0]:
                continue
                
            # Score: how many uncovered voxels are within view_radius of proposed_pos?
            distances_sq = np.sum((uncovered_voxels - proposed_pos)**2, axis=1)
            score = np.sum(distances_sq <= agent.view_radius**2)
            
            if score > best_score:
                best_score = score
                best_pos = proposed_pos
                
        if best_pos is not None:
            agent.move_to(best_pos, polyhedron)
            return True
        else:
            # Stuck (e.g. corner), move slightly to a random valid position
            phi = np.random.uniform(0, np.pi * 2)
            costheta = np.random.uniform(-1, 1)
            theta = np.arccos(costheta)
            x = np.sin(theta) * np.cos(phi)
            y = np.sin(theta) * np.sin(phi)
            z = np.cos(theta)
            fallback = agent.position + np.array([x, y, z]) * (self.step_size * 0.2)
            if polyhedron.contains_points(fallback)[0]:
                agent.move_to(fallback, polyhedron)
            return True
