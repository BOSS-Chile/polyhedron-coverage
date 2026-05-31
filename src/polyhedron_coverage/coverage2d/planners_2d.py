import numpy as np

class BasePlanner2D:
    def step(self, agents, polygon):
        """
        Executes one step for all agents. Returns True if any agent moved.
        """
        raise NotImplementedError
        
    def _check_must_return_home(self, agent, polygon, step_size, min_coverage):
        if agent.get_remaining_distance() <= agent.get_distance_to_home() + step_size * 2:
            return True
        if polygon.get_coverage_percentage() >= min_coverage:
            return True
        return False
        
    def _return_home(self, agent, polygon):
        dist_to_home = agent.get_distance_to_home()
        if dist_to_home < 0.1:
            return False 
            
        direction = (agent.start_pos - agent.position) / dist_to_home
        step_size = min(0.5, dist_to_home)
        proposed_pos = agent.position + direction * step_size
        agent.move_to(proposed_pos, polygon)
        return True


class RandomWalkPlanner2D(BasePlanner2D):
    def __init__(self, num_agents, step_size=1.0):
        self.step_size = step_size
        self.current_directions = [self._random_direction() for _ in range(num_agents)]
        
    def _random_direction(self):
        phi = np.random.uniform(0, np.pi * 2)
        x = np.cos(phi)
        y = np.sin(phi)
        return np.array([x, y])
        
    def reset_for_polygon(self, polygon):
        self.current_directions = [self._random_direction() for _ in range(len(self.current_directions))]
        
    def step(self, agents, polygon, min_coverage=1.0):
        any_moved = False
        for idx, agent in enumerate(agents):
            if agent.is_out_of_battery(): continue
                
            if self._check_must_return_home(agent, polygon, self.step_size, min_coverage):
                if self._return_home(agent, polygon):
                    any_moved = True
                continue
                
            proposed_pos = agent.position + self.current_directions[idx] * self.step_size
            
            if polygon.contains_points(proposed_pos)[0]:
                agent.move_to(proposed_pos, polygon)
                any_moved = True
            else:
                for _ in range(10):
                    self.current_directions[idx] = self._random_direction()
                    proposed_pos = agent.position + self.current_directions[idx] * self.step_size
                    if polygon.contains_points(proposed_pos)[0]:
                        agent.move_to(proposed_pos, polygon)
                        any_moved = True
                        break
        return any_moved

class SweepingPlanner2D(BasePlanner2D):
    def __init__(self, bbox_min, bbox_max, sweep_spacing=1.0):
        self.sweep_spacing = sweep_spacing
        self.waypoints = self._generate_waypoints(bbox_min, bbox_max)
        self.current_waypoint_idx = 0
        self.agent_targets = {}
        
    def _generate_waypoints(self, bbox_min, bbox_max):
        waypoints = []
        y_vals = np.arange(bbox_min[1], bbox_max[1], self.sweep_spacing)
        x_min, x_max = bbox_min[0], bbox_max[0]
        
        direction_x = 1
        for y in y_vals:
            if direction_x == 1:
                waypoints.append(np.array([x_min, y]))
                waypoints.append(np.array([x_max, y]))
            else:
                waypoints.append(np.array([x_max, y]))
                waypoints.append(np.array([x_min, y]))
            direction_x *= -1
            
        return waypoints
        
    def reset_for_polygon(self, polygon):
        bbox_min = np.min(polygon.vertices, axis=0)
        bbox_max = np.max(polygon.vertices, axis=0)
        self.waypoints = self._generate_waypoints(bbox_min, bbox_max)
        self.current_waypoint_idx = 0
        self.agent_targets = {}
        
    def step(self, agents, polygon, min_coverage=1.0):
        any_moved = False
        for idx, agent in enumerate(agents):
            if agent.is_out_of_battery(): continue
                
            if self._check_must_return_home(agent, polygon, 0.5, min_coverage):
                if self._return_home(agent, polygon):
                    any_moved = True
                continue
                
            if idx not in self.agent_targets or self.agent_targets[idx] is None:
                if self.current_waypoint_idx >= len(self.waypoints):
                    if self._return_home(agent, polygon):
                        any_moved = True
                    continue
                else:
                    self.agent_targets[idx] = self.waypoints[self.current_waypoint_idx]
                    self.current_waypoint_idx += 1
            
            target = self.agent_targets[idx]
            direction = target - agent.position
            dist_to_target = np.linalg.norm(direction)
            
            if dist_to_target < 0.1:
                self.agent_targets[idx] = None
                any_moved = True
                continue
                
            direction = direction / dist_to_target
            step_size = min(0.5, dist_to_target)
            proposed_pos = agent.position + direction * step_size
            
            if polygon.contains_points(proposed_pos)[0]:
                agent.move_to(proposed_pos, polygon)
                any_moved = True
            else:
                self.agent_targets[idx] = None
                any_moved = True
                
        return any_moved


class GreedyPlanner2D(BasePlanner2D):
    def __init__(self, step_size=1.0, num_samples=30):
        self.step_size = step_size
        self.num_samples = num_samples
        
    def reset_for_polygon(self, polygon):
        pass

    def step(self, agents, polygon, min_coverage=1.0):
        any_moved = False
        
        for agent in agents:
            if agent.is_out_of_battery(): continue
                
            if self._check_must_return_home(agent, polygon, self.step_size, min_coverage):
                if self._return_home(agent, polygon):
                    any_moved = True
                continue
                
            best_pos = None
            best_score = -1
            
            uncovered = polygon.inside_grid_points[~polygon.coverage_mask]
            
            if len(uncovered) == 0:
                if self._return_home(agent, polygon):
                    any_moved = True
                continue
                
            for _ in range(self.num_samples):
                phi = np.random.uniform(0, np.pi * 2)
                direction = np.array([np.cos(phi), np.sin(phi)])
                
                proposed_pos = agent.position + direction * self.step_size
                
                if not polygon.contains_points(proposed_pos)[0]:
                    continue
                    
                distances_sq = np.sum((uncovered - proposed_pos)**2, axis=1)
                score = np.sum(distances_sq <= agent.view_radius**2)
                
                if score > best_score:
                    best_score = score
                    best_pos = proposed_pos
                    
            if best_pos is not None:
                agent.move_to(best_pos, polygon)
                any_moved = True
            else:
                phi = np.random.uniform(0, np.pi * 2)
                direction = np.array([np.cos(phi), np.sin(phi)])
                fallback = agent.position + direction * (self.step_size * 0.2)
                if polygon.contains_points(fallback)[0]:
                    agent.move_to(fallback, polygon)
                any_moved = True
                
        return any_moved
