"""Multi-agent 3D planners for logistics target coverage."""

import numpy as np


class BasePlanner3D:
    def _check_must_return_home(self, agent, target, step_size, min_coverage):
        if agent.get_remaining_distance() <= agent.get_distance_to_home() + step_size * 2:
            return True
        if target.get_coverage_percentage() >= min_coverage:
            return True
        return False

    def _return_home(self, agent, target):
        dist_to_home = agent.get_distance_to_home()
        if dist_to_home < 0.1:
            return False
        direction = (agent.start_pos - agent.position) / dist_to_home
        step_size = min(0.5, dist_to_home)
        proposed_pos = agent.position + direction * step_size
        agent.move_to(proposed_pos, target)
        return True


def _random_direction_3d():
    phi = np.random.uniform(0, np.pi * 2)
    costheta = np.random.uniform(-1, 1)
    theta = np.arccos(costheta)
    return np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta),
    ])


class RandomWalkPlanner3D(BasePlanner3D):
    def __init__(self, num_agents, step_size=0.75):
        self.step_size = float(step_size)
        self.current_directions = [_random_direction_3d() for _ in range(num_agents)]

    def reset_for_target(self, target):
        self.current_directions = [_random_direction_3d() for _ in self.current_directions]

    def step(self, agents, target, min_coverage=1.0):
        any_moved = False
        for idx, agent in enumerate(agents):
            if agent.is_out_of_battery():
                continue
            if self._check_must_return_home(agent, target, self.step_size, min_coverage):
                any_moved = self._return_home(agent, target) or any_moved
                continue

            proposed_pos = agent.position + self.current_directions[idx] * self.step_size
            if target.contains_points(proposed_pos)[0]:
                agent.move_to(proposed_pos, target)
                any_moved = True
            else:
                for _ in range(12):
                    self.current_directions[idx] = _random_direction_3d()
                    proposed_pos = agent.position + self.current_directions[idx] * self.step_size
                    if target.contains_points(proposed_pos)[0]:
                        agent.move_to(proposed_pos, target)
                        any_moved = True
                        break
        return any_moved


class SweepingPlanner3D(BasePlanner3D):
    def __init__(self, bbox_min, bbox_max, sweep_spacing=1.0):
        self.sweep_spacing = float(sweep_spacing)
        self.waypoints = self._generate_waypoints(np.asarray(bbox_min), np.asarray(bbox_max))
        self.current_waypoint_idx = 0
        self.agent_targets = {}

    def _generate_waypoints(self, bbox_min, bbox_max):
        waypoints = []
        z_vals = np.arange(bbox_min[2], bbox_max[2], self.sweep_spacing)
        y_vals = np.arange(bbox_min[1], bbox_max[1], self.sweep_spacing)
        x_min, x_max = bbox_min[0], bbox_max[0]
        direction_x = 1
        direction_y = 1

        for z in z_vals:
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

    def reset_for_target(self, target):
        self.waypoints = self._generate_waypoints(target.bounds[0], target.bounds[1])
        self.current_waypoint_idx = 0
        self.agent_targets = {}

    def step(self, agents, target, min_coverage=1.0):
        any_moved = False
        for idx, agent in enumerate(agents):
            if agent.is_out_of_battery():
                continue
            if self._check_must_return_home(agent, target, 0.5, min_coverage):
                any_moved = self._return_home(agent, target) or any_moved
                continue

            if idx not in self.agent_targets or self.agent_targets[idx] is None:
                if self.current_waypoint_idx >= len(self.waypoints):
                    any_moved = self._return_home(agent, target) or any_moved
                    continue
                self.agent_targets[idx] = self.waypoints[self.current_waypoint_idx]
                self.current_waypoint_idx += 1

            target_pos = self.agent_targets[idx]
            direction = target_pos - agent.position
            dist_to_target = float(np.linalg.norm(direction))
            if dist_to_target < 0.1:
                self.agent_targets[idx] = None
                any_moved = True
                continue

            direction = direction / dist_to_target
            step_size = min(0.5, dist_to_target)
            proposed_pos = agent.position + direction * step_size
            if target.contains_points(proposed_pos)[0]:
                agent.move_to(proposed_pos, target)
                any_moved = True
            else:
                self.agent_targets[idx] = None
                any_moved = True
        return any_moved


class GreedyPlanner3D(BasePlanner3D):
    def __init__(self, step_size=0.9, num_samples=30):
        self.step_size = float(step_size)
        self.num_samples = int(num_samples)

    def reset_for_target(self, target):
        pass

    def step(self, agents, target, min_coverage=1.0):
        any_moved = False
        for agent in agents:
            if agent.is_out_of_battery():
                continue
            if self._check_must_return_home(agent, target, self.step_size, min_coverage):
                any_moved = self._return_home(agent, target) or any_moved
                continue

            uncovered = target.inside_voxel_points[~target.coverage_mask]
            if len(uncovered) == 0:
                any_moved = self._return_home(agent, target) or any_moved
                continue

            best_pos = None
            best_score = -1
            for _ in range(self.num_samples):
                proposed_pos = agent.position + _random_direction_3d() * self.step_size
                if not target.contains_points(proposed_pos)[0]:
                    continue
                distances_sq = np.sum((uncovered - proposed_pos) ** 2, axis=1)
                score = int(np.sum(distances_sq <= agent.view_radius ** 2))
                if score > best_score:
                    best_score = score
                    best_pos = proposed_pos

            if best_pos is not None:
                agent.move_to(best_pos, target)
                any_moved = True
            else:
                fallback = agent.position + _random_direction_3d() * (self.step_size * 0.2)
                if target.contains_points(fallback)[0]:
                    agent.move_to(fallback, target)
                    any_moved = True
        return any_moved
