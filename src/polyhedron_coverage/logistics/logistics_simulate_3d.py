"""Simulation loop for 3D carrier-and-drone logistics coverage."""

import numpy as np


def run_logistics_simulation_3d(
    world,
    trucks,
    dt=0.5,
    max_ticks=2000,
    min_deploy_battery_pct=0.5,
    min_coverage=0.8,
):
    history = []
    assigned_targets = [False] * len(world.targets)

    def all_done():
        return all(truck.state == "FINISHED" for truck in trucks)

    def nearest_unassigned(truck_pos):
        best_dist = float("inf")
        best_idx = -1
        for idx, target in enumerate(world.targets):
            if assigned_targets[idx]:
                continue
            dist = float(np.linalg.norm(target.centroid - truck_pos))
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        return best_idx

    for tick in range(max_ticks):
        state = {
            "trucks": [],
            "drones": [],
            "targets": [target.coverage_mask.copy() for target in world.targets],
            "target_pct": [target.get_coverage_percentage() for target in world.targets],
        }
        for truck in trucks:
            state["trucks"].append(
                {
                    "pos": truck.position.copy(),
                    "state": truck.state,
                    "target_idx": truck.target_idx,
                }
            )
            for drone in truck.drones:
                state["drones"].append(
                    {
                        "pos": drone.position.copy(),
                        "is_active": drone.is_active,
                        "battery": drone.current_battery,
                    }
                )
        history.append(state)

        if all_done():
            break

        for truck in trucks:
            if truck.state == "IDLE":
                next_idx = nearest_unassigned(truck.position)
                if next_idx != -1:
                    assigned_targets[next_idx] = True
                    truck.assign_target(world.targets[next_idx], next_idx)
                else:
                    truck.state = "FINISHED"

            if truck.state in ["DRIVING", "WAITING_FOR_CHARGE"]:
                truck.step(dt, min_deploy_battery_pct)

            elif truck.state == "DEPLOYING":
                active_drones = [drone for drone in truck.drones if drone.is_active]
                all_home = True
                for drone in active_drones:
                    if np.linalg.norm(drone.position - truck.position) > 0.5:
                        all_home = False
                        break

                target_done = truck.target.get_coverage_percentage() >= min_coverage
                has_flown = any(drone.distance_traveled > 1.0 for drone in active_drones)
                if all_home and active_drones and (has_flown or target_done):
                    for drone in truck.drones:
                        drone.is_active = False
                    truck.state = "IDLE"
                    truck.target = None
                    truck.target_idx = -1
                    continue

                if truck.planner:
                    truck.planner.step(active_drones, truck.target, min_coverage=min_coverage)

    return history
