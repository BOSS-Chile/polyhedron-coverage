"""
Multi-Site Logistics Simulation.

Trucks transport drone swarms between non-overlapping inspection polygons.
Compares Random Walk, Sweeping, and Greedy drone strategies.
Results are saved as animated GIFs in the output/ directory.
"""

import numpy as np
from polyhedron_coverage.logistics.logistics_env import World
from polyhedron_coverage.logistics.truck import Truck
from polyhedron_coverage.coverage2d.agent_2d import Agent2D
from polyhedron_coverage.coverage2d.planners_2d import GreedyPlanner2D, RandomWalkPlanner2D, SweepingPlanner2D
from polyhedron_coverage.logistics.logistics_simulate import run_logistics_simulation
from polyhedron_coverage.logistics.visualize_logistics import generate_logistics_gif


def main():
    print("Initializing Multi-Site Logistics Environment...")

    np.random.seed(42)
    world = World()
    world.generate_random_polygons(num_polygons=4, map_size=100, min_dist=25.0)
    print(f"Created {len(world.polygons)} non-overlapping polygons.")

    # ── Fleet settings ──────────────────────────────────────────────
    num_trucks = 2
    drones_per_truck = 2
    truck_speed = 3.0

    drone_speed = 2.0
    drone_autonomy_time = 40.0  # Fast deplete to force charging logic
    drone_view_radius = 2.0
    drone_charge_rate = 1.0

    min_coverage = 0.8
    min_deploy_battery_pct = 0.6

    def create_trucks(planner_type):
        trucks = []
        for _ in range(num_trucks):
            drones = [Agent2D(world.depot_pos, drone_speed, drone_autonomy_time,
                              drone_view_radius, drone_charge_rate)
                      for _ in range(drones_per_truck)]

            if planner_type == "greedy":
                planner = GreedyPlanner2D(step_size=1.0, num_samples=20)
            elif planner_type == "random":
                planner = RandomWalkPlanner2D(num_agents=drones_per_truck, step_size=0.5)
            elif planner_type == "sweeping":
                planner = SweepingPlanner2D(np.zeros(2), np.zeros(2),
                                            sweep_spacing=drone_view_radius * 1.5)
            else:
                raise ValueError(f"Unknown planner type: {planner_type}")

            trucks.append(Truck(world.depot_pos, truck_speed, drones, planner))
        return trucks

    # ---- Random Walk ----
    print(f"\n--- Running Logistics with {num_trucks} Trucks (Random Walk Swarms) ---")
    history_random = run_logistics_simulation(
        world, create_trucks("random"), dt=0.5, max_ticks=2000,
        min_deploy_battery_pct=min_deploy_battery_pct, min_coverage=min_coverage)
    generate_logistics_gif(world, history_random, "output/logistics_random.gif",
                           "Logistics: Random Walk", frames_to_skip=5)

    # ---- Sweeping ----
    print(f"\n--- Running Logistics with {num_trucks} Trucks (Sweeping Swarms) ---")
    for p in world.polygons:
        p.reset_coverage()
    history_sweep = run_logistics_simulation(
        world, create_trucks("sweeping"), dt=0.5, max_ticks=2000,
        min_deploy_battery_pct=min_deploy_battery_pct, min_coverage=min_coverage)
    generate_logistics_gif(world, history_sweep, "output/logistics_sweeping.gif",
                           "Logistics: Sweeping", frames_to_skip=5)

    # ---- Greedy ----
    print(f"\n--- Running Logistics with {num_trucks} Trucks (Greedy Swarms) ---")
    for p in world.polygons:
        p.reset_coverage()
    history_greedy = run_logistics_simulation(
        world, create_trucks("greedy"), dt=0.5, max_ticks=2000,
        min_deploy_battery_pct=min_deploy_battery_pct, min_coverage=min_coverage)
    generate_logistics_gif(world, history_greedy, "output/logistics_greedy.gif",
                           "Logistics: Greedy Search", frames_to_skip=5)

    print("\nDone. Macro-level GIFs saved to output/.")


if __name__ == "__main__":
    main()
