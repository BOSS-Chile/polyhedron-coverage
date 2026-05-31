"""
2D Multi-Agent Coverage Path Planning Simulation.

Deploys a configurable swarm of drones on an irregular convex polygon
and compares Random Walk, Sweeping, and Greedy planners. Results are
saved as animated GIFs in the output/ directory.
"""

import numpy as np
from polyhedron_coverage.coverage2d.polygon_2d import ConvexPolygon2D
from polyhedron_coverage.coverage2d.agent_2d import Agent2D
from polyhedron_coverage.coverage2d.planners_2d import RandomWalkPlanner2D, SweepingPlanner2D, GreedyPlanner2D
from polyhedron_coverage.coverage2d.simulate_2d import run_simulation_2d
from polyhedron_coverage.coverage2d.visualize_2d import generate_coverage_gif


def create_irregular_convex_polygon(num_points=12, radius=20):
    """Generate random vertices whose convex hull forms an irregular zone."""
    phi = np.random.uniform(0, np.pi * 2, num_points)
    r = radius * np.random.uniform(0.5, 1.0, num_points)
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    return np.vstack((x, y)).T


def main():
    print("Initializing Multi-Agent 2D Environment...")

    # Irregular polygon
    np.random.seed(42)  # For reproducible random polygon
    vertices = create_irregular_convex_polygon()

    polygon = ConvexPolygon2D(vertices, grid_resolution=0.5)
    print(f"Irregular 2D Polygon created. Area points: {len(polygon.inside_grid_points)}")

    # ── Swarm settings ──────────────────────────────────────────────
    num_drones = 3
    agent_speed = 2.0
    agent_autonomy_time = 60.0   # Max distance = 120 units
    agent_view_radius = 2.0
    min_coverage = 0.8           # 80 % target
    start_pos = np.array([0, 0])

    def create_swarm():
        return [Agent2D(start_pos, agent_speed, agent_autonomy_time, agent_view_radius)
                for _ in range(num_drones)]

    # ---- 1. Random Walk ----
    print(f"\n--- Running 2D Random Walk ({num_drones} drones) ---")
    swarm_random = create_swarm()
    planner_random = RandomWalkPlanner2D(num_agents=num_drones, step_size=0.5)
    hist_random = run_simulation_2d(swarm_random, polygon, planner_random, min_coverage=min_coverage)
    print(f"Final Coverage: {hist_random[-1]['coverage_percent']*100:.2f}%")
    generate_coverage_gif(polygon, hist_random, "output/random_walk_2d.gif",
                          "Random Walk Swarm", frames_to_skip=2)

    # ---- 2. Sweeping ----
    print(f"\n--- Running 2D Sweeping ({num_drones} drones) ---")
    polygon.reset_coverage()
    swarm_sweep = create_swarm()
    min_b = np.min(polygon.vertices, axis=0)
    max_b = np.max(polygon.vertices, axis=0)
    planner_sweep = SweepingPlanner2D(min_b, max_b, sweep_spacing=agent_view_radius * 1.5)
    hist_sweep = run_simulation_2d(swarm_sweep, polygon, planner_sweep, min_coverage=min_coverage)
    print(f"Final Coverage: {hist_sweep[-1]['coverage_percent']*100:.2f}%")
    generate_coverage_gif(polygon, hist_sweep, "output/sweeping_2d.gif",
                          "Sweeping Swarm", frames_to_skip=2)

    # ---- 3. Greedy ----
    print(f"\n--- Running 2D Greedy ({num_drones} drones) ---")
    polygon.reset_coverage()
    swarm_greedy = create_swarm()
    planner_greedy = GreedyPlanner2D(step_size=1.0, num_samples=20)
    hist_greedy = run_simulation_2d(swarm_greedy, polygon, planner_greedy, min_coverage=min_coverage)
    print(f"Final Coverage: {hist_greedy[-1]['coverage_percent']*100:.2f}%")
    generate_coverage_gif(polygon, hist_greedy, "output/greedy_2d.gif",
                          "Greedy Search Swarm", frames_to_skip=2)

    print("\nDone. Multi-agent GIFs saved to output/.")


if __name__ == "__main__":
    main()
