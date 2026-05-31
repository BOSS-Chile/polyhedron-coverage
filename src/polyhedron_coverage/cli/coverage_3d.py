"""
3D Coverage Path Planning Simulation.

Compares Random Walk, Sweeping, and Greedy planners inside
a convex polyhedron and outputs static trajectory plots plus a
coverage-comparison chart to the output/ directory.
"""

import numpy as np
import matplotlib.pyplot as plt
from polyhedron_coverage.coverage3d.polyhedron import ConvexPolyhedron
from polyhedron_coverage.coverage3d.agent import Agent
from polyhedron_coverage.coverage3d.planners import RandomWalkPlanner, SweepingPlanner, GreedyPlanner
from polyhedron_coverage.coverage3d.simulate import run_simulation
from polyhedron_coverage.coverage3d.visualize import plot_polyhedron_and_path, plot_coverage_comparison


def main():
    print("Initializing environment...")

    # Define a simple bounding box polyhedron for predictable sweeping,
    # or you can replace it with any convex hull vertices.
    vertices = np.array([
        [-5, -5, -5],
        [5, -5, -5],
        [5, 5, -5],
        [-5, 5, -5],
        [-5, -5, 5],
        [5, -5, 5],
        [5, 5, 5],
        [-5, 5, 5]
    ])

    polyhedron = ConvexPolyhedron(vertices, voxel_resolution=0.5)
    print(f"Polyhedron created. Interior voxels tracking coverage: {len(polyhedron.inside_voxel_points)}")

    agent_speed = 2.0
    agent_autonomy_time = 150.0  # Max distance = 300 units
    agent_view_radius = 2.0
    start_pos = np.array([0, 0, 0])

    # ---- Random Walk ----
    print("\n--- Running Random Walk Planner ---")
    agent_random = Agent(start_pos, agent_speed, agent_autonomy_time, agent_view_radius)
    planner_random = RandomWalkPlanner(step_size=0.5)
    hist_random = run_simulation(agent_random, polyhedron, planner_random)
    print(f"Random Walk Final Coverage: {hist_random[-1][1]*100:.2f}%")
    plot_polyhedron_and_path(polyhedron, agent_random.path, title="Random Walk Path",
                            filename="output/random_walk_path.png")

    # ---- Sweeping ----
    print("\n--- Running Sweeping Planner ---")
    polyhedron.reset_coverage()
    agent_sweep = Agent(start_pos, agent_speed, agent_autonomy_time, agent_view_radius)
    min_b = np.min(polyhedron.vertices, axis=0)
    max_b = np.max(polyhedron.vertices, axis=0)
    planner_sweep = SweepingPlanner(min_b, max_b, sweep_spacing=agent_view_radius * 1.5)
    hist_sweep = run_simulation(agent_sweep, polyhedron, planner_sweep)
    print(f"Sweeping Final Coverage: {hist_sweep[-1][1]*100:.2f}%")
    plot_polyhedron_and_path(polyhedron, agent_sweep.path, title="Sweeping Path",
                            filename="output/sweeping_path.png")

    # ---- Greedy ----
    print("\n--- Running Greedy Planner ---")
    polyhedron.reset_coverage()
    agent_greedy = Agent(start_pos, agent_speed, agent_autonomy_time, agent_view_radius)
    planner_greedy = GreedyPlanner(step_size=1.0, num_samples=30)
    hist_greedy = run_simulation(agent_greedy, polyhedron, planner_greedy)
    print(f"Greedy Final Coverage: {hist_greedy[-1][1]*100:.2f}%")
    plot_polyhedron_and_path(polyhedron, agent_greedy.path, title="Greedy Search Path",
                            filename="output/greedy_search_path.png")

    # ---- Comparison ----
    print("\nPlotting comparisons...")
    plot_coverage_comparison(
        [hist_random, hist_sweep, hist_greedy],
        ["Random Walk", "Sweeping", "Greedy"],
        filename="output/coverage_comparison.png"
    )

    print("Done. Check the output/ directory for results.")


if __name__ == "__main__":
    main()
