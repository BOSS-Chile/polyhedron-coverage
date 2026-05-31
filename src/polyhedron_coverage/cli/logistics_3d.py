#!/usr/bin/env python3
"""3D multi-site logistics simulation over cuboid targets."""

import argparse
import os

import numpy as np

MPLCONFIGDIR = os.path.join(os.getcwd(), "output", ".matplotlib")
os.makedirs(MPLCONFIGDIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", MPLCONFIGDIR)
os.environ.setdefault("MPLBACKEND", "Agg")

from polyhedron_coverage.logistics.drone_3d import Agent3D
from polyhedron_coverage.logistics.logistics_env_3d import World3D
from polyhedron_coverage.logistics.logistics_simulate_3d import run_logistics_simulation_3d
from polyhedron_coverage.logistics.planners_3d import GreedyPlanner3D, RandomWalkPlanner3D, SweepingPlanner3D
from polyhedron_coverage.logistics.truck_3d import Truck3D
from polyhedron_coverage.logistics.visualize_logistics_3d import generate_logistics_3d_gif, plot_logistics_3d


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=int, default=4, help="Number of cuboid target cells.")
    parser.add_argument("--size", type=float, default=12.0, help="Tessellation width and depth.")
    parser.add_argument("--height", type=float, default=6.0, help="Tessellation height.")
    parser.add_argument(
        "--divisions",
        nargs=3,
        type=int,
        default=[3, 3, 2],
        metavar=("NX", "NY", "NZ"),
        help="Available cuboid cells along x, y, and z.",
    )
    parser.add_argument(
        "--strategy",
        choices=["all", "random", "sweeping", "greedy"],
        default="all",
        help="Drone coverage strategy to run.",
    )
    parser.add_argument("--trucks", type=int, default=2)
    parser.add_argument("--drones-per-truck", type=int, default=2)
    parser.add_argument("--truck-speed", type=float, default=3.0)
    parser.add_argument("--drone-speed", type=float, default=2.0)
    parser.add_argument("--drone-autonomy-time", type=float, default=45.0)
    parser.add_argument("--drone-view-radius", type=float, default=1.1)
    parser.add_argument("--drone-charge-rate", type=float, default=1.0)
    parser.add_argument("--voxel-resolution", type=float, default=0.75)
    parser.add_argument("--min-coverage", type=float, default=0.75)
    parser.add_argument("--max-ticks", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--output-dir", default=os.path.join("output", "logistics3d"))
    parser.add_argument("--asset-dir", default=None)
    parser.add_argument("--make-gif", dest="make_gif", action="store_true")
    parser.add_argument("--no-gif", dest="make_gif", action="store_false")
    parser.set_defaults(make_gif=False)
    return parser.parse_args()


def create_world(args):
    world = World3D()
    world.generate_tessellated_targets(
        num_targets=args.targets,
        bounds=((0.0, 0.0, 0.0), (args.size, args.size, args.height)),
        divisions=tuple(args.divisions),
        voxel_resolution=args.voxel_resolution,
    )
    return world


def create_trucks(world, args, strategy):
    trucks = []
    for _ in range(args.trucks):
        drones = [
            Agent3D(
                world.depot_pos,
                speed=args.drone_speed,
                autonomy_time=args.drone_autonomy_time,
                view_radius=args.drone_view_radius,
                charge_rate=args.drone_charge_rate,
            )
            for _ in range(args.drones_per_truck)
        ]

        if strategy == "greedy":
            planner = GreedyPlanner3D(step_size=0.9, num_samples=24)
        elif strategy == "random":
            planner = RandomWalkPlanner3D(num_agents=args.drones_per_truck, step_size=0.65)
        elif strategy == "sweeping":
            planner = SweepingPlanner3D(
                np.zeros(3),
                np.ones(3),
                sweep_spacing=args.drone_view_radius * 1.5,
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        trucks.append(Truck3D(world.depot_pos, args.truck_speed, drones, planner))
    return trucks


def main():
    args = parse_args()
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    figure_dir = args.asset_dir or args.output_dir
    os.makedirs(figure_dir, exist_ok=True)

    strategies = ["random", "sweeping", "greedy"] if args.strategy == "all" else [args.strategy]
    for strategy in strategies:
        print(f"\n--- Running 3D logistics with {strategy} swarms ---")
        world = create_world(args)
        trucks = create_trucks(world, args, strategy)
        history = run_logistics_simulation_3d(
            world,
            trucks,
            dt=0.5,
            max_ticks=args.max_ticks,
            min_deploy_battery_pct=0.6,
            min_coverage=args.min_coverage,
        )
        png_file = os.path.join(figure_dir, f"logistics_3d_{strategy}.png")
        plot_logistics_3d(
            world,
            history,
            png_file,
            title=f"3D logistics: {strategy}",
        )
        if args.make_gif:
            gif_file = os.path.join(figure_dir, f"logistics_3d_{strategy}.gif")
            generate_logistics_3d_gif(
                world,
                history,
                gif_file,
                title=f"3D logistics: {strategy}",
                frames_to_skip=5,
            )
        final = history[-1]["target_pct"] if history else []
        print("Final target coverage:", ", ".join(f"{pct:.2f}" for pct in final))

    print("Done. 3D logistics outputs saved.")


if __name__ == "__main__":
    main()
