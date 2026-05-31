#!/usr/bin/env python3
"""3D cuboid-cell security patrol game simulation."""

import argparse
import os

import numpy as np

MPLCONFIGDIR = os.path.join(os.getcwd(), "output", ".matplotlib")
os.makedirs(MPLCONFIGDIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", MPLCONFIGDIR)
os.environ.setdefault("MPLBACKEND", "Agg")

from polyhedron_coverage.coverage3d.cube_tessellation import create_cube_tessellation
from polyhedron_coverage.security.attacker import AdaptiveAttacker, NO_ATTACK
from polyhedron_coverage.security.game_env_3d import SecurityGame3D
from polyhedron_coverage.security.strategies.greedy_defender import GreedyDefender
from polyhedron_coverage.security.strategies.maximin_defender import MaximinDefender
from polyhedron_coverage.security.strategies.random_defender import RandomDefender
from polyhedron_coverage.security.strategies.rl_defender import RLDefender
from polyhedron_coverage.security.visualize_security import (
    plot_profit_comparison,
    plot_rl_training,
    plot_visit_heatmap,
    print_summary,
)
from polyhedron_coverage.security.visualize_security_3d import (
    generate_security_patrol_gif,
    plot_security_world_3d,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=float, default=12.0, help="Cuboid width and depth.")
    parser.add_argument("--height", type=float, default=6.0, help="Cuboid height.")
    parser.add_argument(
        "--divisions",
        nargs=3,
        type=int,
        default=[3, 2, 1],
        metavar=("NX", "NY", "NZ"),
        help="Security target cells along x, y, and z.",
    )
    parser.add_argument("--days", type=int, default=60, help="Evaluation days per strategy.")
    parser.add_argument("--rl-episodes", type=int, default=500, help="RL training episodes.")
    parser.add_argument("--trucks", type=int, default=2, help="Number of patrol trucks.")
    parser.add_argument("--drones-per-truck", type=int, default=1)
    parser.add_argument("--truck-speed", type=float, default=3.0)
    parser.add_argument("--drone-view-radius", type=float, default=1.0)
    parser.add_argument("--coverage-time", type=float, default=7.0)
    parser.add_argument("--time-budget", type=float, default=42.0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output-dir", default=os.path.join("output", "security3d"))
    parser.add_argument("--asset-dir", default=None)
    parser.add_argument("--make-gif", dest="make_gif", action="store_true")
    parser.add_argument("--no-gif", dest="make_gif", action="store_false")
    parser.set_defaults(make_gif=False)
    return parser.parse_args()


def run_multi_day_game(game, defender, attacker, num_days):
    results = []
    game.reset_history()
    attacker.reset()

    for day in range(num_days):
        schedule = defender.select_schedule(game)
        coverage = game.execute_schedule(schedule)
        attack_cell = attacker.select_target(game, coverage)

        if attack_cell == NO_ATTACK:
            caught = False
            profit = 0.0
        else:
            catch_prob = coverage.get(attack_cell, 0.0)
            caught = bool(np.random.random() < catch_prob)
            profit = -float(game.penalties[attack_cell]) if caught else float(game.values[attack_cell])

        result = {
            "day": day,
            "schedule": schedule,
            "coverage": coverage,
            "attack_poly": attack_cell,
            "caught": caught,
            "profit": profit,
        }
        results.append(result)
        game.record_day(schedule, coverage, attack_cell, caught, profit)
        attacker.observe_day(coverage)
        defender.on_day_end(game, result)

    return results


def main():
    args = parse_args()
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    figure_dir = args.asset_dir or args.output_dir
    os.makedirs(figure_dir, exist_ok=True)

    tessellation = create_cube_tessellation(
        bounds=((0.0, 0.0, 0.0), (args.size, args.size, args.height)),
        divisions=tuple(args.divisions),
    )
    cell_count = len(tessellation["cells"])
    values = np.linspace(float(cell_count + 2), 3.0, cell_count)

    game = SecurityGame3D(
        tessellation=tessellation,
        values=values,
        penalties=values,
        truck_speed=args.truck_speed,
        num_trucks=args.trucks,
        drones_per_truck=args.drones_per_truck,
        drone_view_radius=args.drone_view_radius,
        time_budget=args.time_budget,
        coverage_time=args.coverage_time,
    )

    print("3D Security Patrol Game")
    print(f"Targets: {game.M} cuboid cells")
    print(f"Fleet capacity: {game.num_trucks} trucks x {game.max_polygons_per_route()} cells/truck")

    maximin = MaximinDefender()
    maximin.fit(game)
    rl_defender = RLDefender(num_episodes=args.rl_episodes)
    rl_defender.train(game)

    strategies = {
        "Greedy": GreedyDefender(),
        "Random": RandomDefender(),
        "MaxMin (LP)": maximin,
        "RL (REINFORCE)": rl_defender,
    }

    results = {}
    for name, defender in strategies.items():
        print(f"\n--- Evaluating {name} ---")
        results[name] = run_multi_day_game(
            game,
            defender,
            AdaptiveAttacker(warmup_days=min(10, max(1, args.days // 4))),
            args.days,
        )

    print_summary(results, game)

    plot_security_world_3d(
        game,
        maximin_probs=maximin.visit_probs,
        filename=os.path.join(figure_dir, "security3d_world.png"),
    )
    plot_profit_comparison(
        results,
        game,
        filename=os.path.join(args.output_dir, "security3d_profit.png"),
    )
    plot_visit_heatmap(
        results,
        game,
        filename=os.path.join(args.output_dir, "security3d_heatmap.png"),
    )
    plot_rl_training(
        rl_defender.training_rewards,
        filename=os.path.join(args.output_dir, "security3d_rl_training.png"),
    )

    if args.make_gif:
        schedule = maximin.select_schedule(game)
        generate_security_patrol_gif(
            game,
            schedule,
            filename=os.path.join(figure_dir, "security3d_patrol.gif"),
            title="3D security patrol: MaxMin schedule",
        )

    print("Done. 3D security outputs saved.")


if __name__ == "__main__":
    main()
