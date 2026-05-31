#!/usr/bin/env python3
"""Generate Santiago 2D hex tessellations, allocations, and patrol figures."""

import argparse
import json
import os

MPLCONFIGDIR = os.path.join(os.getcwd(), "output", ".matplotlib")
os.makedirs(MPLCONFIGDIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", MPLCONFIGDIR)
os.environ.setdefault("MPLBACKEND", "Agg")

from polyhedron_coverage.coverage2d.hex_tessellation import tessellate_graph, tessellation_to_json_dict
from polyhedron_coverage.coverage2d.patrol_allocation import (
    allocate_hexagons,
    build_patrol_routes,
    routes_to_json_dict,
)
from polyhedron_coverage.coverage2d.santiago import default_santiago_graph_path, load_santiago_graph
from polyhedron_coverage.coverage2d.visualize_tessellation import (
    generate_patrol_gif,
    plot_tessellation_patrol,
    plot_tessellation_size_comparison,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--targets",
        nargs="+",
        type=int,
        default=[50, 100, 250],
        help="Target non-empty hexagon counts.",
    )
    parser.add_argument("--drones", type=int, default=3, help="Number of patrol drones.")
    parser.add_argument(
        "--data",
        default=default_santiago_graph_path(),
        help="Path to the bundled Santiago graph JSON.",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join("output", "santiago_2d"),
        help="Directory for generated JSON and default figures.",
    )
    parser.add_argument(
        "--asset-dir",
        default=None,
        help="Optional directory for README-ready PNG/GIF assets.",
    )
    parser.add_argument("--make-gif", dest="make_gif", action="store_true")
    parser.add_argument("--no-gif", dest="make_gif", action="store_false")
    parser.set_defaults(make_gif=False)
    return parser.parse_args()


def write_result_json(filename, graph, target, tessellation, allocations, routes):
    payload = tessellation_to_json_dict(tessellation)
    payload["graph"] = {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
    }
    payload["allocation"] = {
        str(drone): list(hex_ids)
        for drone, hex_ids in allocations.items()
    }
    payload["routes"] = routes_to_json_dict(routes)
    payload["target"] = target

    with open(filename, "w") as handle:
        json.dump(payload, handle, indent=2)


def select_gif_result(results):
    for result in results:
        if result[0] == 100:
            return result
    return results[len(results) // 2]


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    figure_dir = args.asset_dir or args.output_dir
    os.makedirs(figure_dir, exist_ok=True)

    graph = load_santiago_graph(args.data)
    print("Loaded Santiago graph: {} nodes, {} edges".format(
        graph.number_of_nodes(), graph.number_of_edges()))

    results = []
    for target in args.targets:
        print("Creating target {} hex tessellation...".format(target))
        tessellation = tessellate_graph(graph, target_hexagons=target, pos_attrs=("lon", "lat"))
        hex_data = tessellation["hexagons"]
        allocations = allocate_hexagons(hex_data, args.drones)
        routes = build_patrol_routes(hex_data, allocations)

        json_file = os.path.join(args.output_dir, "santiago_hex_{}.json".format(target))
        write_result_json(json_file, graph, target, tessellation, allocations, routes)

        image_file = os.path.join(figure_dir, "santiago_hex_{}.png".format(target))
        title = "Santiago bus graph: target {} / actual {} hex cells".format(
            target, tessellation["actual_hexagons"])
        plot_tessellation_patrol(
            graph,
            tessellation,
            allocations,
            routes,
            image_file,
            title=title,
            pos_attrs=("lon", "lat"),
        )

        results.append((target, tessellation, allocations, routes))
        print("  wrote {} and {}".format(json_file, image_file))

    comparison_file = os.path.join(figure_dir, "santiago_tessellation_sizes.png")
    plot_tessellation_size_comparison(graph, results, comparison_file, pos_attrs=("lon", "lat"))
    print("Wrote {}".format(comparison_file))

    if args.make_gif and results:
        target, tessellation, allocations, routes = select_gif_result(results)
        gif_file = os.path.join(figure_dir, "santiago_patrol_{}.gif".format(target))
        generate_patrol_gif(
            graph,
            tessellation,
            allocations,
            routes,
            gif_file,
            title="Santiago drone patrol: {} hex cells".format(tessellation["actual_hexagons"]),
            pos_attrs=("lon", "lat"),
        )
        print("Wrote {}".format(gif_file))


if __name__ == "__main__":
    main()
