#!/usr/bin/env python3
"""Generate a 3D cube tessellation with cell-by-cell drone patrols."""

import argparse
import os

MPLCONFIGDIR = os.path.join(os.getcwd(), "output", ".matplotlib")
os.makedirs(MPLCONFIGDIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", MPLCONFIGDIR)
os.environ.setdefault("MPLBACKEND", "Agg")

from polyhedron_coverage.coverage3d.cube_tessellation import (
    allocate_cells,
    build_cube_patrol_routes,
    create_cube_tessellation,
    save_cube_tessellation_json,
)
from polyhedron_coverage.coverage3d.visualize_tessellation_3d import (
    generate_cube_patrol_gif,
    plot_cube_tessellation_patrol,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=float, default=12.0,
                        help="Cube width and depth.")
    parser.add_argument("--height", type=float, default=8.0,
                        help="Cube height.")
    parser.add_argument("--divisions", nargs=3, type=int, default=[4, 4, 3],
                        metavar=("NX", "NY", "NZ"),
                        help="Cells along x, y, and z.")
    parser.add_argument("--drones", type=int, default=3,
                        help="Number of drones.")
    parser.add_argument("--output-dir", default=os.path.join("output", "cube_3d"),
                        help="Directory for generated JSON and default figures.")
    parser.add_argument("--asset-dir", default=None,
                        help="Optional directory for README-ready PNG/GIF assets.")
    parser.add_argument("--make-gif", dest="make_gif", action="store_true")
    parser.add_argument("--no-gif", dest="make_gif", action="store_false")
    parser.set_defaults(make_gif=False)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    figure_dir = args.asset_dir or args.output_dir
    os.makedirs(figure_dir, exist_ok=True)

    bounds = ((0.0, 0.0, 0.0), (args.size, args.size, args.height))
    tessellation = create_cube_tessellation(bounds=bounds, divisions=tuple(args.divisions))
    cells = tessellation["cells"]
    allocations = allocate_cells(cells, args.drones)
    routes = build_cube_patrol_routes(tessellation, allocations)

    base = tessellation["base_location"]
    print("Cube tessellation: {} cells, {} drones".format(len(cells), args.drones))
    print("Floor charging base: ({:.2f}, {:.2f}, {:.2f})".format(base[0], base[1], base[2]))

    json_file = os.path.join(args.output_dir, "cube_3d_tessellation.json")
    save_cube_tessellation_json(tessellation, allocations, routes, json_file)

    png_file = os.path.join(figure_dir, "cube_3d_tessellation.png")
    plot_cube_tessellation_patrol(
        tessellation,
        allocations,
        routes,
        png_file,
        title="3D cube tessellation: {} cells, {} drones".format(len(cells), args.drones),
    )
    print("Wrote {} and {}".format(json_file, png_file))

    if args.make_gif:
        gif_file = os.path.join(figure_dir, "cube_3d_patrol.gif")
        generate_cube_patrol_gif(
            tessellation,
            allocations,
            routes,
            gif_file,
            title="3D cube cell-by-cell patrol",
        )
        print("Wrote {}".format(gif_file))


if __name__ == "__main__":
    main()
