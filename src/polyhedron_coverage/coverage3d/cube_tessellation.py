"""Cube-space tessellation and cell-by-cell drone patrol routing."""

from collections import deque
import json
import math


def create_cube_tessellation(bounds=((0.0, 0.0, 0.0), (12.0, 12.0, 8.0)),
                             divisions=(4, 4, 3)):
    """Split a cuboid volume into face-adjacent cuboid cells."""
    if len(bounds) != 2:
        raise ValueError("bounds must be ((min_x, min_y, min_z), (max_x, max_y, max_z))")
    if len(divisions) != 3 or any(value < 1 for value in divisions):
        raise ValueError("divisions must contain three positive integers")

    min_bounds = tuple(float(value) for value in bounds[0])
    max_bounds = tuple(float(value) for value in bounds[1])
    nx, ny, nz = [int(value) for value in divisions]
    dx = (max_bounds[0] - min_bounds[0]) / float(nx)
    dy = (max_bounds[1] - min_bounds[1]) / float(ny)
    dz = (max_bounds[2] - min_bounds[2]) / float(nz)
    if dx <= 0 or dy <= 0 or dz <= 0:
        raise ValueError("bounds must define positive volume")

    cells = {}
    index_to_id = {}
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                cell_id = "cell_{}_{}_{}".format(i, j, k)
                cell_min = (
                    min_bounds[0] + i * dx,
                    min_bounds[1] + j * dy,
                    min_bounds[2] + k * dz,
                )
                cell_max = (
                    min_bounds[0] + (i + 1) * dx,
                    min_bounds[1] + (j + 1) * dy,
                    min_bounds[2] + (k + 1) * dz,
                )
                cells[cell_id] = {
                    "index": (i, j, k),
                    "bounds": (cell_min, cell_max),
                    "centroid": (
                        (cell_min[0] + cell_max[0]) / 2.0,
                        (cell_min[1] + cell_max[1]) / 2.0,
                        (cell_min[2] + cell_max[2]) / 2.0,
                    ),
                    "vertices": cuboid_vertices(cell_min, cell_max),
                    "neighbors": [],
                }
                index_to_id[(i, j, k)] = cell_id

    offsets = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    for cell_id, cell in cells.items():
        i, j, k = cell["index"]
        neighbors = []
        for di, dj, dk in offsets:
            neighbor_id = index_to_id.get((i + di, j + dj, k + dk))
            if neighbor_id is not None:
                neighbors.append(neighbor_id)
        cell["neighbors"] = sorted(neighbors)

    base_location = (
        (min_bounds[0] + max_bounds[0]) / 2.0,
        (min_bounds[1] + max_bounds[1]) / 2.0,
        min_bounds[2],
    )
    base_cell = closest_cell(cells, base_location, floor_only=True)

    return {
        "bounds": (min_bounds, max_bounds),
        "divisions": (nx, ny, nz),
        "cells": cells,
        "base_location": base_location,
        "base_cell": base_cell,
    }


def cuboid_vertices(cell_min, cell_max):
    x0, y0, z0 = cell_min
    x1, y1, z1 = cell_max
    return [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]


def closest_cell(cells, point, floor_only=False):
    px, py, pz = point
    candidates = cells.items()
    if floor_only:
        min_k = min(cell["index"][2] for cell in cells.values())
        candidates = [(cell_id, cell) for cell_id, cell in cells.items()
                      if cell["index"][2] == min_k]

    return min(
        candidates,
        key=lambda item: (
            (item[1]["centroid"][0] - px) ** 2 +
            (item[1]["centroid"][1] - py) ** 2 +
            (item[1]["centroid"][2] - pz) ** 2,
            item[0],
        ),
    )[0]


def allocate_cells(cells, num_drones):
    """Assign cells round-robin by layer, row, and column."""
    if num_drones < 1:
        raise ValueError("num_drones must be positive")
    allocations = {drone: [] for drone in range(num_drones)}
    ordered = sorted(
        cells,
        key=lambda cell_id: (
            cells[cell_id]["index"][2],
            cells[cell_id]["index"][1],
            cells[cell_id]["index"][0],
            cell_id,
        ),
    )
    for idx, cell_id in enumerate(ordered):
        allocations[idx % num_drones].append(cell_id)
    return allocations


def allocations_cover_cells(cells, allocations):
    assigned = []
    for cell_ids in allocations.values():
        assigned.extend(cell_ids)
    return sorted(assigned) == sorted(cells.keys()) and len(assigned) == len(set(assigned))


def internal_cell_patrol_waypoints(cell, scale=0.55):
    """Return 3D patrol points strictly inside one cuboid cell."""
    (x0, y0, z0), (x1, y1, z1) = cell["bounds"]
    cx, cy, cz = cell["centroid"]
    hx = (x1 - x0) * scale / 2.0
    hy = (y1 - y0) * scale / 2.0
    hz = (z1 - z0) * scale / 2.0
    return [
        (cx, cy, cz),
        (cx - hx, cy - hy, cz - hz),
        (cx + hx, cy - hy, cz - hz),
        (cx + hx, cy + hy, cz),
        (cx - hx, cy + hy, cz),
        (cx - hx, cy - hy, cz + hz),
        (cx + hx, cy - hy, cz + hz),
        (cx + hx, cy + hy, cz + hz),
        (cx - hx, cy + hy, cz + hz),
        (cx, cy, cz),
    ]


def adjacency_path(cells, start_cell, end_cell):
    if start_cell == end_cell:
        return [start_cell]
    queue = deque([start_cell])
    previous = {start_cell: None}
    while queue:
        current = queue.popleft()
        for neighbor in cells[current]["neighbors"]:
            if neighbor in previous:
                continue
            previous[neighbor] = current
            if neighbor == end_cell:
                path = [end_cell]
                while previous[path[-1]] is not None:
                    path.append(previous[path[-1]])
                return list(reversed(path))
            queue.append(neighbor)
    return [end_cell]


def build_cube_patrol_routes(tessellation, allocations):
    """Build base-to-cell-to-base routes with internal patrols for each cell."""
    cells = tessellation["cells"]
    base_location = tessellation["base_location"]
    base_cell = tessellation["base_cell"]
    routes = {}

    for drone, cell_ids in allocations.items():
        visits = []
        waypoints = [base_location]
        current_cell = base_cell
        for cell_id in cell_ids:
            transit_cells = adjacency_path(cells, current_cell, cell_id)
            for transit_cell in transit_cells:
                if transit_cell != current_cell:
                    waypoints.append(cells[transit_cell]["centroid"])
            patrol = internal_cell_patrol_waypoints(cells[cell_id])
            waypoints.extend(patrol)
            visits.append({
                "cell_id": cell_id,
                "transit_cells": transit_cells,
                "patrol_waypoints": patrol,
            })
            current_cell = cell_id

        return_cells = adjacency_path(cells, current_cell, base_cell)
        for return_cell in return_cells[1:]:
            waypoints.append(cells[return_cell]["centroid"])
        waypoints.append(base_location)

        routes[drone] = {
            "cell_ids": list(cell_ids),
            "visits": visits,
            "waypoints": waypoints,
            "base_location": base_location,
            "base_cell": base_cell,
            "distance": route_distance_3d(waypoints),
        }
    return routes


def route_distance_3d(waypoints):
    if len(waypoints) < 2:
        return 0.0
    distance = 0.0
    for idx in range(len(waypoints) - 1):
        start = waypoints[idx]
        end = waypoints[idx + 1]
        distance += math.sqrt(
            (end[0] - start[0]) ** 2 +
            (end[1] - start[1]) ** 2 +
            (end[2] - start[2]) ** 2
        )
    return distance


def _point_list(points):
    return [[float(x), float(y), float(z)] for x, y, z in points]


def cube_tessellation_to_json_dict(tessellation, allocations=None, routes=None):
    cells = {}
    for cell_id, cell in tessellation["cells"].items():
        cells[cell_id] = {
            "index": list(cell["index"]),
            "bounds": [_point_list([cell["bounds"][0]])[0],
                       _point_list([cell["bounds"][1]])[0]],
            "centroid": _point_list([cell["centroid"]])[0],
            "vertices": _point_list(cell["vertices"]),
            "neighbors": list(cell["neighbors"]),
        }

    payload = {
        "bounds": [_point_list([tessellation["bounds"][0]])[0],
                   _point_list([tessellation["bounds"][1]])[0]],
        "divisions": list(tessellation["divisions"]),
        "base_location": _point_list([tessellation["base_location"]])[0],
        "base_cell": tessellation["base_cell"],
        "cells": cells,
    }
    if allocations is not None:
        payload["allocation"] = {str(drone): list(cell_ids)
                                 for drone, cell_ids in allocations.items()}
    if routes is not None:
        payload["routes"] = {
            str(drone): {
                "cell_ids": list(route["cell_ids"]),
                "waypoints": _point_list(route["waypoints"]),
                "base_location": _point_list([route["base_location"]])[0],
                "base_cell": route["base_cell"],
                "distance": float(route["distance"]),
            }
            for drone, route in routes.items()
        }
    return payload


def save_cube_tessellation_json(tessellation, allocations, routes, filename):
    with open(filename, "w") as handle:
        json.dump(cube_tessellation_to_json_dict(tessellation, allocations, routes),
                  handle, indent=2)

