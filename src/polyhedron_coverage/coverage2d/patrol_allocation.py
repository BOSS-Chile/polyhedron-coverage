"""Deterministic cell-by-cell allocation and patrol routing."""

from collections import deque
import math


def default_depot(hex_data):
    """Use the centroid mean as a neutral 2D depot location."""
    if not hex_data:
        return (0.0, 0.0)
    xs = [info["centroid"][0] for info in hex_data.values()]
    ys = [info["centroid"][1] for info in hex_data.values()]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def default_depot_hex(hex_data):
    """Return the cell nearest the tessellation center."""
    if not hex_data:
        return None
    depot = default_depot(hex_data)
    return min(
        hex_data,
        key=lambda hex_id: (_distance(depot, hex_data[hex_id]["centroid"]), hex_id),
    )


def allocate_hexagons(hex_data, num_drones):
    """Assign cells round-robin in spatial sweep order.

    The result is intentionally not a large contiguous cluster per drone. With
    three drones, the first wave is cells 0, 1, 2; the second wave is cells 3,
    4, 5; and so on.
    """
    if num_drones < 1:
        raise ValueError("num_drones must be positive")

    allocations = {drone: [] for drone in range(num_drones)}
    if not hex_data:
        return allocations

    ordered = sorted(
        hex_data,
        key=lambda hex_id: (
            hex_data[hex_id]["centroid"][1],
            hex_data[hex_id]["centroid"][0],
            hex_id,
        ),
    )
    for idx, hex_id in enumerate(ordered):
        allocations[idx % num_drones].append(hex_id)

    return allocations


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def nearest_neighbor_route(hex_data, hex_ids, depot):
    """Build a nearest-neighbor route through assigned hex centroids."""
    remaining = list(hex_ids)
    current = depot
    route = []

    while remaining:
        next_hex = min(
            remaining,
            key=lambda hex_id: (
                _distance(current, hex_data[hex_id]["centroid"]),
                hex_id,
            ),
        )
        route.append(next_hex)
        current = hex_data[next_hex]["centroid"]
        remaining.remove(next_hex)

    return route


def internal_hex_patrol_waypoints(hex_info, scale=0.58):
    """Return a compact loop that stays inside one convex hexagon."""
    centroid = hex_info["centroid"]
    cx, cy = centroid
    coords = list(hex_info["geometry"].exterior.coords)[:-1]
    waypoints = [centroid]
    for x, y in coords:
        waypoints.append((cx + (x - cx) * scale, cy + (y - cy) * scale))
    waypoints.append(centroid)
    return waypoints


def _adjacency_path(hex_data, start_hex, end_hex):
    if start_hex == end_hex:
        return [start_hex]
    if start_hex not in hex_data or end_hex not in hex_data:
        return [end_hex]

    queue = deque([start_hex])
    previous = {start_hex: None}
    while queue:
        current = queue.popleft()
        for neighbor in hex_data[current].get("neighbors", []):
            if neighbor in previous or neighbor not in hex_data:
                continue
            previous[neighbor] = current
            if neighbor == end_hex:
                path = [end_hex]
                while previous[path[-1]] is not None:
                    path.append(previous[path[-1]])
                return list(reversed(path))
            queue.append(neighbor)
    return [end_hex]


def _build_cell_visits(hex_data, route, base_hex):
    visits = []
    current_hex = base_hex
    for hex_id in route:
        transit_hexes = _adjacency_path(hex_data, current_hex, hex_id)
        visits.append({
            "hex_id": hex_id,
            "transit_hexes": transit_hexes,
            "patrol_waypoints": internal_hex_patrol_waypoints(hex_data[hex_id]),
        })
        current_hex = hex_id
    return visits


def _flatten_visit_waypoints(hex_data, visits, depot, base_hex):
    waypoints = [depot]
    current_hex = base_hex
    for visit in visits:
        transit_hexes = visit["transit_hexes"]
        if transit_hexes and transit_hexes[0] == current_hex:
            transit_hexes = transit_hexes[1:]
        for hex_id in transit_hexes:
            if hex_id in hex_data:
                waypoints.append(hex_data[hex_id]["centroid"])
        waypoints.extend(visit["patrol_waypoints"])
        current_hex = visit["hex_id"]

    if current_hex in hex_data and base_hex in hex_data:
        return_path = _adjacency_path(hex_data, current_hex, base_hex)
        for hex_id in return_path[1:]:
            waypoints.append(hex_data[hex_id]["centroid"])
    waypoints.append(depot)
    return waypoints


def build_patrol_routes(hex_data, allocations, depot=None, base_hex=None):
    """Build cell-by-cell visits and internal patrol paths for every drone."""
    if base_hex is None:
        base_hex = default_depot_hex(hex_data)
    if depot is None:
        depot = hex_data[base_hex]["centroid"] if base_hex in hex_data else default_depot(hex_data)

    routes = {}
    for drone, hex_ids in allocations.items():
        route = list(hex_ids)
        visits = _build_cell_visits(hex_data, route, base_hex)
        waypoints = _flatten_visit_waypoints(hex_data, visits, depot, base_hex)
        routes[drone] = {
            "hex_ids": route,
            "visits": visits,
            "waypoints": waypoints,
            "depot": depot,
            "base_hex": base_hex,
            "distance": route_distance(waypoints),
        }
    return routes


def route_distance(waypoints):
    """Return total Euclidean route length."""
    if len(waypoints) < 2:
        return 0.0
    return sum(_distance(waypoints[idx], waypoints[idx + 1])
               for idx in range(len(waypoints) - 1))


def allocations_cover_hexagons(hex_data, allocations):
    """Return True when every cell appears in exactly one allocation."""
    assigned = []
    for hex_ids in allocations.values():
        assigned.extend(hex_ids)
    return sorted(assigned) == sorted(hex_data.keys()) and len(assigned) == len(set(assigned))


def routes_to_json_dict(routes):
    """Convert patrol routes to JSON-safe values."""
    output = {}
    for drone, route in routes.items():
        output[str(drone)] = {
            "hex_ids": list(route["hex_ids"]),
            "waypoints": [[float(x), float(y)] for x, y in route["waypoints"]],
            "visits": [
                {
                    "hex_id": visit["hex_id"],
                    "transit_hexes": list(visit["transit_hexes"]),
                    "patrol_waypoints": [
                        [float(x), float(y)]
                        for x, y in visit["patrol_waypoints"]
                    ],
                }
                for visit in route.get("visits", [])
            ],
            "depot": [float(route["depot"][0]), float(route["depot"][1])],
            "base_hex": route.get("base_hex"),
            "distance": float(route["distance"]),
        }
    return output
