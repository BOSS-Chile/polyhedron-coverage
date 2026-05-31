"""Graph-aware 2D hexagonal tessellation utilities."""

import json
import math

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon


def create_hexagon(center, radius):
    """Create a pointy-top regular hexagon."""
    cx, cy = center
    points = []
    for angle in (90, 150, 210, 270, 330, 30):
        radians = math.radians(angle)
        points.append((cx + radius * math.cos(radians),
                       cy + radius * math.sin(radians)))
    return Polygon(points)


def graph_bounds(graph, pos_attrs=("x", "y")):
    """Return ``(min_x, min_y, max_x, max_y)`` for positioned graph nodes."""
    x_attr, y_attr = pos_attrs
    coords = []
    for node, data in graph.nodes(data=True):
        if x_attr in data and y_attr in data:
            coords.append((float(data[x_attr]), float(data[y_attr])))

    if not coords:
        raise ValueError("graph has no nodes with the requested position attributes")

    xs = [coord[0] for coord in coords]
    ys = [coord[1] for coord in coords]
    return min(xs), min(ys), max(xs), max(ys)


def _node_positions(graph, pos_attrs):
    x_attr, y_attr = pos_attrs
    positions = {}
    for node, data in graph.nodes(data=True):
        if x_attr in data and y_attr in data:
            positions[node] = (float(data[x_attr]), float(data[y_attr]))
    if not positions:
        raise ValueError("graph has no nodes with the requested position attributes")
    return positions


def _centers_for_radius(bounds, radius):
    min_x, min_y, max_x, max_y = bounds
    spacing_x = math.sqrt(3.0) * radius
    spacing_y = 1.5 * radius

    start_x = min_x - radius
    end_x = max_x + radius
    start_y = min_y - radius
    end_y = max_y + radius

    centers = []
    row = 0
    y = start_y
    while y <= end_y + radius * 0.01:
        x_offset = 0.0 if row % 2 == 0 else spacing_x / 2.0
        x = start_x + x_offset
        while x <= end_x + radius * 0.01:
            centers.append((x, y))
            x += spacing_x
        y += spacing_y
        row += 1
    return centers


def _assign_nodes_to_centers(graph, centers, pos_attrs):
    positions = _node_positions(graph, pos_attrs)
    node_order = list(positions.keys())
    node_coords = np.asarray([positions[node] for node in node_order], dtype=float)
    center_coords = np.asarray(centers, dtype=float)
    tree = cKDTree(center_coords)
    _, center_indices = tree.query(node_coords, k=1)
    return {
        node: int(center_idx)
        for node, center_idx in zip(node_order, center_indices)
    }


def _non_empty_count(graph, bounds, radius, pos_attrs):
    centers = _centers_for_radius(bounds, radius)
    assignments = _assign_nodes_to_centers(graph, centers, pos_attrs)
    return len(set(assignments.values()))


def _radius_for_target(graph, target_hexagons, pos_attrs):
    bounds = graph_bounds(graph, pos_attrs)
    min_x, min_y, max_x, max_y = bounds
    width = max(max_x - min_x, 1e-9)
    height = max(max_y - min_y, 1e-9)
    span = max(width, height)

    low = span / max(target_hexagons * 8.0, 8.0)
    high = span * 2.0
    best_radius = high
    best_score = None
    best_count = None

    for _ in range(30):
        radius = (low + high) / 2.0
        count = _non_empty_count(graph, bounds, radius, pos_attrs)
        score = abs(count - target_hexagons)
        if best_score is None or score < best_score:
            best_radius = radius
            best_score = score
            best_count = count
            if score == 0:
                break

        if count > target_hexagons:
            low = radius
        else:
            high = radius

    return best_radius, best_count


def tessellate_graph(graph, target_hexagons=100, pos_attrs=("x", "y")):
    """Create a non-empty pointy-top hex tessellation for a positioned graph.

    Each graph node is assigned to exactly one cell: the nearest generated
    hexagon center. Empty cells are removed from the returned dictionary.
    """
    if target_hexagons < 1:
        raise ValueError("target_hexagons must be positive")
    if graph.number_of_nodes() == 0:
        raise ValueError("graph has no nodes")

    bounds = graph_bounds(graph, pos_attrs)
    radius, _ = _radius_for_target(graph, target_hexagons, pos_attrs)
    centers = _centers_for_radius(bounds, radius)
    center_assignments = _assign_nodes_to_centers(graph, centers, pos_attrs)

    nodes_by_center = {}
    for node, center_idx in center_assignments.items():
        nodes_by_center.setdefault(center_idx, []).append(node)

    center_to_hex = {}
    hex_data = {}
    for center_idx in sorted(nodes_by_center):
        hex_id = "hex_{}".format(len(hex_data))
        center = centers[center_idx]
        center_to_hex[center_idx] = hex_id
        hex_data[hex_id] = {
            "centroid": center,
            "geometry": create_hexagon(center, radius),
            "nodes": sorted(nodes_by_center[center_idx]),
            "edges": [],
            "neighbors": [],
            "radius": radius,
        }

    node_to_hex = {
        node: center_to_hex[center_idx]
        for node, center_idx in center_assignments.items()
    }

    for u, v in graph.edges():
        u_hex = node_to_hex.get(u)
        v_hex = node_to_hex.get(v)
        if u_hex is not None and u_hex == v_hex:
            hex_data[u_hex]["edges"].append((u, v))

    hex_ids = list(hex_data.keys())
    for idx, hex_id in enumerate(hex_ids):
        geometry = hex_data[hex_id]["geometry"]
        for other_id in hex_ids[idx + 1:]:
            other_geometry = hex_data[other_id]["geometry"]
            if geometry.distance(other_geometry) <= radius * 1e-6:
                hex_data[hex_id]["neighbors"].append(other_id)
                hex_data[other_id]["neighbors"].append(hex_id)

    for hex_id in hex_ids:
        hex_data[hex_id]["neighbors"].sort()

    return {
        "target_hexagons": target_hexagons,
        "actual_hexagons": len(hex_data),
        "radius": radius,
        "bounds": bounds,
        "pos_attrs": pos_attrs,
        "hexagons": hex_data,
        "node_to_hex": node_to_hex,
    }


def tessellation_to_json_dict(tessellation):
    """Convert a tessellation result to a JSON-safe dictionary."""
    def json_safe_id(value):
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return str(value)

    serializable_hexagons = {}
    for hex_id, info in tessellation["hexagons"].items():
        serializable_hexagons[hex_id] = {
            "centroid": [float(info["centroid"][0]), float(info["centroid"][1])],
            "vertices": [[float(x), float(y)]
                         for x, y in info["geometry"].exterior.coords[:-1]],
            "nodes": [json_safe_id(node) for node in info["nodes"]],
            "edges": [[json_safe_id(u), json_safe_id(v)] for u, v in info["edges"]],
            "neighbors": list(info["neighbors"]),
            "node_count": len(info["nodes"]),
            "edge_count": len(info["edges"]),
        }

    return {
        "target_hexagons": tessellation["target_hexagons"],
        "actual_hexagons": tessellation["actual_hexagons"],
        "radius": float(tessellation["radius"]),
        "bounds": [float(value) for value in tessellation["bounds"]],
        "pos_attrs": list(tessellation["pos_attrs"]),
        "hexagons": serializable_hexagons,
        "node_to_hex": {
            json_safe_id(node): hex_id
            for node, hex_id in tessellation["node_to_hex"].items()
        },
    }


def save_tessellation_json(tessellation, filename):
    """Write tessellation data as readable JSON."""
    with open(filename, "w") as handle:
        json.dump(tessellation_to_json_dict(tessellation), handle, indent=2)
