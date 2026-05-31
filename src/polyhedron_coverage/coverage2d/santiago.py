"""Standalone Santiago graph loading helpers."""

import json
import os

try:
    from importlib import resources
except ImportError:  # pragma: no cover - compatibility for older local Python.
    resources = None

import networkx as nx


def default_santiago_graph_path():
    if resources is not None and hasattr(resources, "files"):
        return str(resources.files("polyhedron_coverage.data").joinpath("santiago_bus_graph.json"))
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(package_root, "data", "santiago_bus_graph.json")


def load_santiago_graph(filename=None):
    """Load the bundled Santiago bus-stop graph as a NetworkX graph."""
    if filename is None:
        filename = default_santiago_graph_path()

    with open(filename, "r") as handle:
        data = json.load(handle)

    graph = nx.Graph()
    for node in data.get("nodes", []):
        graph.add_node(
            node["id"],
            lat=float(node["lat"]),
            lon=float(node["lon"]),
        )

    for edge in data.get("edges", []):
        source = edge["source"]
        target = edge["target"]
        if source not in graph or target not in graph:
            continue

        if graph.has_edge(source, target):
            existing = graph[source][target]
            existing.setdefault("connection_ids", []).extend(edge.get("connection_ids", []))
            existing.setdefault("bus_lines", [])
            merged_lines = set(existing["bus_lines"])
            merged_lines.update(edge.get("bus_lines", []))
            existing["bus_lines"] = sorted(merged_lines)
        else:
            graph.add_edge(
                source,
                target,
                connection_ids=list(edge.get("connection_ids", [])),
                bus_lines=list(edge.get("bus_lines", [])),
                travel_time=edge.get("travel_time"),
            )

    return graph
