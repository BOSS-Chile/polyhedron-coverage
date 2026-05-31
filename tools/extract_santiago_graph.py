#!/usr/bin/env python3
"""Extract the bundled Santiago graph JSON from the source workbook.

Usage:
    python tools/extract_santiago_graph.py /path/to/Data\ Grafo.xlsx src/polyhedron_coverage/data/santiago_bus_graph.json
"""

import argparse
import json
import os


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", help="Path to the source Excel workbook.")
    parser.add_argument(
        "output",
        nargs="?",
        default=os.path.join("src", "polyhedron_coverage", "data", "santiago_bus_graph.json"),
        help="Output JSON path.",
    )
    return parser.parse_args()


def split_bus_lines(value):
    if value is None:
        return []
    text = str(value)
    if text == "nan":
        return []
    return sorted(part.strip() for part in text.split(",") if part.strip())


def read_workbook(path):
    try:
        import pandas as pd
    except ImportError as exc:
        raise SystemExit(
            "This tool requires pandas and openpyxl. Install with: "
            "python -m pip install -e \".[dev]\""
        ) from exc

    nodes_df = pd.read_excel(path, sheet_name="Nodos", engine="openpyxl")
    edges_df = pd.read_excel(path, sheet_name="Arcos", engine="openpyxl")
    return pd, nodes_df, edges_df


def extract_graph(workbook):
    pd, nodes_df, edges_df = read_workbook(workbook)

    nodes = {}
    for _, row in nodes_df.iterrows():
        node_id = row.get("Bus stop")
        lat = row.get("Latitud")
        lon = row.get("Longitud")
        if pd.isna(node_id) or pd.isna(lat) or pd.isna(lon):
            continue
        nodes[str(node_id)] = {
            "id": str(node_id),
            "lat": float(lat),
            "lon": float(lon),
        }

    edge_map = {}
    for _, row in edges_df.iterrows():
        source = row.get("Bus stop 1")
        target = row.get("Bus stop 2")
        if pd.isna(source) or pd.isna(target):
            continue

        source = str(source)
        target = str(target)
        if source not in nodes or target not in nodes or source == target:
            continue

        key = tuple(sorted((source, target)))
        edge = edge_map.setdefault(
            key,
            {
                "source": key[0],
                "target": key[1],
                "connection_ids": [],
                "bus_lines": set(),
                "travel_times": [],
            },
        )

        connection_id = row.get("Connection")
        if not pd.isna(connection_id):
            edge["connection_ids"].append(str(connection_id))

        for line in split_bus_lines(row.get("Bus lines")):
            edge["bus_lines"].add(line)

        travel_time = row.get("Tiempo Promedio")
        if not pd.isna(travel_time):
            edge["travel_times"].append(float(travel_time))

    incident_nodes = set()
    edges = []
    for key in sorted(edge_map):
        edge = edge_map[key]
        incident_nodes.add(edge["source"])
        incident_nodes.add(edge["target"])
        travel_times = edge.pop("travel_times")
        edge["travel_time"] = (
            sum(travel_times) / len(travel_times)
            if travel_times else None
        )
        edge["bus_lines"] = sorted(edge["bus_lines"])
        edges.append(edge)

    node_list = [nodes[node_id] for node_id in sorted(incident_nodes)]
    return {
        "metadata": {
            "name": "Santiago bus graph",
            "source": os.path.basename(workbook),
            "coordinate_order": "lon_lat",
            "node_count": len(node_list),
            "edge_count": len(edges),
        },
        "nodes": node_list,
        "edges": edges,
    }


def main():
    args = parse_args()
    payload = extract_graph(args.workbook)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(
        "Wrote {} with {} nodes and {} edges".format(
            args.output,
            payload["metadata"]["node_count"],
            payload["metadata"]["edge_count"],
        )
    )


if __name__ == "__main__":
    main()
