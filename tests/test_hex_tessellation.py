import unittest

import networkx as nx
from shapely.geometry import Point

from polyhedron_coverage.coverage2d.hex_tessellation import tessellate_graph, tessellation_to_json_dict
from polyhedron_coverage.coverage2d.patrol_allocation import (
    allocate_hexagons,
    allocations_cover_hexagons,
    build_patrol_routes,
    internal_hex_patrol_waypoints,
)
from polyhedron_coverage.coverage2d.visualize_tessellation import _wave_position


def make_grid_graph(width=28, height=18):
    graph = nx.grid_2d_graph(width, height)
    for node in graph.nodes():
        x, y = node
        graph.nodes[node]["x"] = float(x)
        graph.nodes[node]["y"] = float(y)
    return graph


class HexTessellationTest(unittest.TestCase):
    def setUp(self):
        self.graph = make_grid_graph()
        self.tessellation = tessellate_graph(
            self.graph,
            target_hexagons=30,
            pos_attrs=("x", "y"),
        )
        self.hex_data = self.tessellation["hexagons"]

    def test_every_node_is_assigned_once(self):
        node_to_hex = self.tessellation["node_to_hex"]
        self.assertEqual(set(node_to_hex.keys()), set(self.graph.nodes()))

        assigned_nodes = []
        for hex_info in self.hex_data.values():
            assigned_nodes.extend(hex_info["nodes"])

        self.assertEqual(len(assigned_nodes), len(set(assigned_nodes)))
        self.assertEqual(set(assigned_nodes), set(self.graph.nodes()))

    def test_adjacency_is_symmetric(self):
        for hex_id, hex_info in self.hex_data.items():
            for neighbor in hex_info["neighbors"]:
                self.assertIn(hex_id, self.hex_data[neighbor]["neighbors"])

    def test_target_count_is_close(self):
        actual = self.tessellation["actual_hexagons"]
        target = self.tessellation["target_hexagons"]
        self.assertLessEqual(abs(actual - target), max(3, int(target * 0.2)))

    def test_allocation_covers_every_hex_once(self):
        allocations = allocate_hexagons(self.hex_data, num_drones=4)
        self.assertTrue(allocations_cover_hexagons(self.hex_data, allocations))

        routes = build_patrol_routes(self.hex_data, allocations)
        routed_hexes = []
        for route in routes.values():
            routed_hexes.extend(route["hex_ids"])
            self.assertGreaterEqual(len(route["waypoints"]), 2)

        self.assertEqual(sorted(routed_hexes), sorted(self.hex_data.keys()))

    def test_json_export_is_safe_for_tuple_node_ids(self):
        payload = tessellation_to_json_dict(self.tessellation)
        first_hex = next(iter(payload["hexagons"].values()))
        self.assertIsInstance(first_hex["nodes"][0], str)

    def test_internal_patrol_stays_inside_hex(self):
        for hex_info in self.hex_data.values():
            for point in internal_hex_patrol_waypoints(hex_info):
                self.assertTrue(hex_info["geometry"].covers(Point(point)))

    def test_allocation_uses_round_robin_waves(self):
        allocations = allocate_hexagons(self.hex_data, num_drones=4)
        ordered = sorted(
            self.hex_data,
            key=lambda hex_id: (
                self.hex_data[hex_id]["centroid"][1],
                self.hex_data[hex_id]["centroid"][0],
                hex_id,
            ),
        )
        first_wave = [allocations[drone][0] for drone in range(4)]
        self.assertEqual(first_wave, ordered[:4])

    def test_wave_animation_positions_stay_inside_active_hex(self):
        allocations = allocate_hexagons(self.hex_data, num_drones=4)
        routes = build_patrol_routes(self.hex_data, allocations)
        for route in routes.values():
            for wave_idx, visit in enumerate(route["visits"]):
                active_hex = self.hex_data[visit["hex_id"]]["geometry"]
                for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
                    self.assertTrue(active_hex.covers(Point(_wave_position(route, wave_idx, fraction))))


if __name__ == "__main__":
    unittest.main()
