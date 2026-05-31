import unittest

from polyhedron_coverage.coverage3d.cube_tessellation import (
    allocate_cells,
    allocations_cover_cells,
    build_cube_patrol_routes,
    create_cube_tessellation,
    internal_cell_patrol_waypoints,
)


class CubeTessellationTest(unittest.TestCase):
    def setUp(self):
        self.tessellation = create_cube_tessellation(
            bounds=((0, 0, 0), (6, 6, 4)),
            divisions=(3, 3, 2),
        )
        self.cells = self.tessellation["cells"]

    def test_base_is_on_floor_center(self):
        self.assertEqual(self.tessellation["base_location"], (3.0, 3.0, 0.0))
        base_cell = self.cells[self.tessellation["base_cell"]]
        self.assertEqual(base_cell["index"][2], 0)

    def test_adjacency_is_symmetric(self):
        for cell_id, cell in self.cells.items():
            for neighbor in cell["neighbors"]:
                self.assertIn(cell_id, self.cells[neighbor]["neighbors"])

    def test_allocation_covers_every_cell_once(self):
        allocations = allocate_cells(self.cells, num_drones=3)
        self.assertTrue(allocations_cover_cells(self.cells, allocations))

        routes = build_cube_patrol_routes(self.tessellation, allocations)
        routed_cells = []
        for route in routes.values():
            routed_cells.extend(route["cell_ids"])
            self.assertEqual(route["waypoints"][0], self.tessellation["base_location"])
            self.assertEqual(route["waypoints"][-1], self.tessellation["base_location"])
        self.assertEqual(sorted(routed_cells), sorted(self.cells.keys()))

    def test_internal_patrol_stays_inside_cell(self):
        for cell in self.cells.values():
            (x0, y0, z0), (x1, y1, z1) = cell["bounds"]
            for x, y, z in internal_cell_patrol_waypoints(cell):
                self.assertGreaterEqual(x, x0)
                self.assertLessEqual(x, x1)
                self.assertGreaterEqual(y, y0)
                self.assertLessEqual(y, y1)
                self.assertGreaterEqual(z, z0)
                self.assertLessEqual(z, z1)


if __name__ == "__main__":
    unittest.main()

