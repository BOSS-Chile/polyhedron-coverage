import unittest

import numpy as np

from polyhedron_coverage.coverage3d.cube_tessellation import create_cube_tessellation
from polyhedron_coverage.security.coverage_model_3d import cuboid_volume, spherical_sweep_coverage_fraction
from polyhedron_coverage.security.game_env_3d import SecurityGame3D
from polyhedron_coverage.security.strategies.greedy_defender import GreedyDefender
from polyhedron_coverage.security.strategies.maximin_defender import MaximinDefender
from polyhedron_coverage.security.strategies.random_defender import RandomDefender
from polyhedron_coverage.security.strategies.rl_defender import RLDefender


class SecurityGame3DTest(unittest.TestCase):
    def setUp(self):
        np.random.seed(3)
        tessellation = create_cube_tessellation(
            bounds=((0, 0, 0), (6, 4, 2)),
            divisions=(3, 2, 1),
        )
        values = [8, 7, 6, 5, 4, 3]
        self.game = SecurityGame3D(
            tessellation=tessellation,
            values=values,
            penalties=values,
            truck_speed=5.0,
            num_trucks=2,
            drones_per_truck=1,
            drone_view_radius=0.75,
            time_budget=12.0,
            coverage_time=2.0,
        )

    def test_cell_volumes_and_coverage_fractions(self):
        volumes = [cuboid_volume(cell) for cell in self.game.cells]
        self.assertEqual(volumes, [8.0] * self.game.M)
        for fraction in self.game.base_coverage_fractions:
            self.assertGreater(fraction, 0.0)
            self.assertLessEqual(fraction, 1.0)
        self.assertEqual(
            spherical_sweep_coverage_fraction(0.0, 1, 1.0, 1.0),
            1.0,
        )

    def test_route_feasibility_and_attacker_profit(self):
        self.assertTrue(self.game.is_route_feasible([0]))
        self.assertFalse(self.game.is_route_feasible(list(range(self.game.M)) * 2))

        coverage = self.game.execute_schedule(GreedyDefender().select_schedule(self.game))
        profits = self.game.compute_attacker_profits(coverage)
        self.assertEqual(len(profits), self.game.M)
        self.assertLess(profits[0], self.game.values[0])

    def test_shared_defenders_return_valid_3d_schedules(self):
        defenders = [GreedyDefender(), RandomDefender(), MaximinDefender()]
        for defender in defenders:
            if isinstance(defender, MaximinDefender):
                defender.fit(self.game)
            schedule = defender.select_schedule(self.game)
            visited = []
            for route in schedule.routes:
                self.assertTrue(self.game.is_route_feasible(route.polygon_indices))
                visited.extend(route.polygon_indices)
            self.assertEqual(len(visited), len(set(visited)))
            self.assertTrue(all(0 <= idx < self.game.M for idx in visited))

    def test_rl_defender_state_encoding_supports_3d_coordinates(self):
        defender = RLDefender(num_episodes=3, hidden_dim=8, lr=1e-2, lr_final=1e-3)
        defender.train(self.game)
        schedule = defender.select_schedule(self.game)
        self.assertEqual(len(schedule.routes), self.game.num_trucks)
        for route in schedule.routes:
            self.assertTrue(self.game.is_route_feasible(route.polygon_indices))


if __name__ == "__main__":
    unittest.main()
