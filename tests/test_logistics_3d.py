import unittest

import numpy as np

from polyhedron_coverage.logistics.drone_3d import Agent3D
from polyhedron_coverage.logistics.logistics_env_3d import World3D
from polyhedron_coverage.logistics.logistics_simulate_3d import run_logistics_simulation_3d
from polyhedron_coverage.logistics.planners_3d import GreedyPlanner3D
from polyhedron_coverage.logistics.truck_3d import Truck3D


class Logistics3DTest(unittest.TestCase):
    def make_world(self):
        world = World3D()
        world.generate_tessellated_targets(
            num_targets=2,
            bounds=((0, 0, 0), (6, 6, 3)),
            divisions=(2, 2, 1),
            voxel_resolution=0.75,
        )
        return world

    def test_world_generation_and_target_containment(self):
        world = self.make_world()
        self.assertEqual(len(world.targets), 2)
        for target in world.targets:
            self.assertTrue(target.contains_points(target.centroid)[0])
            self.assertGreater(len(target.inside_voxel_points), 0)
            self.assertEqual(target.get_coverage_percentage(), 0.0)

    def test_agent_updates_3d_target_coverage(self):
        world = self.make_world()
        target = world.targets[0]
        agent = Agent3D(target.centroid, speed=1.0, autonomy_time=20.0, view_radius=1.0)
        before = target.get_coverage_percentage()
        agent.move_to(target.centroid + np.array([0.2, 0.0, 0.0]), target)
        self.assertGreater(target.get_coverage_percentage(), before)

    def test_simulation_assigns_targets_and_records_history(self):
        world = self.make_world()
        drones = [
            Agent3D(
                world.depot_pos,
                speed=2.0,
                autonomy_time=40.0,
                view_radius=1.0,
                charge_rate=1.0,
            )
        ]
        truck = Truck3D(world.depot_pos, speed=4.0, drones=drones, planner=GreedyPlanner3D())
        history = run_logistics_simulation_3d(
            world,
            [truck],
            dt=0.5,
            max_ticks=160,
            min_coverage=0.2,
        )
        self.assertGreater(len(history), 1)
        self.assertTrue(any(state["trucks"][0]["target_idx"] != -1 for state in history))
        self.assertTrue(any(max(state["target_pct"]) > 0.0 for state in history))


if __name__ == "__main__":
    unittest.main()
