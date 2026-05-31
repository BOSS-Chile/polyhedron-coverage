"""3D cuboid-cell Stackelberg security game environment."""

from itertools import permutations

import numpy as np

from polyhedron_coverage.coverage3d.cube_tessellation import create_cube_tessellation

from .coverage_model_3d import cuboid_volume, spherical_sweep_coverage_fraction
from .schedule import PatrolSchedule, TruckRoute


class SecurityGame3D:
    """
    Stackelberg patrol game over 3D cuboid tessellation cells.

    The public interface intentionally mirrors ``SecurityGame`` so the existing
    defender strategies, attacker models, and schedule classes can operate on
    either 2D polygons or 3D cells.
    """

    def __init__(
        self,
        tessellation=None,
        values=None,
        penalties=None,
        depot_pos=None,
        truck_speed=3.0,
        num_trucks=2,
        drones_per_truck=1,
        drone_view_radius=1.0,
        time_budget=120.0,
        coverage_time=8.0,
        dwell_time=20.0,
    ):
        if tessellation is None:
            tessellation = create_cube_tessellation(
                bounds=((0.0, 0.0, 0.0), (12.0, 12.0, 6.0)),
                divisions=(3, 3, 2),
            )

        self.tessellation = tessellation
        self.cells_by_id = tessellation["cells"]
        self.cell_ids = sorted(
            self.cells_by_id,
            key=lambda cell_id: (
                self.cells_by_id[cell_id]["index"][2],
                self.cells_by_id[cell_id]["index"][1],
                self.cells_by_id[cell_id]["index"][0],
                cell_id,
            ),
        )
        self.cells = [self.cells_by_id[cell_id] for cell_id in self.cell_ids]

        self.M = len(self.cells)
        if values is None:
            values = np.linspace(float(self.M), 1.0, self.M)
        if penalties is None:
            penalties = values

        self.values = np.array(values, dtype=float)
        self.penalties = np.array(penalties, dtype=float)
        if len(self.values) != self.M or len(self.penalties) != self.M:
            raise ValueError("values and penalties must match the number of cells")

        if depot_pos is None:
            depot_pos = tessellation["base_location"]
        self.depot_pos = np.array(depot_pos, dtype=float)
        self.truck_speed = float(truck_speed)
        self.num_trucks = int(num_trucks)
        self.drones_per_truck = int(drones_per_truck)
        self.drone_view_radius = float(drone_view_radius)
        self.time_budget = float(time_budget)
        self.coverage_time = float(coverage_time)
        self.dwell_time = float(dwell_time)

        self.poly_centers = np.array([cell["centroid"] for cell in self.cells], dtype=float)
        self.cell_volumes = np.array([cuboid_volume(cell) for cell in self.cells], dtype=float)
        self.poly_areas = self.cell_volumes

        self.base_coverage_fractions = np.array(
            [
                spherical_sweep_coverage_fraction(
                    self.cell_volumes[i],
                    self.drones_per_truck,
                    self.drone_view_radius,
                    self.coverage_time,
                )
                for i in range(self.M)
            ],
            dtype=float,
        )

        positions = np.vstack([self.poly_centers, self.depot_pos.reshape(1, -1)])
        self._dist = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
        self.history = []

    def travel_time(self, from_idx, to_idx):
        """Indices 0..M-1 are cells; M is the depot."""
        return self._dist[from_idx, to_idx] / self.truck_speed

    def route_time(self, cell_indices):
        """Wall-clock time for depot -> c0 -> ... -> cK -> depot."""
        if not cell_indices:
            return 0.0
        t = self.travel_time(self.M, cell_indices[0])
        for i in range(len(cell_indices) - 1):
            t += self.coverage_time
            t += self.travel_time(cell_indices[i], cell_indices[i + 1])
        t += self.coverage_time
        t += self.travel_time(cell_indices[-1], self.M)
        return t

    def is_route_feasible(self, cell_indices):
        return self.route_time(cell_indices) <= self.time_budget

    def max_polygons_per_route(self):
        """Largest k such that visiting the k nearest cells is feasible."""
        dists = self._dist[self.M, : self.M]
        nearest = list(np.argsort(dists))
        for k in range(self.M, 0, -1):
            if self.is_route_feasible(nearest[:k]):
                return k
        return 0

    def execute_schedule(self, schedule):
        coverage = {i: 0.0 for i in range(self.M)}
        for i in schedule.all_visited():
            coverage[i] = self.base_coverage_fractions[i]
        return coverage

    def compute_route_timing(self, cell_indices):
        if not cell_indices:
            return []
        t = self.travel_time(self.M, cell_indices[0])
        result = []
        for i, idx in enumerate(cell_indices):
            result.append((t, t + self.coverage_time))
            if i < len(cell_indices) - 1:
                t += self.coverage_time
                t += self.travel_time(cell_indices[i], cell_indices[i + 1])
        return result

    def execute_schedule_with_timing(self, schedule):
        coverage = {i: 0.0 for i in range(self.M)}
        timing = {}
        for route in schedule.routes:
            times = self.compute_route_timing(route.polygon_indices)
            for cell_idx, (t_s, t_e) in zip(route.polygon_indices, times):
                coverage[cell_idx] = self.base_coverage_fractions[cell_idx]
                timing[cell_idx] = (t_s, t_e)
        return coverage, timing

    def temporal_catch_factor(self, timing_is_predictable):
        if timing_is_predictable:
            return 0.0
        return min(1.0, (self.coverage_time + self.dwell_time) / self.time_budget)

    def compute_attacker_profits(self, coverage):
        return np.array(
            [
                self.values[i] * (1.0 - coverage.get(i, 0.0))
                - self.penalties[i] * coverage.get(i, 0.0)
                for i in range(self.M)
            ]
        )

    def enumerate_feasible_single_routes(self, max_k=None):
        if max_k is None:
            max_k = self.max_polygons_per_route()
        routes = [TruckRoute([])]
        for k in range(1, max_k + 1):
            for perm in permutations(range(self.M), k):
                if self.is_route_feasible(list(perm)):
                    routes.append(TruckRoute(list(perm)))
        return routes

    def record_day(self, schedule, coverage, attack_poly, caught, profit):
        self.history.append(
            {
                "schedule": schedule,
                "coverage": coverage,
                "attack_poly": attack_poly,
                "caught": caught,
                "profit": profit,
            }
        )

    def reset_history(self):
        self.history = []
