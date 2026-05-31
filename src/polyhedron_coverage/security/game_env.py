"""
SecurityGame environment.

Models a Stackelberg patrol game:
  - Defender: K trucks visit subsets of M polygons within a daily time budget.
  - Attacker: chooses a polygon to intrude; gains v_i if undetected, pays
    penalty_i if caught.  The attacker can also choose NOT to attack (payoff=0).
  - Detection has two independent components:
      * Spatial:   fraction of polygon area swept by drones (analytical model).
      * Temporal:  probability that the patrol window overlaps the attacker's
                   dwell, which depends on whether patrol TIMING is predictable.

The defender seeks a randomised patrol strategy that minimises the attacker's
expected profit; the attacker best-responds to the defender's mixed strategy.

Attacker payoff model
---------------------
  attack polygon i:  E[payoff] = v_i*(1-c_i) - penalty_i*c_i
                                = v_i - (v_i + penalty_i)*c_i
  no attack:         payoff = 0

where c_i = catch probability = spatial_coverage * temporal_factor.

Timing model
------------
  compute_route_timing()  tracks when (start, end) each polygon is patrolled.
  temporal_catch_factor() gives the probability that a random arrival by the
  attacker coincides with the patrol window.  For DETERMINISTIC patrol orders
  (Greedy) this converges to 0 -- the attacker learns the schedule and avoids
  it.  For RANDOMISED orders the factor is (coverage_time + dwell_time) /
  time_budget, which is positive and makes randomisation genuinely valuable.
"""

import numpy as np
from itertools import permutations

from .schedule import TruckRoute, PatrolSchedule
from .coverage_model import polygon_area, coverage_fraction


class SecurityGame:
    def __init__(
        self,
        polygons,
        values,
        penalties,
        depot_pos,
        truck_speed,
        num_trucks,
        drones_per_truck,
        drone_view_radius,
        time_budget,
        coverage_time,
        dwell_time=20.0,
    ):
        self.polygons = polygons
        self.values = np.array(values, dtype=float)
        self.penalties = np.array(penalties, dtype=float)
        self.depot_pos = np.array(depot_pos, dtype=float)
        self.truck_speed = truck_speed
        self.num_trucks = num_trucks
        self.drones_per_truck = drones_per_truck
        self.drone_view_radius = drone_view_radius
        self.time_budget = time_budget
        self.coverage_time = coverage_time
        self.dwell_time = dwell_time

        self.M = len(polygons)
        self.poly_centers = np.array(
            [np.mean(p.vertices, axis=0) for p in polygons]
        )
        self.poly_areas = np.array([polygon_area(p) for p in polygons])

        # Analytical coverage fraction achieved at each polygon in one visit
        self.base_coverage_fractions = np.array(
            [
                coverage_fraction(
                    self.poly_areas[i],
                    drones_per_truck,
                    drone_view_radius,
                    coverage_time,
                )
                for i in range(self.M)
            ]
        )

        # Distance matrix: indices 0..M-1 = polygons, M = depot
        positions = np.vstack(
            [self.poly_centers, self.depot_pos.reshape(1, -1)]
        )
        self._dist = np.linalg.norm(
            positions[:, None] - positions[None, :], axis=-1
        )

        # Multi-day history
        self.history = []

    # ------------------------------------------------------------------
    # Timing helpers
    # ------------------------------------------------------------------

    def travel_time(self, from_idx, to_idx):
        """Indices 0..M-1 are polygons; M is the depot."""
        return self._dist[from_idx, to_idx] / self.truck_speed

    def route_time(self, poly_indices):
        """Wall-clock time for depot → p0 → ... → pK → depot."""
        if not poly_indices:
            return 0.0
        t = self.travel_time(self.M, poly_indices[0])
        for i in range(len(poly_indices) - 1):
            t += self.coverage_time
            t += self.travel_time(poly_indices[i], poly_indices[i + 1])
        t += self.coverage_time
        t += self.travel_time(poly_indices[-1], self.M)
        return t

    def is_route_feasible(self, poly_indices):
        return self.route_time(poly_indices) <= self.time_budget

    def max_polygons_per_route(self):
        """Largest k such that visiting the k nearest polygons is feasible."""
        dists = self._dist[self.M, : self.M]
        nearest = list(np.argsort(dists))
        for k in range(self.M, 0, -1):
            if self.is_route_feasible(nearest[:k]):
                return k
        return 0

    # ------------------------------------------------------------------
    # Schedule execution (analytical model)
    # ------------------------------------------------------------------

    def execute_schedule(self, schedule):
        """Return dict {poly_idx: catch_probability} for a given schedule."""
        coverage = {i: 0.0 for i in range(self.M)}
        for i in schedule.all_visited():
            coverage[i] = self.base_coverage_fractions[i]
        return coverage

    def compute_route_timing(self, poly_indices):
        """
        Returns [(t_start, t_end), ...] for each polygon in the route.
        Patrol order determines exactly when each polygon is covered.
        """
        if not poly_indices:
            return []
        t = self.travel_time(self.M, poly_indices[0])
        result = []
        for i, idx in enumerate(poly_indices):
            result.append((t, t + self.coverage_time))
            if i < len(poly_indices) - 1:
                t += self.coverage_time
                t += self.travel_time(poly_indices[i], poly_indices[i + 1])
        return result

    def execute_schedule_with_timing(self, schedule):
        """
        Returns (coverage_dict, timing_dict) where
        timing_dict = {poly_idx: (t_start, t_end)}.
        The timing encodes WHEN each polygon is patrolled within the day.
        """
        coverage = {i: 0.0 for i in range(self.M)}
        timing = {}
        for route in schedule.routes:
            times = self.compute_route_timing(route.polygon_indices)
            for poly_idx, (t_s, t_e) in zip(route.polygon_indices, times):
                coverage[poly_idx] = self.base_coverage_fractions[poly_idx]
                timing[poly_idx] = (t_s, t_e)
        return coverage, timing

    def temporal_catch_factor(self, timing_is_predictable):
        """
        Probability that the patrol window overlaps an attacker's dwell.

        timing_is_predictable=True  (e.g. Greedy always uses same order):
            The attacker learns exact patrol times from observation and
            schedules the intrusion to avoid the patrol window entirely.
            Result: temporal factor -> 0.

        timing_is_predictable=False (randomised order each day):
            The attacker must commit to an arrival time without knowing
            when the patrol window starts.  Using the uniform-placement
            formula: P(overlap) = (coverage_time + dwell_time) / time_budget.
        """
        if timing_is_predictable:
            return 0.0
        return min(1.0, (self.coverage_time + self.dwell_time) / self.time_budget)

    def compute_attacker_profits(self, coverage):
        """
        Expected payoff of attacking each polygon.

        Payoff = v_i * (1 - c_i) - penalty_i * c_i
               = v_i - (v_i + penalty_i) * c_i

        The attacker also has the option NOT to attack (payoff = 0).
        Negative entries here mean attacking that polygon is worse than
        staying home.
        """
        return np.array(
            [
                self.values[i] * (1.0 - coverage.get(i, 0.0))
                - self.penalties[i] * coverage.get(i, 0.0)
                for i in range(self.M)
            ]
        )

    # ------------------------------------------------------------------
    # Route enumeration (used by MaxMin LP defender)
    # ------------------------------------------------------------------

    def enumerate_feasible_single_routes(self, max_k=None):
        """All feasible ordered routes for a single truck."""
        if max_k is None:
            max_k = self.max_polygons_per_route()
        routes = [TruckRoute([])]  # stay at depot
        for k in range(1, max_k + 1):
            for perm in permutations(range(self.M), k):
                if self.is_route_feasible(list(perm)):
                    routes.append(TruckRoute(list(perm)))
        return routes

    # ------------------------------------------------------------------
    # History
    # ------------------------------------------------------------------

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
