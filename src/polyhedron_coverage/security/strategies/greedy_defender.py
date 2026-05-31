"""
Greedy defender: each truck greedily visits the highest-value unvisited
polygon that still fits within the remaining time budget.

This is the simplest deterministic strategy and is easily exploited by a
rational attacker who observes the patrol pattern over several days.
"""

import numpy as np

from ..schedule import TruckRoute, PatrolSchedule
from .base_defender import BaseDefender


class GreedyDefender(BaseDefender):
    """Always allocate patrol time to the highest-value unvisited polygons."""

    def select_schedule(self, game):
        assigned = set()
        routes = []

        for _ in range(game.num_trucks):
            route = []
            remaining = game.time_budget
            current = game.M  # depot index

            # Sort polygons by value descending; break ties by proximity
            priority = sorted(
                range(game.M),
                key=lambda i: (-game.values[i], game._dist[game.M, i]),
            )

            for idx in priority:
                if idx in assigned:
                    continue
                # Check if visiting idx next still lets us return to depot
                candidate = route + [idx]
                if game.is_route_feasible(candidate):
                    route.append(idx)
                    assigned.add(idx)
                    current = idx

            routes.append(TruckRoute(route))

        return PatrolSchedule(routes)
