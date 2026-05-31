"""
Random patrol defender: each truck visits a randomly selected subset of
polygons each day.  The order within each route is also randomised.

Randomisation is the key insight from Stackelberg Security Game theory:
a deterministic patrol is trivially exploitable once the attacker has
observed it for a few days.
"""

import numpy as np

from ..schedule import TruckRoute, PatrolSchedule
from .base_defender import BaseDefender


class RandomDefender(BaseDefender):
    """Uniformly random patrol order, sampled fresh every day."""

    def select_schedule(self, game):
        assigned = set()
        routes = []

        for _ in range(game.num_trucks):
            # Shuffle polygon order
            order = np.random.permutation(game.M).tolist()
            route = []

            for idx in order:
                if idx in assigned:
                    continue
                candidate = route + [idx]
                if game.is_route_feasible(candidate):
                    route.append(idx)
                    assigned.add(idx)

            routes.append(TruckRoute(route))

        return PatrolSchedule(routes)
