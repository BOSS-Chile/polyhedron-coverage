"""
MaxMin (Stackelberg Security Game) defender.

Solves a linear programme to find the optimal *marginal visit probabilities*
p_i ∈ [0, 1] -- the probability that polygon i is visited on any given day --
that minimise the best-response attacker's expected profit:

    min  z
    s.t. v_i * (1 - p_i * f_i) ≤ z   ∀ i        (attacker utility bound)
         Σ p_i ≤ K · N_max              (fleet capacity)
         0 ≤ p_i ≤ 1

where f_i is the analytical coverage fraction achieved in one visit and
N_max is the maximum number of polygons one truck can visit per day.

A daily schedule is then *sampled* to match these target marginals via
weighted greedy route construction.

Reference: Tambe et al., "Security and Game Theory", Cambridge 2011.
"""

import numpy as np
from scipy.optimize import linprog

from ..schedule import TruckRoute, PatrolSchedule
from .base_defender import BaseDefender


class MaximinDefender(BaseDefender):

    def __init__(self):
        self.visit_probs = None   # p_i* from LP solution
        self._fitted = False

    # ------------------------------------------------------------------
    # LP solve
    # ------------------------------------------------------------------

    def fit(self, game):
        M = game.M
        f = game.base_coverage_fractions
        v = game.values
        pen = game.penalties
        N_max = game.max_polygons_per_route()
        capacity = game.num_trucks * N_max

        # Variables: [p_0, ..., p_{M-1}, z]
        n = M + 1
        c_obj = np.zeros(n)
        c_obj[-1] = 1.0  # minimise z

        A_ub, b_ub = [], []

        # Full payoff constraint with penalties:
        #   v_i - (v_i + pen_i)*f_i*p_i - z <= 0
        #   → -(v_i + pen_i)*f_i*p_i - z <= -v_i
        for i in range(M):
            row = np.zeros(n)
            row[i] = -(v[i] + pen[i]) * f[i]
            row[-1] = -1.0
            A_ub.append(row)
            b_ub.append(-v[i])

        # Fleet capacity: Σ p_i <= K*N_max
        cap_row = np.zeros(n)
        cap_row[:M] = 1.0
        A_ub.append(cap_row)
        b_ub.append(float(capacity))

        # z >= 0: attacker can always choose not to attack (payoff = 0)
        bounds = [(0.0, 1.0)] * M + [(0.0, None)]

        result = linprog(
            c_obj,
            A_ub=np.array(A_ub),
            b_ub=np.array(b_ub),
            bounds=bounds,
            method="revised simplex",
        )

        if result.success:
            self.visit_probs = np.clip(result.x[:M], 0.0, 1.0)
        else:
            # Fallback: uniform across capacity
            self.visit_probs = np.full(M, min(1.0, capacity / M))

        self._N_max = N_max
        self._fitted = True

    # ------------------------------------------------------------------
    # Daily schedule sampling
    # ------------------------------------------------------------------

    def select_schedule(self, game):
        if not self._fitted:
            self.fit(game)

        assigned = set()
        routes = []

        for _ in range(game.num_trucks):
            route = []

            # Build a weight vector over unassigned polygons
            weights = self.visit_probs.copy()

            while True:
                # Only consider polygons not yet assigned and still feasible
                eligible = [
                    i
                    for i in range(game.M)
                    if i not in assigned
                    and weights[i] > 1e-9
                    and game.is_route_feasible(route + [i])
                ]
                if not eligible:
                    break

                w = np.array([weights[i] for i in eligible])
                w = w / w.sum()
                chosen = int(np.random.choice(eligible, p=w))

                route.append(chosen)
                assigned.add(chosen)
                # Reduce weight so the same polygon isn't over-represented
                weights[chosen] = 0.0

            routes.append(TruckRoute(route))

        return PatrolSchedule(routes)

    def reset(self):
        self.visit_probs = None
        self._fitted = False
