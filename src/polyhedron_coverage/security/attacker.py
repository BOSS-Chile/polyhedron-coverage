"""
Attacker agents for the security patrol game.

Payoff model
------------
  attack polygon i:  E[payoff] = v_i*(1-c_i) - penalty_i*c_i
  no attack:         payoff = 0

All attackers return -1 to indicate "no attack" when every polygon has
non-positive expected payoff (staying home is strictly better).

Three attacker types:

  UniformAttacker      -- random polygon each day, never stays home (baseline).
  BestResponseAttacker -- oracle: knows expected coverage, attacks argmax payoff.
  AdaptiveAttacker     -- learns expected coverage empirically from history.
"""

import numpy as np

NO_ATTACK = -1  # sentinel: attacker chooses not to intrude


class UniformAttacker:
    """Random polygon every day, never opts out (naive baseline)."""

    def select_target(self, game, coverage, defender=None):
        return np.random.randint(0, game.M)

    def observe_day(self, coverage):
        pass

    def reset(self):
        pass


class BestResponseAttacker:
    """
    Oracle attacker: knows the current expected coverage vector and attacks
    the polygon with the highest expected payoff, or stays home if all are
    non-positive.
    """

    def select_target(self, game, coverage, defender=None):
        profits = game.compute_attacker_profits(coverage)
        best = float(np.max(profits))
        if best <= 0.0:
            return NO_ATTACK
        return int(np.argmax(profits))

    def observe_day(self, coverage):
        pass

    def reset(self):
        pass


class AdaptiveAttacker:
    """
    Empirically estimates expected coverage from observed patrol history and
    attacks the polygon with the highest estimated expected payoff.

    Warm-up phase: attacks randomly while building estimates.
    Exploit phase: uses empirical estimates; returns NO_ATTACK if all payoffs
                   are estimated to be <= 0.
    """

    def __init__(self, warmup_days=10, learning_rate=0.2):
        self.warmup_days = warmup_days
        self.lr = learning_rate
        self._empirical_coverage = {}
        self._day = 0

    def observe_day(self, coverage):
        for i, c in coverage.items():
            if i not in self._empirical_coverage:
                self._empirical_coverage[i] = c
            else:
                self._empirical_coverage[i] = (
                    (1 - self.lr) * self._empirical_coverage[i] + self.lr * c
                )
        self._day += 1

    def select_target(self, game, coverage, defender=None):
        if self._day < self.warmup_days or not self._empirical_coverage:
            return np.random.randint(0, game.M)

        ec = self._empirical_coverage
        profits = np.array(
            [
                game.values[i] * (1.0 - ec.get(i, 0.0))
                - game.penalties[i] * ec.get(i, 0.0)
                for i in range(game.M)
            ]
        )
        best = float(np.max(profits))
        if best <= 0.0:
            return NO_ATTACK
        return int(np.argmax(profits))

    def reset(self):
        self._empirical_coverage = {}
        self._day = 0
