"""
RL (REINFORCE) defender.

Key design choices
------------------
1. Multi-day empirical reward
   Reward = -max(0, max_i attacker_profit(emp_cov_i)) where emp_cov_i is
   the rolling mean coverage over the last `history_len` days (including
   today).  This forces the policy to learn a *mixed strategy* across days:
   always covering the same zones lets the adaptive attacker exploit the
   uncovered ones, driving reward down.

2. Correct masked policy gradient
   Actions are sampled from the masked distribution pi_masked (infeasible
   actions zeroed out).  The gradient uses d log pi_masked / d logits =
   I[j==a] - pi_masked[j], NOT the unmasked softmax gradient.

3. History-aware state
   Per-polygon empirical coverage from the last K days is included as a
   state feature so the agent knows which zones are "overdue".

4. Remaining-time tracking
   The remaining time budget is decremented correctly as the truck visits
   each polygon, giving accurate feasibility signals in the state.

5. LR schedule + gradient clipping
   Learning rate decays from lr to lr_final over training; gradients are
   norm-clipped for stability.
"""

import numpy as np

from ..schedule import TruckRoute, PatrolSchedule
from .base_defender import BaseDefender


# ---------------------------------------------------------------------------
# Neural-network policy (pure numpy)
# ---------------------------------------------------------------------------

def _softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


class _PolicyNet:
    """Two-layer MLP with tanh hidden layer."""

    def __init__(self, state_dim, action_dim, hidden_dim=128, lr=3e-3):
        # He initialisation
        scale1 = np.sqrt(2.0 / state_dim)
        self.W1 = np.random.randn(state_dim, hidden_dim) * scale1
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, action_dim) * 0.01
        self.b2 = np.zeros(action_dim)
        self.lr = lr

    def forward(self, s):
        self._s = s
        self._h = np.tanh(s @ self.W1 + self.b1)
        logits = self._h @ self.W2 + self.b2
        self._probs = _softmax(logits)
        return self._probs

    def masked_log_prob_grad(self, action, mask):
        """
        Gradient of log pi_masked(action | s) w.r.t. network parameters.

        pi_masked[j] = pi[j]*mask[j] / sum_k(pi[k]*mask[k])

        d log pi_masked(a) / d logit_j = I[j==a] - pi_masked[j]

        This is the correct gradient when actions are sampled from the
        masked distribution, NOT from the raw softmax.
        """
        probs = self._probs
        masked = probs * mask
        total = masked.sum()
        if total < 1e-12:
            total = 1.0
        masked = masked / total

        log_prob = float(np.log(masked[action] + 1e-10))

        d_logits = -masked.copy()
        d_logits[action] += 1.0

        g_W2 = np.outer(self._h, d_logits)
        g_b2 = d_logits.copy()
        d_h = self.W2 @ d_logits
        d_z1 = d_h * (1.0 - self._h ** 2)
        g_W1 = np.outer(self._s, d_z1)
        g_b1 = d_z1.copy()

        return g_W1, g_b1, g_W2, g_b2, log_prob

    def update(self, grads, advantages, max_grad_norm=2.0):
        dW1 = np.zeros_like(self.W1)
        db1 = np.zeros_like(self.b1)
        dW2 = np.zeros_like(self.W2)
        db2 = np.zeros_like(self.b2)

        n = max(len(grads), 1)
        for (gW1, gb1, gW2, gb2), adv in zip(grads, advantages):
            dW1 += adv * gW1
            db1 += adv * gb1
            dW2 += adv * gW2
            db2 += adv * gb2

        # Global gradient norm clipping
        total_norm = np.sqrt(
            np.sum(dW1**2) + np.sum(db1**2) +
            np.sum(dW2**2) + np.sum(db2**2)
        )
        clip = max_grad_norm * n
        if total_norm > clip:
            scale = clip / total_norm
            dW1, db1, dW2, db2 = dW1*scale, db1*scale, dW2*scale, db2*scale

        self.W1 += self.lr * dW1 / n
        self.b1 += self.lr * db1 / n
        self.W2 += self.lr * dW2 / n
        self.b2 += self.lr * db2 / n


# ---------------------------------------------------------------------------
# RLDefender
# ---------------------------------------------------------------------------

class RLDefender(BaseDefender):
    """
    REINFORCE policy-gradient defender with multi-day empirical reward.

    Parameters
    ----------
    num_episodes : int
        Training episodes (one episode = one patrol day).
    hidden_dim : int
        Hidden layer width.
    lr : float
        Initial learning rate.
    lr_final : float
        Final learning rate (exponential decay).
    entropy_coef : float
        Weight of entropy bonus on masked action distribution.
    history_len : int
        Rolling window length for empirical coverage.
    """

    def __init__(
        self,
        num_episodes=10000,
        hidden_dim=128,
        lr=3e-3,
        lr_final=1e-4,
        entropy_coef=0.05,
        history_len=15,
    ):
        self.num_episodes = num_episodes
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.lr_final = lr_final
        self.entropy_coef = entropy_coef
        self.history_len = history_len

        self._net = None
        self._trained = False
        self._cov_history = []   # maintained across training AND deployment
        self.training_rewards = []

    # ------------------------------------------------------------------
    # State encoding
    # ------------------------------------------------------------------

    def _state_dim(self, game):
        # 1 (time) + coordinate dimension + M * 6 (per-target features)
        return 1 + len(game.depot_pos) + game.M * 6

    def _encode_state(self, game, current_poly, visited, remaining_time, emp_cov):
        M = game.M
        V_max = game.values.max() + 1e-8
        A_max = game.poly_areas.max() + 1e-8
        D_max = game._dist.max() + 1e-8

        cur_pos = (game.poly_centers[current_poly]
                   if current_poly < M else game.depot_pos)
        map_center = game.poly_centers.mean(axis=0)
        rel = (cur_pos - map_center) / (D_max / 2.0 + 1e-8)

        features = [remaining_time / game.time_budget]
        features.extend(rel.tolist())

        src = current_poly if current_poly < M else M
        for i in range(M):
            features.extend([
                game.values[i] / V_max,
                game.poly_areas[i] / A_max,
                game._dist[src, i] / D_max,
                float(i in visited),
                float(game.base_coverage_fractions[i]),
                float(emp_cov.get(i, 0.0)),  # historical visit frequency
            ])

        return np.array(features, dtype=float)

    # ------------------------------------------------------------------
    # Single-truck route planning
    # ------------------------------------------------------------------

    def _plan_truck_route(self, game, already_assigned, emp_cov):
        """
        Returns (TruckRoute, trajectory).
        trajectory = list of (action, grads_tuple, entropy_of_masked_dist)
        """
        M = game.M
        route = []
        current = M      # start at depot
        remaining = game.time_budget
        visited_today = set(already_assigned)
        trajectory = []

        while True:
            state = self._encode_state(
                game, current, visited_today, remaining, emp_cov
            )
            probs = self._net.forward(state)

            # Build feasibility mask
            mask = np.zeros(M + 1)
            mask[M] = 1.0   # stop is always valid
            for i in range(M):
                if i not in visited_today and game.is_route_feasible(route + [i]):
                    mask[i] = 1.0

            masked = probs * mask
            total = masked.sum()
            if total < 1e-12:
                break
            masked = masked / total

            # Always stochastic -- randomness is the defender's weapon
            action = int(np.random.choice(M + 1, p=masked))

            grads = self._net.masked_log_prob_grad(action, mask.copy())[:4]
            ent = -float(np.sum(masked * np.log(masked + 1e-10)))
            trajectory.append((action, grads, ent))

            if action == M:   # stop
                break

            # Update remaining time
            travel = game.travel_time(current, action)
            remaining -= travel + game.coverage_time
            route.append(action)
            visited_today.add(action)
            current = action

        return TruckRoute(route), trajectory

    # ------------------------------------------------------------------
    # Reward: empirical attacker profit
    # ------------------------------------------------------------------

    def _compute_reward(self, game, coverage_today, cov_history_before):
        """
        Reward = negative adaptive-attacker profit given empirical coverage.

        Uses the rolling mean of (cov_history_before + today), so the
        reward reflects the long-run impact of today's patrol choice.
        Falls back to oracle single-day reward during the warm-up phase.
        """
        combined = cov_history_before[-self.history_len:] + [coverage_today]
        if len(combined) >= 5:
            emp = {
                i: np.mean([c.get(i, 0.0) for c in combined])
                for i in range(game.M)
            }
        else:
            emp = coverage_today   # warm-up: oracle best-response

        profits = game.compute_attacker_profits(emp)
        return -max(0.0, float(np.max(profits)))

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, game):
        self._net = _PolicyNet(
            self._state_dim(game), game.M + 1, self.hidden_dim, self.lr
        )

        # Exponential LR decay
        lr_decay = (self.lr_final / self.lr) ** (
            1.0 / max(self.num_episodes - 1, 1)
        )

        baseline = 0.0
        alpha_b = 0.05
        cov_history = []

        print(f"  Training RL defender for {self.num_episodes} episodes...")

        for ep in range(self.num_episodes):
            # Empirical coverage from past days (before today)
            if cov_history:
                recent = cov_history[-self.history_len:]
                emp_cov = {
                    i: np.mean([c.get(i, 0.0) for c in recent])
                    for i in range(game.M)
                }
            else:
                emp_cov = {i: 0.0 for i in range(game.M)}

            # Rollout all trucks
            all_steps = []
            assigned = set()
            for _ in range(game.num_trucks):
                _, traj = self._plan_truck_route(game, assigned, emp_cov)
                for a, g, e in traj:
                    if a < game.M:
                        assigned.add(a)
                all_steps.extend(traj)

            # Coverage from this episode
            coverage = {i: 0.0 for i in range(game.M)}
            for a, g, e in all_steps:
                if a < game.M:
                    coverage[a] = game.base_coverage_fractions[a]

            # Reward from empirical coverage (includes today)
            reward = self._compute_reward(game, coverage, cov_history)

            # Entropy bonus (encourages exploration)
            if all_steps:
                avg_ent = float(np.mean([e for _, _, e in all_steps]))
                reward += self.entropy_coef * avg_ent

            self.training_rewards.append(reward)

            # REINFORCE update with running baseline
            advantage = reward - baseline
            baseline = (1 - alpha_b) * baseline + alpha_b * reward

            grads = [g for _, g, _ in all_steps]
            advantages = [advantage] * len(grads)
            self._net.update(grads, advantages)

            # Update history and LR
            cov_history.append(coverage)
            if len(cov_history) > self.history_len + 5:
                cov_history.pop(0)
            self._net.lr *= lr_decay

            if (ep + 1) % 2000 == 0:
                mean_r = np.mean(self.training_rewards[-500:])
                print(
                    f"    Episode {ep+1:5d}/{self.num_episodes}  "
                    f"mean reward (last 500) = {mean_r:.3f}  "
                    f"lr = {self._net.lr:.2e}"
                )

        # Carry training history into deployment
        self._cov_history = list(cov_history)
        self._trained = True
        print("  RL training complete.")

    # ------------------------------------------------------------------
    # Deployment
    # ------------------------------------------------------------------

    def select_schedule(self, game):
        if not self._trained:
            self.train(game)

        if self._cov_history:
            recent = self._cov_history[-self.history_len:]
            emp_cov = {
                i: np.mean([c.get(i, 0.0) for c in recent])
                for i in range(game.M)
            }
        else:
            emp_cov = {i: 0.0 for i in range(game.M)}

        routes = []
        assigned = set()
        for _ in range(game.num_trucks):
            route, _ = self._plan_truck_route(game, assigned, emp_cov)
            for idx in route.polygon_indices:
                assigned.add(idx)
            routes.append(route)

        return PatrolSchedule(routes)

    def on_day_end(self, game, result):
        """Track deployment coverage so the agent stays history-aware."""
        if self._trained:
            self._cov_history.append(result["coverage"])
            if len(self._cov_history) > self.history_len + 5:
                self._cov_history.pop(0)

    def reset(self):
        self._net = None
        self._trained = False
        self._cov_history = []
        self.training_rewards = []
