"""
Security Patrol Game Simulation.

Scenario
--------
A defender operates K trucks, each carrying N drones, to inspect M polygons
(buildings, fields, facilities) within a fixed daily time window.  Each day
the defender must choose a patrol route; an adversary (attacker) picks a
polygon to intrude and collects a value v_i if not detected.

The key challenge: the attacker can observe patrol patterns over multiple days
and exploit any predictable schedule.  The defender therefore needs a
*randomised* daily strategy to minimise the attacker's expected profit.

Strategies compared
-------------------
  Greedy       - deterministic: always patrol the highest-value polygons first.
  Random       - uniformly random route sampled each day.
  MaxMin (LP)  - Stackelberg Security Game equilibrium via linear programming.
  RL (REINFORCE) - policy-gradient agent trained adversarially.

Attacker types
--------------
  Best-response (oracle) - attacks the polygon with highest expected profit
                           given today's coverage (worst-case evaluation).
  Adaptive               - estimates coverage empirically from history and
                           exploits it (realistic evaluation).

Outputs saved to output/
  security_world.png       - polygon map with values and MaxMin probabilities
  security_profit.png      - attacker profit over days (all strategies)
  security_heatmap.png     - visit frequency per polygon per strategy
  security_rl_training.png - RL reward during training
"""

import os
import numpy as np

from polyhedron_coverage.coverage2d.polygon_2d import ConvexPolygon2D
from polyhedron_coverage.security.game_env import SecurityGame
from polyhedron_coverage.security.attacker import AdaptiveAttacker, NO_ATTACK
from polyhedron_coverage.security.strategies.greedy_defender import GreedyDefender
from polyhedron_coverage.security.strategies.random_defender import RandomDefender
from polyhedron_coverage.security.strategies.maximin_defender import MaximinDefender
from polyhedron_coverage.security.strategies.rl_defender import RLDefender
from polyhedron_coverage.security.visualize_security import (
    plot_profit_comparison,
    plot_visit_heatmap,
    plot_world_map,
    plot_rl_training,
    print_summary,
)

os.makedirs("output", exist_ok=True)


# ---------------------------------------------------------------------------
# World factory -- generates larger polygons than the logistics World
# so that coverage fractions are realistically below 1.0
# ---------------------------------------------------------------------------

class _SimpleWorld:
    def __init__(self, polygons, depot_pos):
        self.polygons = polygons
        self.depot_pos = np.array(depot_pos)


def create_security_world(
    num_polygons=6,
    map_size=200,
    min_dist=50.0,
    radius_range=(12, 22),
    depot_pos=(0.0, 0.0),
):
    """Create a World whose polygons are large enough for partial coverage."""
    polygons = []
    depot = np.array(depot_pos, dtype=float)
    r_lo, r_hi = radius_range

    attempts = 0
    while len(polygons) < num_polygons and attempts < 3000:
        attempts += 1
        center = np.random.uniform(-map_size / 2, map_size / 2, 2)

        if np.linalg.norm(center - depot) < min_dist:
            continue

        overlap = False
        for poly in polygons:
            if np.linalg.norm(center - np.mean(poly.vertices, axis=0)) < min_dist:
                overlap = True
                break
        if overlap:
            continue

        num_pts = np.random.randint(6, 10)
        # Sort angles so the convex hull wraps correctly
        phi = np.sort(np.random.uniform(0, 2 * np.pi, num_pts))
        r = np.random.uniform(r_lo, r_hi, num_pts)
        verts = np.column_stack([center[0] + r * np.cos(phi),
                                  center[1] + r * np.sin(phi)])
        try:
            poly = ConvexPolygon2D(verts, grid_resolution=1.0)
            polygons.append(poly)
        except Exception:
            continue

    if len(polygons) < num_polygons:
        raise RuntimeError(
            f"Could only place {len(polygons)}/{num_polygons} polygons. "
            "Try reducing min_dist or increasing map_size."
        )

    return _SimpleWorld(polygons, depot)


# ---------------------------------------------------------------------------
# Simulation runner
# ---------------------------------------------------------------------------

def run_multi_day_game(game, defender, attacker, num_days):
    """
    Simulate num_days of the patrol game.

    Returns a list of dicts with keys: day, schedule, coverage,
    attack_poly, caught, profit.
    """
    results = []
    game.reset_history()
    attacker.reset()
    # NOTE: defender.reset() is intentionally NOT called here so that
    # pre-trained models (RL, MaxMin LP) persist across evaluation runs.

    for day in range(num_days):
        schedule = defender.select_schedule(game)
        coverage = game.execute_schedule(schedule)

        attack_poly = attacker.select_target(game, coverage)

        if attack_poly == NO_ATTACK:
            caught = False
            profit = 0.0
        else:
            catch_prob = coverage.get(attack_poly, 0.0)
            caught = bool(np.random.random() < catch_prob)
            if caught:
                profit = -float(game.penalties[attack_poly])
            else:
                profit = float(game.values[attack_poly])

        result = {
            "day": day,
            "schedule": schedule,
            "coverage": coverage,
            "attack_poly": attack_poly,
            "caught": caught,
            "profit": profit,
        }
        results.append(result)
        game.record_day(schedule, coverage, attack_poly, caught, profit)
        attacker.observe_day(coverage)
        defender.on_day_end(game, result)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 65)
    print("Security Patrol Game Simulation")
    print("=" * 65)

    # -- World ------------------------------------------------------------
    # Large polygons (radius 12-22 units) so coverage fractions are
    # meaningfully below 1.0 and partial detection is modelled.
    np.random.seed(7)
    world = create_security_world(
        num_polygons=6, map_size=200, min_dist=55.0, radius_range=(12, 22)
    )
    print(f"Generated {len(world.polygons)} patrol polygons.")

    # -- Game parameters ---------------------------------------------------
    # Values represent "attacker reward" for successful intrusion;
    # higher = more attractive target.
    values = [10.0, 8.0, 6.0, 5.0, 4.0, 3.0]
    penalties = values  # symmetric cost if caught

    # Fleet -- 2 trucks, 1 drone each; time budget limits visits to 2 per truck
    # so only 4 of 6 polygons are covered each day (creates meaningful game).
    num_trucks = 2
    drones_per_truck = 1
    truck_speed = 3.0
    drone_view_radius = 1.5
    coverage_time = 60.0        # seconds of drone coverage per polygon visit
    time_budget = 220.0         # total seconds available per day
    dwell_time = 20.0           # how long attacker stays inside a polygon

    game = SecurityGame(
        polygons=world.polygons,
        values=values,
        penalties=penalties,
        depot_pos=world.depot_pos,
        truck_speed=truck_speed,
        num_trucks=num_trucks,
        drones_per_truck=drones_per_truck,
        drone_view_radius=drone_view_radius,
        time_budget=time_budget,
        coverage_time=coverage_time,
        dwell_time=dwell_time,
    )

    # Diagnostics
    N_max = game.max_polygons_per_route()
    capacity = num_trucks * N_max
    print(f"\nFleet capacity: {num_trucks} trucks x {N_max} polygons/truck "
          f"= {capacity} visits/day  (M={game.M} polygons total)")
    print("\nPolygon details:")
    print(f"  {'Poly':>4}  {'Value':>6}  {'Area':>8}  {'CovFrac':>8}")
    for i in range(game.M):
        print(f"  {i:>4}  {game.values[i]:>6.1f}  "
              f"{game.poly_areas[i]:>8.1f}  "
              f"{game.base_coverage_fractions[i]:>8.3f}")

    if capacity >= game.M:
        print("\n[WARNING] Trucks can visit all polygons every day -- "
              "the game is trivially solvable.  Consider increasing "
              "coverage_time or map_size for a harder scenario.")

    # -- Attacker ---------------------------------------------------------
    # Evaluate each strategy against an adaptive attacker (realistic) and
    # report best-response metrics.
    num_eval_days = 100

    # -- Strategies --------------------------------------------------------
    maximin = MaximinDefender()
    maximin.fit(game)

    print("\nOptimal MaxMin visit probabilities (LP):")
    for i, p in enumerate(maximin.visit_probs):
        print(f"  Polygon {i} (v={game.values[i]:.0f}): p* = {p:.3f}")

    rl_defender = RLDefender()
    print("\nPre-training RL defender...")
    rl_defender.train(game)

    strategies = {
        "Greedy": GreedyDefender(),
        "Random": RandomDefender(),
        "MaxMin (LP)": maximin,
        "RL (REINFORCE)": rl_defender,
    }

    # -- Evaluation --------------------------------------------------------
    def _stats(results):
        n = len(results)
        mean_p = np.mean([r["profit"] for r in results])
        attacked = [r for r in results if r["attack_poly"] != NO_ATTACK]
        atk_rate = len(attacked) / n
        catch_given_atk = (np.mean([r["caught"] for r in attacked])
                           if attacked else 0.0)
        return mean_p, atk_rate, catch_given_atk

    print(f"\nEvaluating strategies for {num_eval_days} days each "
          "(adaptive attacker) ...")
    print(f"  {'Strategy':<22} {'MeanProfit':>11} {'AttackRate':>11} "
          f"{'Catch|Atk':>10}")

    adaptive_results = {}
    for name, defender in strategies.items():
        attacker = AdaptiveAttacker(warmup_days=10, learning_rate=0.3)
        results = run_multi_day_game(game, defender, attacker, num_eval_days)
        adaptive_results[name] = results
        mean_p, atk_rate, catch_given_atk = _stats(results)
        print(f"  {name:<22} {mean_p:>11.3f} {atk_rate:>11.3f} "
              f"{catch_given_atk:>10.3f}")

    # -- Timing analysis ---------------------------------------------------
    # Show what the SAME schedule looks like with vs without timing awareness.
    # Key insight: a fixed patrol ORDER leaks exact patrol windows to the
    # attacker.  Once the attacker knows the schedule they arrive just after
    # the drones leave -> spatial coverage becomes irrelevant.
    print("\n--- Timing analysis (single representative day) ---")
    tf_rand = game.temporal_catch_factor(timing_is_predictable=False)
    tf_det  = game.temporal_catch_factor(timing_is_predictable=True)
    print(f"  Attacker dwell time : {game.dwell_time:.0f}s")
    print(f"  Coverage window     : {game.coverage_time:.0f}s  "
          f"(out of {game.time_budget:.0f}s budget)")
    print(f"  Temporal factor (randomised order) : {tf_rand:.3f}")
    print(f"  Temporal factor (fixed order)      : {tf_det:.3f}  "
          f"<-- attacker learns schedule and avoids patrol")

    from polyhedron_coverage.security.strategies.greedy_defender import GreedyDefender as _GD
    from polyhedron_coverage.security.strategies.random_defender import RandomDefender as _RD
    _greedy_sched  = _GD().select_schedule(game)
    _random_sched  = _RD().select_schedule(game)
    _, g_timing = game.execute_schedule_with_timing(_greedy_sched)
    _, r_timing = game.execute_schedule_with_timing(_random_sched)

    print("\n  Greedy patrol windows (same every day -- attacker can learn this):")
    for poly_idx, (ts, te) in sorted(g_timing.items()):
        print(f"    Polygon {poly_idx} (v={game.values[poly_idx]:.0f}): "
              f"t=[{ts:.0f}, {te:.0f}]  "
              f"-> attacker arrives at t={te:.0f} with zero risk")

    print("\n  Random patrol windows (change daily -- attacker faces uncertainty):")
    for poly_idx, (ts, te) in sorted(r_timing.items()):
        print(f"    Polygon {poly_idx} (v={game.values[poly_idx]:.0f}): "
              f"t=[{ts:.0f}, {te:.0f}]  "
              f"-> timing unknown tomorrow")

    print(f"\n  Timing-adjusted catch probs (spatial_frac * temporal_factor):")
    print(f"  {'Polygon':<10} {'Spatial f':>10} "
          f"{'Fixed-order p(catch)':>22} {'Random-order p(catch)':>22}")
    for i in range(game.M):
        fi = game.base_coverage_fractions[i]
        print(f"  {i:<10} {fi:>10.3f} "
              f"{fi * tf_det:>22.3f} {fi * tf_rand:>22.3f}")

    print()
    print("  => For the Greedy defender, spatial coverage is wasted once")
    print("     the attacker has observed the patrol for a few days.")
    print(f"     Randomised strategies (Random, MaxMin, RL) preserve a "
          f"temporal catch factor of {tf_rand:.2f}.")

    # -- Outputs -----------------------------------------------------------
    print_summary(adaptive_results, game)

    plot_world_map(game, maximin_probs=maximin.visit_probs,
                   filename="output/security_world.png")
    plot_profit_comparison(adaptive_results, game,
                           filename="output/security_profit_adaptive.png")
    plot_visit_heatmap(adaptive_results, game,
                       filename="output/security_heatmap.png")
    plot_rl_training(rl_defender.training_rewards,
                     filename="output/security_rl_training.png")

    # -- Parameter sensitivity analysis ------------------------------------
    parameter_sensitivity(world, values, penalties)

    print("\nDone. All outputs saved to output/.")


# ---------------------------------------------------------------------------
# Parameter sensitivity analysis
# ---------------------------------------------------------------------------

def parameter_sensitivity(world, values, penalties):
    """
    Sweep key parameters to show their effect on MaxMin catch rate.

    Three knobs are explored independently:
      K            - number of trucks          (breadth: how many zones per day)
      coverage_time - seconds spent per polygon (depth vs breadth trade-off)
      drone_view_radius - drone sensor range    (depth: fraction covered per visit)

    Theoretical catch bound  = min(1, K*N_max/M) * f_avg
    Deterrence threshold     = capacity/M * f_avg >= 0.5  (with symmetric penalties)
    """
    base = dict(
        depot_pos=world.depot_pos,
        truck_speed=3.0,
        num_trucks=2,
        drones_per_truck=1,
        drone_view_radius=1.5,
        time_budget=220.0,
        coverage_time=60.0,
        dwell_time=20.0,
    )
    M = len(world.polygons)

    def run_one(label, kwargs):
        game = SecurityGame(
            polygons=world.polygons,
            values=values,
            penalties=penalties,
            **kwargs,
        )
        N_max    = game.max_polygons_per_route()
        capacity = kwargs["num_trucks"] * N_max
        cap_ratio = capacity / M
        f_avg    = game.base_coverage_fractions.mean()
        theory   = min(1.0, cap_ratio) * f_avg
        deterred = cap_ratio * f_avg >= 0.5   # both penalties = values

        defender = MaximinDefender()
        defender.fit(game)
        attacker = AdaptiveAttacker(warmup_days=10, learning_rate=0.3)
        results  = run_multi_day_game(game, defender, attacker, 60)

        attacked = [r for r in results if r["attack_poly"] != NO_ATTACK]
        atk_rate  = len(attacked) / len(results)
        catch_cond = (np.mean([r["caught"] for r in attacked])
                      if attacked else float("nan"))
        mean_p   = np.mean([r["profit"] for r in results])

        return (label, N_max, cap_ratio, f_avg, theory,
                deterred, atk_rate, catch_cond, mean_p)

    hdr = (f"  {'Config':<24} {'N_max':>5} {'Cap/M':>6} {'f_avg':>6} "
           f"{'Theory':>7} {'Detrd':>6} {'AtkRt':>6} {'Ctch|A':>7} {'Profit':>7}")
    sep = "  " + "-" * (len(hdr) - 2)

    # ---- vary num_trucks ---------------------------------------------------
    print("\n--- Sensitivity: number of trucks (K) ---")
    print(hdr); print(sep)
    for K in [1, 2, 3, 4]:
        row = run_one(f"K={K} trucks",
                      dict(base, num_trucks=K))
        _print_row(*row)

    # ---- vary coverage_time (breadth vs depth trade-off) ------------------
    print("\n--- Sensitivity: coverage_time per polygon ---")
    print("  (shorter = more polygons per day but lower spatial coverage)")
    print(hdr); print(sep)
    for ct in [20, 40, 60, 90]:
        row = run_one(f"cov_time={ct}s",
                      dict(base, coverage_time=ct))
        _print_row(*row)

    # ---- vary drone_view_radius (depth only) --------------------------------
    print("\n--- Sensitivity: drone view radius ---")
    print("  (larger radius = higher spatial coverage fraction f_i per visit)")
    print(hdr); print(sep)
    for r in [0.8, 1.0, 1.5, 2.0, 2.5]:
        row = run_one(f"view_r={r}",
                      dict(base, drone_view_radius=r))
        _print_row(*row)

    print()
    print("  Cap/M  = capacity ratio; >= 1 means every zone reachable daily")
    print("  Theory = min(1, Cap/M) * f_avg  (upper bound on catch rate)")
    print("  Detrd  = True when Cap/M * f_avg >= 0.5 (attacker fully deterred)")
    print("  Ctch|A = catch rate GIVEN the attacker chose to attack")


def _print_row(label, N_max, cap_ratio, f_avg, theory,
               deterred, atk_rate, catch_cond, mean_p):
    det_str = "YES" if deterred else "no"
    catch_str = f"{catch_cond:.3f}" if not (catch_cond != catch_cond) else "  n/a"
    print(f"  {label:<24} {N_max:>5} {cap_ratio:>6.2f} {f_avg:>6.3f} "
          f"{theory:>7.3f} {det_str:>6} {atk_rate:>6.2f} "
          f"{catch_str:>7} {mean_p:>7.3f}")


if __name__ == "__main__":
    main()
