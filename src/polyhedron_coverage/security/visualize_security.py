"""
Visualisation helpers for the security patrol game.

Produces two figures:
  1. Attacker profit over days -- line plot comparing all strategies.
  2. Patrol heatmap -- how often each polygon is visited by each strategy.
  3. World map -- polygon positions, values, and optimal visit probabilities.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rolling_mean(arr, window=10):
    out = np.full(len(arr), np.nan)
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        out[i] = np.mean(arr[start : i + 1])
    return out


# ---------------------------------------------------------------------------
# 1. Attacker profit comparison
# ---------------------------------------------------------------------------

def plot_profit_comparison(results_dict, game, filename="output/security_profit.png"):
    """
    results_dict : {strategy_name: list of day_result dicts}
    Each day_result has key 'profit'.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = cm.tab10(np.linspace(0, 1, len(results_dict)))

    # --- raw + smoothed profit over days ---
    ax = axes[0]
    for (name, results), color in zip(results_dict.items(), colors):
        profits = [r["profit"] for r in results]
        ax.plot(profits, alpha=0.25, color=color, linewidth=0.8)
        smoothed = _rolling_mean(profits, window=15)
        ax.plot(smoothed, label=name, color=color, linewidth=2)

    ax.set_xlabel("Day")
    ax.set_ylabel("Attacker profit")
    ax.set_title("Daily attacker profit (smoothed)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- box plot of profits ---
    ax = axes[1]
    data = [[r["profit"] for r in results] for results in results_dict.values()]
    bp = ax.boxplot(data, patch_artist=True, notch=False)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_xticklabels(list(results_dict.keys()), rotation=20, ha="right")
    ax.set_ylabel("Attacker profit per day")
    ax.set_title("Profit distribution across days")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    plt.close(fig)
    print(f"Saved {filename}")


# ---------------------------------------------------------------------------
# 2. Visit frequency heatmap
# ---------------------------------------------------------------------------

def plot_visit_heatmap(
    results_dict, game, filename="output/security_heatmap.png"
):
    """Show visit frequency per polygon per strategy as a heatmap."""
    M = game.M
    strategies = list(results_dict.keys())
    n_strat = len(strategies)

    freq = np.zeros((n_strat, M))
    for s_idx, (name, results) in enumerate(results_dict.items()):
        for r in results:
            visited = r["schedule"].all_visited()
            for i in visited:
                freq[s_idx, i] += 1
        freq[s_idx] /= max(len(results), 1)

    fig, ax = plt.subplots(figsize=(max(8, M * 1.2), max(4, n_strat * 1.0)))
    im = ax.imshow(freq, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Visit probability")

    ax.set_xticks(range(M))
    ax.set_xticklabels(
        [f"Poly {i}\n(v={game.values[i]:.0f})" for i in range(M)],
        fontsize=8,
    )
    ax.set_yticks(range(n_strat))
    ax.set_yticklabels(strategies)
    ax.set_title("Visit frequency per polygon per strategy")

    for s_idx in range(n_strat):
        for p_idx in range(M):
            ax.text(
                p_idx, s_idx, f"{freq[s_idx, p_idx]:.2f}",
                ha="center", va="center", fontsize=8,
                color="black" if freq[s_idx, p_idx] < 0.6 else "white",
            )

    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    plt.close(fig)
    print(f"Saved {filename}")


# ---------------------------------------------------------------------------
# 3. World map with polygon values
# ---------------------------------------------------------------------------

def plot_world_map(game, maximin_probs=None, filename="output/security_world.png"):
    """
    Draw the polygon map annotated with values and (optionally) the MaxMin
    optimal visit probabilities.
    """
    fig, ax = plt.subplots(figsize=(9, 9))

    cmap = cm.get_cmap("RdYlGn")
    V_max = game.values.max()

    for i, poly in enumerate(game.polygons):
        hull_idx = poly.hull.vertices
        pts = poly.vertices[np.append(hull_idx, hull_idx[0])]
        color = cmap(game.values[i] / V_max)
        ax.fill(pts[:, 0], pts[:, 1], alpha=0.35, color=color)
        ax.plot(pts[:, 0], pts[:, 1], "-", color=color, linewidth=1.5)

        cx, cy = game.poly_centers[i]
        label = f"P{i}\nv={game.values[i]:.0f}"
        if maximin_probs is not None:
            label += f"\np*={maximin_probs[i]:.2f}"
        ax.text(cx, cy, label, ha="center", va="center", fontsize=8,
                fontweight="bold")

    ax.plot(*game.depot_pos, "kX", markersize=14, label="Depot", zorder=5)
    ax.set_aspect("equal")
    ax.set_title("Security patrol world (polygon value = threat level)")
    ax.legend()
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    plt.close(fig)
    print(f"Saved {filename}")


# ---------------------------------------------------------------------------
# 4. RL training curve
# ---------------------------------------------------------------------------

def plot_rl_training(training_rewards, filename="output/security_rl_training.png"):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(training_rewards, alpha=0.3, color="steelblue", linewidth=0.8)
    smoothed = _rolling_mean(training_rewards, window=100)
    ax.plot(smoothed, color="steelblue", linewidth=2, label="Smoothed (100-ep)")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Reward  (−attacker best-response profit)")
    ax.set_title("RL defender training curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    plt.close(fig)
    print(f"Saved {filename}")


# ---------------------------------------------------------------------------
# 5. Summary statistics table (printed, not plotted)
# ---------------------------------------------------------------------------

def _attack_stats(results):
    """Return (attack_rate, catch_rate_given_attack) from a results list."""
    n = len(results)
    attacked = [r for r in results if r["attack_poly"] != -1]
    attack_rate = len(attacked) / n if n else 0.0
    if attacked:
        catch_given_attack = np.mean([r["caught"] for r in attacked])
    else:
        catch_given_attack = 0.0
    return attack_rate, catch_given_attack


def print_summary(results_dict, game):
    print("\n" + "=" * 78)
    print(f"{'Strategy':<22} {'MeanProfit':>10} {'StdProfit':>10} "
          f"{'AttackRate':>11} {'Catch|Atk':>10} {'MaxProfit':>10}")
    print("-" * 78)
    for name, results in results_dict.items():
        profits = np.array([r["profit"] for r in results])
        atk_rate, catch_given_atk = _attack_stats(results)
        print(
            f"{name:<22} {profits.mean():>10.3f} {profits.std():>10.3f} "
            f"{atk_rate:>11.3f} {catch_given_atk:>10.3f} {profits.max():>10.3f}"
        )
    print("=" * 78)
