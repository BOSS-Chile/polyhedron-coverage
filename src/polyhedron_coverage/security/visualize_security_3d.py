"""3D visualisation helpers for cuboid-cell security patrol games."""

import os

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from polyhedron_coverage.coverage3d.cube_tessellation import internal_cell_patrol_waypoints


_CUBE_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)

_CUBE_FACES = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)


def _cell_edges(cell):
    vertices = cell["vertices"]
    return [(vertices[a], vertices[b]) for a, b in _CUBE_EDGES]


def _cell_faces(cell):
    vertices = cell["vertices"]
    return [[vertices[idx] for idx in face] for face in _CUBE_FACES]


def _set_axes_equal(ax, bounds):
    (x0, y0, z0), (x1, y1, z1) = bounds
    spans = [x1 - x0, y1 - y0, z1 - z0]
    max_span = max(spans)
    centers = [(x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0]
    ax.set_xlim(centers[0] - max_span / 2.0, centers[0] + max_span / 2.0)
    ax.set_ylim(centers[1] - max_span / 2.0, centers[1] + max_span / 2.0)
    ax.set_zlim(centers[2] - max_span / 2.0, centers[2] + max_span / 2.0)


def _plot_cells(ax, game, maximin_probs=None):
    cmap = cm.get_cmap("RdYlGn")
    v_max = max(float(game.values.max()), 1e-8)
    all_edges = []

    for i, cell in enumerate(game.cells):
        all_edges.extend(_cell_edges(cell))
        color = cmap(game.values[i] / v_max)
        collection = Poly3DCollection(
            _cell_faces(cell),
            facecolor=color,
            edgecolor="none",
            alpha=0.23,
            zorder=1,
        )
        ax.add_collection3d(collection)

        cx, cy, cz = game.poly_centers[i]
        label = "C{}\nv={:.0f}".format(i, game.values[i])
        if maximin_probs is not None:
            label += "\np*={:.2f}".format(maximin_probs[i])
        ax.text(cx, cy, cz, label, ha="center", va="center", fontsize=7, zorder=8)

    ax.add_collection3d(
        Line3DCollection(all_edges, colors="#334155", linewidths=0.5, alpha=0.35, zorder=2)
    )


def _plot_depot(ax, game):
    base = game.depot_pos
    ax.scatter(
        [base[0]], [base[1]], [base[2]],
        marker="*",
        s=150,
        color="#111827",
        edgecolors="white",
        linewidths=0.9,
        zorder=10,
    )
    ax.text(base[0], base[1], base[2], " depot", fontsize=8, color="#111827")


def plot_security_world_3d(game, maximin_probs=None, filename="output/security3d_world.png"):
    """Save a 3D cuboid-cell security map annotated with target values."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")
    _plot_cells(ax, game, maximin_probs=maximin_probs)
    _plot_depot(ax, game)
    _set_axes_equal(ax, game.tessellation["bounds"])
    ax.set_title("3D security patrol world")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=24, azim=-48)
    fig.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {filename}")


def _route_position(waypoints, fraction):
    if not waypoints:
        return (0.0, 0.0, 0.0)
    if len(waypoints) == 1:
        return waypoints[0]

    lengths = []
    total = 0.0
    for idx in range(len(waypoints) - 1):
        start = np.asarray(waypoints[idx], dtype=float)
        end = np.asarray(waypoints[idx + 1], dtype=float)
        length = float(np.linalg.norm(end - start))
        lengths.append(length)
        total += length
    if total <= 0:
        return waypoints[0]

    target = min(max(fraction, 0.0), 1.0) * total
    walked = 0.0
    for idx, length in enumerate(lengths):
        if walked + length >= target:
            start = np.asarray(waypoints[idx], dtype=float)
            end = np.asarray(waypoints[idx + 1], dtype=float)
            local = 0.0 if length == 0.0 else (target - walked) / length
            pos = start + (end - start) * local
            return (float(pos[0]), float(pos[1]), float(pos[2]))
        walked += length
    return waypoints[-1]


def _schedule_waypoints(game, schedule):
    routes = {}
    for truck_idx, route in enumerate(schedule.routes):
        waypoints = [tuple(game.depot_pos)]
        for cell_idx in route.polygon_indices:
            cell = game.cells[cell_idx]
            waypoints.append(cell["centroid"])
            waypoints.extend(internal_cell_patrol_waypoints(cell, scale=0.45))
        waypoints.append(tuple(game.depot_pos))
        routes[truck_idx] = waypoints
    return routes


def generate_security_patrol_gif(
    game,
    schedule,
    filename="output/security3d_patrol.gif",
    title="3D security patrol",
    frames=60,
):
    """Animate a representative 3D security patrol schedule."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    routes = _schedule_waypoints(game, schedule)
    colors = cm.get_cmap("tab10")(np.linspace(0, 1, max(10, len(routes))))

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    _plot_cells(ax, game)
    _plot_depot(ax, game)
    _set_axes_equal(ax, game.tessellation["bounds"])
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=24, azim=-48)

    dots = {}
    traces = {}
    trace_points = {}
    for truck_idx in sorted(routes):
        color = colors[truck_idx % len(colors)]
        dot, = ax.plot([], [], [], "o", color=color, markersize=7, zorder=10)
        trace, = ax.plot([], [], [], "-", color=color, linewidth=1.5, alpha=0.85, zorder=9)
        dots[truck_idx] = dot
        traces[truck_idx] = trace
        trace_points[truck_idx] = [[], [], []]

    title_text = ax.set_title(title)

    def update(frame_idx):
        fraction = frame_idx / float(max(frames - 1, 1))
        title_text.set_text("{} | progress {:>3.0f}%".format(title, fraction * 100.0))
        for truck_idx, waypoints in routes.items():
            pos = _route_position(waypoints, fraction)
            dots[truck_idx].set_data(np.asarray([pos[0]]), np.asarray([pos[1]]))
            dots[truck_idx].set_3d_properties(np.asarray([pos[2]]))
            trace_points[truck_idx][0].append(pos[0])
            trace_points[truck_idx][1].append(pos[1])
            trace_points[truck_idx][2].append(pos[2])
            traces[truck_idx].set_data(
                np.asarray(trace_points[truck_idx][0]),
                np.asarray(trace_points[truck_idx][1]),
            )
            traces[truck_idx].set_3d_properties(np.asarray(trace_points[truck_idx][2]))
        return list(dots.values()) + list(traces.values()) + [title_text]

    animation = FuncAnimation(fig, update, frames=frames, blit=False, interval=80)
    animation.save(filename, writer=PillowWriter(fps=10))
    plt.close(fig)
    print(f"Saved {filename}")
