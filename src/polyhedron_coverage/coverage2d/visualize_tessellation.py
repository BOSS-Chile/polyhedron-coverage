"""Matplotlib visualizations for 2D graph tessellations and patrol routes."""

import os
import tempfile

_MPLCONFIGDIR = os.path.join(tempfile.gettempdir(), "polyhedron_coverage_mpl")
os.makedirs(_MPLCONFIGDIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _MPLCONFIGDIR)

import matplotlib

matplotlib.use("Agg")

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon as MplPolygon


def _graph_coordinates(graph, pos_attrs):
    x_attr, y_attr = pos_attrs
    xs = []
    ys = []
    for _, data in graph.nodes(data=True):
        if x_attr in data and y_attr in data:
            xs.append(float(data[x_attr]))
            ys.append(float(data[y_attr]))
    return xs, ys


def _sample_sequence(values, limit):
    values = list(values)
    if len(values) <= limit:
        return values
    indices = np.linspace(0, len(values) - 1, limit).astype(int)
    return [values[idx] for idx in indices]


def _plot_graph(ax, graph, pos_attrs, max_edges=2500, max_nodes=3500):
    x_attr, y_attr = pos_attrs
    segments = []
    for u, v in _sample_sequence(graph.edges(), max_edges):
        u_data = graph.nodes[u]
        v_data = graph.nodes[v]
        if x_attr in u_data and y_attr in u_data and x_attr in v_data and y_attr in v_data:
            segments.append(
                (
                    (float(u_data[x_attr]), float(u_data[y_attr])),
                    (float(v_data[x_attr]), float(v_data[y_attr])),
                )
            )
    if segments:
        ax.add_collection(LineCollection(
            segments,
            colors="#8b8f97",
            linewidths=0.28,
            alpha=0.22,
            zorder=1,
        ))

    sampled_nodes = _sample_sequence(graph.nodes(), max_nodes)
    xs = []
    ys = []
    for node in sampled_nodes:
        data = graph.nodes[node]
        if x_attr in data and y_attr in data:
            xs.append(float(data[x_attr]))
            ys.append(float(data[y_attr]))
    if xs and ys:
        ax.scatter(xs, ys, s=2.0, color="#1f2937", alpha=0.38, linewidths=0, zorder=2)


def _plot_hexagons(ax, hex_data, allocations, colors):
    assigned_to = {}
    for drone, hex_ids in allocations.items():
        for hex_id in hex_ids:
            assigned_to[hex_id] = drone

    for hex_id, info in hex_data.items():
        drone = assigned_to.get(hex_id, 0)
        color = colors[drone % len(colors)]
        coords = np.asarray(info["geometry"].exterior.coords[:-1])
        patch = MplPolygon(
            coords,
            closed=True,
            facecolor=color,
            edgecolor="#111827",
            linewidth=0.42,
            alpha=0.28,
            zorder=3,
        )
        ax.add_patch(patch)


def _plot_routes(ax, routes, colors, show_labels=True):
    for drone, route in routes.items():
        color = colors[drone % len(colors)]
        label_pos = None
        for visit in route.get("visits", []):
            patrol = np.asarray(visit["patrol_waypoints"], dtype=float)
            if len(patrol) == 0:
                continue
            ax.plot(
                patrol[:, 0],
                patrol[:, 1],
                color=color,
                linewidth=1.15,
                alpha=0.95,
                zorder=4,
            )
            ax.scatter(
                [patrol[0, 0]],
                [patrol[0, 1]],
                s=6,
                color=color,
                alpha=0.95,
                linewidths=0,
                zorder=5,
            )
            if label_pos is None:
                label_pos = patrol[0]

        if show_labels and label_pos is not None:
            ax.text(
                label_pos[0],
                label_pos[1],
                "D{}".format(drone + 1),
                color=color,
                fontsize=8,
                weight="bold",
                zorder=6,
            )

    if routes:
        first_route = next(iter(routes.values()))
        depot = first_route["waypoints"][0]
        ax.scatter(
            [depot[0]],
            [depot[1]],
            marker="*",
            s=90,
            color="#111827",
            edgecolors="white",
            linewidths=0.7,
            zorder=7,
        )


def _finish_axes(ax, graph, pos_attrs, title):
    xs, ys = _graph_coordinates(graph, pos_attrs)
    if xs and ys:
        pad_x = max((max(xs) - min(xs)) * 0.06, 0.001)
        pad_y = max((max(ys) - min(ys)) * 0.06, 0.001)
        ax.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
        ax.set_ylim(min(ys) - pad_y, max(ys) + pad_y)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    ax.set_xlabel(pos_attrs[0])
    ax.set_ylabel(pos_attrs[1])
    ax.grid(True, alpha=0.15, linewidth=0.4)


def plot_tessellation_patrol(graph, tessellation, allocations, routes, filename,
                             title=None, pos_attrs=("lon", "lat")):
    """Save one tessellation with graph, allocation, and patrol overlay."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    hex_data = tessellation["hexagons"]
    colors = cm.get_cmap("tab10")(np.linspace(0, 1, max(10, len(allocations))))

    fig, ax = plt.subplots(figsize=(10, 10))
    _plot_graph(ax, graph, pos_attrs)
    _plot_hexagons(ax, hex_data, allocations, colors)
    _plot_routes(ax, routes, colors)
    if title is None:
        title = "Santiago 2D Hex Tessellation ({} cells)".format(len(hex_data))
    _finish_axes(ax, graph, pos_attrs, title)
    fig.tight_layout()
    fig.savefig(filename, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_tessellation_size_comparison(graph, results, filename, pos_attrs=("lon", "lat")):
    """Save a side-by-side comparison of multiple tessellation sizes."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    if not results:
        raise ValueError("results must not be empty")

    cols = min(3, len(results))
    rows = int(np.ceil(len(results) / float(cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 6.2 * rows))
    axes = np.asarray(axes).reshape(-1)

    for idx, result in enumerate(results):
        target, tessellation, allocations, routes = result
        ax = axes[idx]
        colors = cm.get_cmap("tab10")(np.linspace(0, 1, max(10, len(allocations))))
        _plot_graph(ax, graph, pos_attrs)
        _plot_hexagons(ax, tessellation["hexagons"], allocations, colors)
        _plot_routes(ax, routes, colors, show_labels=False)
        title = "Target {} | actual {} cells".format(target, tessellation["actual_hexagons"])
        _finish_axes(ax, graph, pos_attrs, title)

    for idx in range(len(results), len(axes)):
        axes[idx].axis("off")

    fig.suptitle("Santiago Hex Tessellation Sizes with Drone Allocation", fontsize=15)
    fig.tight_layout()
    fig.savefig(filename, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _route_position(waypoints, fraction):
    if not waypoints:
        return (0.0, 0.0)
    if len(waypoints) == 1:
        return waypoints[0]

    segment_lengths = []
    total = 0.0
    for idx in range(len(waypoints) - 1):
        start = waypoints[idx]
        end = waypoints[idx + 1]
        length = float(np.hypot(end[0] - start[0], end[1] - start[1]))
        segment_lengths.append(length)
        total += length

    if total <= 0.0:
        return waypoints[0]

    target = min(max(fraction, 0.0), 1.0) * total
    walked = 0.0
    for idx, length in enumerate(segment_lengths):
        if walked + length >= target:
            start = waypoints[idx]
            end = waypoints[idx + 1]
            local = 0.0 if length == 0.0 else (target - walked) / length
            return (
                start[0] + (end[0] - start[0]) * local,
                start[1] + (end[1] - start[1]) * local,
            )
        walked += length
    return waypoints[-1]


def _wave_position(route, wave_idx, wave_fraction):
    visits = route.get("visits", [])
    if not visits:
        return route["depot"]
    if wave_idx >= len(visits):
        return visits[-1]["patrol_waypoints"][-1]
    return _route_position(visits[wave_idx]["patrol_waypoints"], wave_fraction)


def generate_patrol_gif(graph, tessellation, allocations, routes, filename,
                        title=None, pos_attrs=("lon", "lat"), frames=80):
    """Animate drones patrolling one tessellation cell per synchronized wave."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    hex_data = tessellation["hexagons"]
    colors = cm.get_cmap("tab10")(np.linspace(0, 1, max(10, len(allocations))))

    fig, ax = plt.subplots(figsize=(8, 8))
    _plot_graph(ax, graph, pos_attrs)
    _plot_hexagons(ax, hex_data, allocations, colors)
    _plot_routes(ax, routes, colors, show_labels=False)
    if title is None:
        title = "Santiago patrol over {} hex cells".format(len(hex_data))
    _finish_axes(ax, graph, pos_attrs, title)

    drone_dots = {}
    active_outlines = {}
    for drone in sorted(routes):
        color = colors[drone % len(colors)]
        dot, = ax.plot([], [], "o", color=color, markersize=7, zorder=9)
        outline, = ax.plot([], [], "-", color=color, linewidth=2.0, alpha=0.0, zorder=8)
        drone_dots[drone] = dot
        active_outlines[drone] = outline

    title_text = ax.set_title(title)
    wave_count = max((len(route.get("visits", [])) for route in routes.values()), default=0)

    def init():
        for drone in drone_dots:
            drone_dots[drone].set_data([], [])
            active_outlines[drone].set_data([], [])
        title_text.set_text(title)
        return list(drone_dots.values()) + list(active_outlines.values()) + [title_text]

    def update(frame_idx):
        fraction = frame_idx / float(max(frames - 1, 1))
        if wave_count <= 0:
            wave_idx = 0
            wave_fraction = 0.0
        else:
            wave_progress = fraction * wave_count
            wave_idx = min(int(wave_progress), wave_count - 1)
            wave_fraction = 1.0 if wave_progress >= wave_count else wave_progress - wave_idx

        title_text.set_text(
            "{} | wave {}/{}".format(title, min(wave_idx + 1, max(wave_count, 1)), max(wave_count, 1))
        )
        for drone, route in routes.items():
            pos = _wave_position(route, wave_idx, wave_fraction)
            drone_dots[drone].set_data([pos[0]], [pos[1]])

            visits = route.get("visits", [])
            if wave_idx < len(visits):
                coords = np.asarray(hex_data[visits[wave_idx]["hex_id"]]["geometry"].exterior.coords)
                active_outlines[drone].set_alpha(0.95)
                active_outlines[drone].set_data(coords[:, 0], coords[:, 1])
            else:
                active_outlines[drone].set_alpha(0.0)
                active_outlines[drone].set_data([], [])
        return list(drone_dots.values()) + list(active_outlines.values()) + [title_text]

    animation = FuncAnimation(fig, update, frames=frames, init_func=init,
                              blit=True, interval=55)
    writer = PillowWriter(fps=12)
    animation.save(filename, writer=writer)
    plt.close(fig)
