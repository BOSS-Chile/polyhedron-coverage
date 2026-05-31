"""3D cube tessellation and patrol visualizations."""

import os
import tempfile

import matplotlib

_MPLCONFIGDIR = os.path.join(tempfile.gettempdir(), "polyhedron_coverage_mpl")
os.makedirs(_MPLCONFIGDIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _MPLCONFIGDIR)
matplotlib.use("Agg")

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection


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


def _plot_cells(ax, tessellation, allocations, colors):
    assigned_to = {}
    for drone, cell_ids in allocations.items():
        for cell_id in cell_ids:
            assigned_to[cell_id] = drone

    all_edges = []
    for cell_id, cell in tessellation["cells"].items():
        all_edges.extend(_cell_edges(cell))
        drone = assigned_to.get(cell_id)
        if drone is None:
            continue
        face_collection = Poly3DCollection(
            _cell_faces(cell),
            facecolor=colors[drone % len(colors)],
            edgecolor="none",
            alpha=0.055,
            zorder=1,
        )
        ax.add_collection3d(face_collection)

    ax.add_collection3d(Line3DCollection(
        all_edges,
        colors="#64748b",
        linewidths=0.35,
        alpha=0.18,
        zorder=2,
    ))


def _plot_cell_patrols(ax, routes, colors):
    for drone, route in routes.items():
        color = colors[drone % len(colors)]
        for visit in route.get("visits", []):
            patrol = np.asarray(visit["patrol_waypoints"], dtype=float)
            if len(patrol) == 0:
                continue
            ax.plot(
                patrol[:, 0],
                patrol[:, 1],
                patrol[:, 2],
                color=color,
                linewidth=1.4,
                alpha=0.95,
                zorder=6,
            )
        if route.get("visits"):
            first = np.asarray(route["visits"][0]["patrol_waypoints"][0], dtype=float)
            ax.text(first[0], first[1], first[2], "D{}".format(drone + 1),
                    color=color, fontsize=8, weight="bold")


def _plot_base(ax, tessellation):
    base = tessellation["base_location"]
    ax.scatter(
        [base[0]], [base[1]], [base[2]],
        marker="*",
        s=130,
        color="#111827",
        edgecolors="white",
        linewidths=0.8,
        zorder=10,
    )
    ax.text(base[0], base[1], base[2], " floor charging base",
            color="#111827", fontsize=8)


def plot_cube_tessellation_patrol(tessellation, allocations, routes, filename,
                                  title="3D Cube Tessellation Patrol"):
    """Save a static 3D cube tessellation with per-cell patrol loops."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    colors = cm.get_cmap("tab10")(np.linspace(0, 1, max(10, len(allocations))))
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")
    _plot_cells(ax, tessellation, allocations, colors)
    _plot_cell_patrols(ax, routes, colors)
    _plot_base(ax, tessellation)
    _set_axes_equal(ax, tessellation["bounds"])
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=24, azim=-48)
    fig.tight_layout()
    fig.savefig(filename, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _route_position_3d(waypoints, fraction):
    if not waypoints:
        return (0.0, 0.0, 0.0)
    if len(waypoints) == 1:
        return waypoints[0]

    lengths = []
    total = 0.0
    for idx in range(len(waypoints) - 1):
        start = waypoints[idx]
        end = waypoints[idx + 1]
        length = float(np.linalg.norm(np.asarray(end) - np.asarray(start)))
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


def generate_cube_patrol_gif(tessellation, allocations, routes, filename,
                             title="3D cube cell-by-cell patrol", frames=70):
    """Animate drones through cube cells and back to the floor charging base."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    colors = cm.get_cmap("tab10")(np.linspace(0, 1, max(10, len(allocations))))
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    _plot_cells(ax, tessellation, allocations, colors)
    _plot_base(ax, tessellation)
    _set_axes_equal(ax, tessellation["bounds"])
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=24, azim=-48)

    dots = {}
    traces = {}
    trace_points = {}
    for drone in sorted(routes):
        color = colors[drone % len(colors)]
        dot, = ax.plot([], [], [], "o", color=color, markersize=7, zorder=10)
        trace, = ax.plot([], [], [], "-", color=color, linewidth=1.5, alpha=0.8, zorder=9)
        dots[drone] = dot
        traces[drone] = trace
        trace_points[drone] = [[], [], []]

    title_text = ax.set_title(title)

    def init():
        for drone in dots:
            dots[drone].set_data(np.asarray([]), np.asarray([]))
            dots[drone].set_3d_properties(np.asarray([]))
            traces[drone].set_data(np.asarray([]), np.asarray([]))
            traces[drone].set_3d_properties(np.asarray([]))
        title_text.set_text(title)
        return list(dots.values()) + list(traces.values()) + [title_text]

    def update(frame_idx):
        fraction = frame_idx / float(max(frames - 1, 1))
        title_text.set_text("{} | progress {:>3.0f}%".format(title, fraction * 100.0))
        for drone, route in routes.items():
            pos = _route_position_3d(route["waypoints"], fraction)
            dots[drone].set_data(np.asarray([pos[0]]), np.asarray([pos[1]]))
            dots[drone].set_3d_properties(np.asarray([pos[2]]))
            trace_points[drone][0].append(pos[0])
            trace_points[drone][1].append(pos[1])
            trace_points[drone][2].append(pos[2])
            traces[drone].set_data(
                np.asarray(trace_points[drone][0]),
                np.asarray(trace_points[drone][1]),
            )
            traces[drone].set_3d_properties(np.asarray(trace_points[drone][2]))
        return list(dots.values()) + list(traces.values()) + [title_text]

    animation = FuncAnimation(fig, update, frames=frames, init_func=init,
                              blit=False, interval=70)
    animation.save(filename, writer=PillowWriter(fps=10))
    plt.close(fig)
