"""3D visualisation helpers for logistics simulations."""

import os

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


def _target_edges(target):
    vertices = target.vertices
    return [(vertices[a], vertices[b]) for a, b in _CUBE_EDGES]


def _target_faces(target):
    vertices = target.vertices
    return [[vertices[idx] for idx in face] for face in _CUBE_FACES]


def _world_bounds(world):
    points = [world.depot_pos]
    for target in world.targets:
        points.extend(target.vertices)
    arr = np.asarray(points, dtype=float)
    lo = arr.min(axis=0)
    hi = arr.max(axis=0)
    pad = max(float(np.max(hi - lo)) * 0.08, 1.0)
    return lo - pad, hi + pad


def _set_axes(ax, world):
    lo, hi = _world_bounds(world)
    span = max(hi - lo)
    center = (lo + hi) / 2.0
    ax.set_xlim(center[0] - span / 2.0, center[0] + span / 2.0)
    ax.set_ylim(center[1] - span / 2.0, center[1] + span / 2.0)
    ax.set_zlim(max(0.0, center[2] - span / 2.0), center[2] + span / 2.0)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")


def _draw_targets(ax, world):
    colors = cm.get_cmap("Set2")(np.linspace(0, 1, max(3, len(world.targets))))
    all_edges = []
    for idx, target in enumerate(world.targets):
        all_edges.extend(_target_edges(target))
        collection = Poly3DCollection(
            _target_faces(target),
            facecolor=colors[idx % len(colors)],
            edgecolor="none",
            alpha=0.18,
            zorder=1,
        )
        ax.add_collection3d(collection)
        ax.text(*target.centroid, f"T{idx}", fontsize=8, ha="center", va="center")
    ax.add_collection3d(
        Line3DCollection(all_edges, colors="#334155", linewidths=0.55, alpha=0.42)
    )
    ax.scatter(
        [world.depot_pos[0]],
        [world.depot_pos[1]],
        [world.depot_pos[2]],
        marker="*",
        s=150,
        color="#111827",
        edgecolors="white",
        linewidths=0.9,
        zorder=10,
    )


def _covered_points(world, state):
    covered = []
    for idx, target in enumerate(world.targets):
        mask = state["targets"][idx]
        pts = target.inside_voxel_points[mask]
        if len(pts) > 0:
            covered.append(pts)
    if not covered:
        return np.empty((0, 3))
    return np.vstack(covered)


def plot_logistics_3d(world, history, filename, title="3D logistics coverage"):
    """Save a static 3D logistics overview with final paths and coverage."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")
    _draw_targets(ax, world)
    _set_axes(ax, world)
    ax.view_init(elev=24, azim=-48)
    ax.set_title(title)

    if history:
        colors = cm.get_cmap("tab10")(np.linspace(0, 1, max(10, len(history[0]["trucks"]))))
        for truck_idx in range(len(history[0]["trucks"])):
            path = np.asarray([state["trucks"][truck_idx]["pos"] for state in history])
            ax.plot(path[:, 0], path[:, 1], path[:, 2], "-", color=colors[truck_idx], linewidth=1.6)
            ax.scatter([path[-1, 0]], [path[-1, 1]], [path[-1, 2]], marker="s", color=colors[truck_idx])
        covered = _covered_points(world, history[-1])
        if len(covered) > 0:
            ax.scatter(covered[:, 0], covered[:, 1], covered[:, 2], c="#06b6d4", s=4, alpha=0.35)

    fig.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {filename}")


def generate_logistics_3d_gif(
    world,
    history,
    filename,
    title="3D logistics coverage",
    frames_to_skip=3,
):
    """Animate 3D carrier movement, active drones, and voxel coverage."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    anim_history = history[::frames_to_skip] if frames_to_skip > 1 else history
    if not anim_history:
        return

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    _draw_targets(ax, world)
    _set_axes(ax, world)
    ax.view_init(elev=24, azim=-48)
    colors = cm.get_cmap("tab10")(np.linspace(0, 1, max(10, len(anim_history[0]["trucks"]))))

    truck_marks = []
    for idx in range(len(anim_history[0]["trucks"])):
        mark, = ax.plot([], [], [], "s", color=colors[idx], markersize=7, zorder=10)
        truck_marks.append(mark)

    drone_marks = []
    num_drones = len(anim_history[0]["drones"])
    for idx in range(num_drones):
        color = colors[idx % len(colors)]
        mark, = ax.plot([], [], [], ".", color=color, markersize=5, zorder=9)
        drone_marks.append(mark)

    covered = ax.scatter([], [], [], c="#06b6d4", s=3, alpha=0.35)
    title_text = ax.set_title(title)

    def update(frame_idx):
        state = anim_history[frame_idx]
        for idx, mark in enumerate(truck_marks):
            pos = state["trucks"][idx]["pos"]
            mark.set_data(np.asarray([pos[0]]), np.asarray([pos[1]]))
            mark.set_3d_properties(np.asarray([pos[2]]))
        for idx, mark in enumerate(drone_marks):
            drone = state["drones"][idx]
            if drone["is_active"]:
                pos = drone["pos"]
                mark.set_data(np.asarray([pos[0]]), np.asarray([pos[1]]))
                mark.set_3d_properties(np.asarray([pos[2]]))
            else:
                mark.set_data(np.asarray([]), np.asarray([]))
                mark.set_3d_properties(np.asarray([]))
        pts = _covered_points(world, state)
        if len(pts) > 0:
            covered._offsets3d = (pts[:, 0], pts[:, 1], pts[:, 2])
        else:
            covered._offsets3d = ([], [], [])
        title_text.set_text("{} | tick {}".format(title, frame_idx * frames_to_skip))
        return truck_marks + drone_marks + [covered, title_text]

    animation = FuncAnimation(fig, update, frames=len(anim_history), blit=False, interval=70)
    animation.save(filename, writer=PillowWriter(fps=10))
    plt.close(fig)
    print(f"Saved {filename}")
