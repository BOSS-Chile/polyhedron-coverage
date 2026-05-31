import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import matplotlib.cm as cm

def generate_coverage_gif(polygon, history, filename, title="2D Coverage Path", frames_to_skip=1):
    fig, ax = plt.subplots(figsize=(8, 8))
    
    vertices = polygon.vertices
    hull_indices = polygon.hull.vertices
    hull_points = vertices[np.append(hull_indices, hull_indices[0])]
    ax.plot(hull_points[:, 0], hull_points[:, 1], 'b-', linewidth=2, label='Boundary')
    
    min_b = np.min(vertices, axis=0)
    max_b = np.max(vertices, axis=0)
    ax.set_xlim([min_b[0] - 1, max_b[0] + 1])
    ax.set_ylim([min_b[1] - 1, max_b[1] + 1])
    ax.set_aspect('equal')
    
    num_agents = len(history[0]['positions'])
    colors = cm.get_cmap('tab10')(np.linspace(0, 1, max(10, num_agents)))
    
    path_lines = []
    drone_dots = []
    path_x_data = [[] for _ in range(num_agents)]
    path_y_data = [[] for _ in range(num_agents)]
    
    for i in range(num_agents):
        line, = ax.plot([], [], '-', color=colors[i], linewidth=1.5, alpha=0.8, label=f'Drone {i+1}' if i==0 else "")
        dot, = ax.plot([], [], 'o', color=colors[i], markersize=6)
        path_lines.append(line)
        drone_dots.append(dot)
        
    start_dot, = ax.plot([], [], 'go', markersize=10, label='Charging Station')
    covered_scatter = ax.scatter([], [], c='cyan', s=10, alpha=0.5, label='Covered Area')
    
    title_text = ax.set_title("")
    
    # Clean up duplicate labels in legend
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='upper right')
    
    if frames_to_skip > 1:
        anim_history = history[::frames_to_skip]
        if anim_history[-1] is not history[-1]:
            anim_history.append(history[-1])
    else:
        anim_history = history

    def init():
        for line, dot in zip(path_lines, drone_dots):
            line.set_data([], [])
            dot.set_data([], [])
        if len(history) > 0:
            start_pos = history[0]['positions'][0]
            start_dot.set_data([start_pos[0]], [start_pos[1]])
        covered_scatter.set_offsets(np.empty((0, 2)))
        title_text.set_text(title)
        
        return path_lines + drone_dots + [start_dot, covered_scatter, title_text]
        
    def update(frame_idx):
        state = anim_history[frame_idx]
        
        for i in range(num_agents):
            pos = state['positions'][i]
            path_x_data[i].append(pos[0])
            path_y_data[i].append(pos[1])
            path_lines[i].set_data(path_x_data[i], path_y_data[i])
            drone_dots[i].set_data([pos[0]], [pos[1]])
            
        mask = state['coverage_mask']
        covered_pts = polygon.inside_grid_points[mask]
        if len(covered_pts) > 0:
            covered_scatter.set_offsets(covered_pts)
            
        coverage_pct = state['coverage_percent'] * 100
        title_text.set_text(f"{title} | Cov: {coverage_pct:.1f}%")
        
        return path_lines + drone_dots + [start_dot, covered_scatter, title_text]

    anim = FuncAnimation(fig, update, frames=len(anim_history), init_func=init, blit=True, interval=50)
    
    print(f"Saving {filename} with {len(anim_history)} frames...")
    writer = PillowWriter(fps=30)
    anim.save(filename, writer=writer)
    plt.close(fig)
