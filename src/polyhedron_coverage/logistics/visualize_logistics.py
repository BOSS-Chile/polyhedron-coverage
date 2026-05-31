import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import matplotlib.cm as cm

def generate_logistics_gif(world, history, filename, title="Logistics & Swarm Coverage", frames_to_skip=2):
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Plot all polygons
    for poly in world.polygons:
        vertices = poly.vertices
        hull_indices = poly.hull.vertices
        hull_points = vertices[np.append(hull_indices, hull_indices[0])]
        ax.plot(hull_points[:, 0], hull_points[:, 1], 'b-', linewidth=2, alpha=0.5)
        
    ax.plot([world.depot_pos[0]], [world.depot_pos[1]], 'kX', markersize=12, label='Depot')
    
    ax.set_aspect('equal')
    # Set limits based on all polygons
    all_v = np.vstack([p.vertices for p in world.polygons] + [world.depot_pos])
    min_b = np.min(all_v, axis=0) - 10
    max_b = np.max(all_v, axis=0) + 10
    ax.set_xlim([min_b[0], max_b[0]])
    ax.set_ylim([min_b[1], max_b[1]])
    
    num_trucks = len(history[0]['trucks'])
    num_drones = len(history[0]['drones'])
    
    colors = cm.get_cmap('tab10')(np.linspace(0, 1, max(10, num_trucks)))
    
    truck_squares = []
    for i in range(num_trucks):
        sq, = ax.plot([], [], 's', color=colors[i], markersize=10, label=f'Truck {i+1}')
        truck_squares.append(sq)
        
    drone_dots = []
    for i in range(num_drones):
        t_idx = i // (num_drones // num_trucks) # assuming equal division
        dot, = ax.plot([], [], '.', color=colors[t_idx], markersize=5)
        drone_dots.append(dot)
        
    covered_scatter = ax.scatter([], [], c='cyan', s=2, alpha=0.3, label='Covered')
    
    title_text = ax.set_title(title)
    
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='upper right')
    
    if frames_to_skip > 1:
        anim_history = history[::frames_to_skip]
    else:
        anim_history = history

    def init():
        for sq in truck_squares:
            sq.set_data([], [])
        for dot in drone_dots:
            dot.set_data([], [])
        covered_scatter.set_offsets(np.empty((0, 2)))
        title_text.set_text(title)
        return truck_squares + drone_dots + [covered_scatter, title_text]
        
    def update(frame_idx):
        state = anim_history[frame_idx]
        
        for i in range(num_trucks):
            pos = state['trucks'][i]['pos']
            truck_squares[i].set_data([pos[0]], [pos[1]])
            
        for i in range(num_drones):
            d_state = state['drones'][i]
            if d_state['is_active']:
                pos = d_state['pos']
                drone_dots[i].set_data([pos[0]], [pos[1]])
                drone_dots[i].set_alpha(1.0)
            else:
                drone_dots[i].set_data([], [])
                
        # Combine coverage from all polygons
        all_covered_pts = []
        for i, poly in enumerate(world.polygons):
            mask = state['polygons'][i]
            pts = poly.inside_grid_points[mask]
            if len(pts) > 0:
                all_covered_pts.append(pts)
                
        if len(all_covered_pts) > 0:
            covered_scatter.set_offsets(np.vstack(all_covered_pts))
            
        title_text.set_text(f"{title} | Tick: {frame_idx * frames_to_skip}")
        
        return truck_squares + drone_dots + [covered_scatter, title_text]

    anim = FuncAnimation(fig, update, frames=len(anim_history), init_func=init, blit=True, interval=50)
    
    print(f"Saving {filename} with {len(anim_history)} frames...")
    writer = PillowWriter(fps=30)
    anim.save(filename, writer=writer)
    plt.close(fig)
