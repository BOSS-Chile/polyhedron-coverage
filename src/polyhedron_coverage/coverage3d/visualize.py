import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

def plot_polyhedron_and_path(polyhedron, agent_path, title="Coverage Path", filename=None):
    """
    Plots the 3D polyhedron and the trajectory of the agent.
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot Polyhedron
    # Get the faces of the convex hull
    faces = polyhedron.hull.simplices
    vertices = polyhedron.vertices
    
    # Create the polygon collection
    poly3d = [[vertices[vert_id] for vert_id in face] for face in faces]
    ax.add_collection3d(Poly3DCollection(poly3d, facecolors='cyan', linewidths=1, edgecolors='b', alpha=0.1))
    
    # Plot Path
    path_np = np.array(agent_path)
    if len(path_np) > 0:
        ax.plot(path_np[:, 0], path_np[:, 1], path_np[:, 2], color='red', linewidth=2, label='Agent Path')
        # Start and End points
        ax.scatter(path_np[0, 0], path_np[0, 1], path_np[0, 2], color='green', s=100, label='Start')
        ax.scatter(path_np[-1, 0], path_np[-1, 1], path_np[-1, 2], color='black', s=100, label='End')
        
    ax.set_title(title)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    # Auto scale
    min_b = np.min(vertices, axis=0)
    max_b = np.max(vertices, axis=0)
    ax.set_xlim([min_b[0], max_b[0]])
    ax.set_ylim([min_b[1], max_b[1]])
    ax.set_zlim([min_b[2], max_b[2]])
    
    ax.legend()
    if filename is None:
        filename = title.replace(' ', '_').lower() + ".png"
    plt.savefig(filename)
    plt.show(block=False)


def plot_coverage_comparison(histories, labels, filename="coverage_comparison.png"):
    """
    Plots Coverage % vs. Distance Traveled for different planners.
    """
    plt.figure(figsize=(10, 6))
    
    for history, label in zip(histories, labels):
        if len(history) == 0:
            continue
        history_np = np.array(history)
        distances = history_np[:, 0]
        coverages = history_np[:, 1] * 100 # Convert to percentage
        plt.plot(distances, coverages, linewidth=2, label=label)
        
    plt.title("Coverage Percentage vs. Distance Traveled")
    plt.xlabel("Distance Traveled")
    plt.ylabel("Coverage %")
    plt.grid(True)
    plt.legend()
    plt.savefig(filename)
    plt.show(block=False)
