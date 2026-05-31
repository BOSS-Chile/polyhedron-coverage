import numpy as np
from scipy.spatial import ConvexHull, Delaunay

class ConvexPolygon2D:
    def __init__(self, vertices, grid_resolution=0.5):
        """
        vertices: (N, 2) array of points defining the 2D convex shape
        grid_resolution: distance between grid points
        """
        self.vertices = np.array(vertices)
        # Compute the convex hull
        self.hull = ConvexHull(self.vertices)
        
        # Delaunay triangulation for fast point-in-polygon tests
        self.delaunay = Delaunay(self.vertices[self.hull.vertices])
        
        self.grid_resolution = grid_resolution
        self._initialize_grid()
        
    def _initialize_grid(self):
        # Compute bounding box
        min_bounds = np.min(self.vertices, axis=0)
        max_bounds = np.max(self.vertices, axis=0)
        
        # Create grid points
        x = np.arange(min_bounds[0], max_bounds[0], self.grid_resolution)
        y = np.arange(min_bounds[1], max_bounds[1], self.grid_resolution)
        
        if len(x) == 0: x = np.array([min_bounds[0]])
        if len(y) == 0: y = np.array([min_bounds[1]])
        
        X, Y = np.meshgrid(x, y, indexing='ij')
        self.grid_points = np.vstack([X.ravel(), Y.ravel()]).T
        
        # Check which grid points are inside the polygon
        self.is_inside = self.contains_points(self.grid_points)
        
        # Keep only the inside points to optimize distance calculations
        self.inside_grid_points = self.grid_points[self.is_inside]
        
        # State: track which grid points have been covered
        self.coverage_mask = np.zeros(len(self.inside_grid_points), dtype=bool)
        
    def contains_points(self, points):
        """ 
        Returns a boolean array indicating if points are inside the polygon.
        """
        if points.ndim == 1:
            points = points.reshape(1, -1)
        return self.delaunay.find_simplex(points) >= 0

    def update_coverage(self, position, radius):
        """
        Marks grid points within 'radius' of 'position' as covered.
        Returns the new coverage percentage (0.0 to 1.0).
        """
        if len(self.inside_grid_points) == 0:
            return 1.0
            
        distances_sq = np.sum((self.inside_grid_points - position)**2, axis=1)
        newly_covered = distances_sq <= radius**2
        self.coverage_mask = self.coverage_mask | newly_covered
        
        return self.get_coverage_percentage()
        
    def get_coverage_percentage(self):
        """ Returns the fraction of the interior area that has been covered. """
        if len(self.inside_grid_points) == 0:
            return 1.0
        return np.sum(self.coverage_mask) / len(self.inside_grid_points)
        
    def reset_coverage(self):
        """ Resets the coverage state. """
        self.coverage_mask = np.zeros(len(self.inside_grid_points), dtype=bool)
