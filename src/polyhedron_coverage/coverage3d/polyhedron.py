import numpy as np
from scipy.spatial import ConvexHull, Delaunay

class ConvexPolyhedron:
    def __init__(self, vertices, voxel_resolution=0.5):
        """
        vertices: (N, 3) array of points defining the convex shape
        voxel_resolution: distance between voxel centers
        """
        self.vertices = np.array(vertices)
        # Compute the convex hull
        self.hull = ConvexHull(self.vertices)
        
        # Delaunay triangulation of the hull vertices is used for fast point-in-polyhedron tests
        self.delaunay = Delaunay(self.vertices[self.hull.vertices])
        
        self.voxel_resolution = voxel_resolution
        self._initialize_voxel_grid()
        
    def _initialize_voxel_grid(self):
        # Compute bounding box
        min_bounds = np.min(self.vertices, axis=0)
        max_bounds = np.max(self.vertices, axis=0)
        
        # Create grid points
        x = np.arange(min_bounds[0], max_bounds[0], self.voxel_resolution)
        y = np.arange(min_bounds[1], max_bounds[1], self.voxel_resolution)
        z = np.arange(min_bounds[2], max_bounds[2], self.voxel_resolution)
        
        if len(x) == 0: x = np.array([min_bounds[0]])
        if len(y) == 0: y = np.array([min_bounds[1]])
        if len(z) == 0: z = np.array([min_bounds[2]])
        
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        self.voxel_points = np.vstack([X.ravel(), Y.ravel(), Z.ravel()]).T
        
        # Check which voxels are inside the polyhedron
        self.is_inside = self.contains_points(self.voxel_points)
        
        # Keep only the inside voxels to optimize distance calculations
        self.inside_voxel_points = self.voxel_points[self.is_inside]
        
        # State: track which voxels have been covered
        self.coverage_mask = np.zeros(len(self.inside_voxel_points), dtype=bool)
        
    def contains_points(self, points):
        """ 
        Returns a boolean array indicating if points are inside the polyhedron.
        Uses Delaunay triangulation (find_simplex >= 0 means inside).
        """
        if points.ndim == 1:
            points = points.reshape(1, -1)
        return self.delaunay.find_simplex(points) >= 0

    def update_coverage(self, position, radius):
        """
        Marks voxels within 'radius' of 'position' as covered.
        Returns the new coverage percentage (0.0 to 1.0).
        """
        if len(self.inside_voxel_points) == 0:
            return 1.0
            
        distances_sq = np.sum((self.inside_voxel_points - position)**2, axis=1)
        newly_covered = distances_sq <= radius**2
        self.coverage_mask = self.coverage_mask | newly_covered
        
        return self.get_coverage_percentage()
        
    def get_coverage_percentage(self):
        """ Returns the fraction of the interior volume that has been covered. """
        if len(self.inside_voxel_points) == 0:
            return 1.0
        return np.sum(self.coverage_mask) / len(self.inside_voxel_points)
        
    def reset_coverage(self):
        """ Resets the coverage state. """
        self.coverage_mask = np.zeros(len(self.inside_voxel_points), dtype=bool)
