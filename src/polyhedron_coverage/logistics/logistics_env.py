import numpy as np
from polyhedron_coverage.coverage2d.polygon_2d import ConvexPolygon2D

class World:
    def __init__(self):
        self.polygons = []
        self.depot_pos = np.array([0.0, 0.0])
        
    def add_polygon(self, polygon):
        self.polygons.append(polygon)
        
    def generate_random_polygons(self, num_polygons, map_size=100, min_dist=15.0):
        """Generates non-overlapping polygons."""
        self.polygons = []
        attempts = 0
        while len(self.polygons) < num_polygons and attempts < 1000:
            attempts += 1
            # Random center
            center = np.random.uniform(-map_size/2, map_size/2, 2)
            
            # Check distance to depot
            if np.linalg.norm(center - self.depot_pos) < min_dist:
                continue
                
            # Check distance to other polygons
            overlap = False
            for poly in self.polygons:
                poly_center = np.mean(poly.vertices, axis=0)
                if np.linalg.norm(center - poly_center) < min_dist:
                    overlap = True
                    break
                    
            if overlap:
                continue
                
            # Create irregular polygon
            num_pts = np.random.randint(5, 10)
            phi = np.random.uniform(0, np.pi * 2, num_pts)
            r = np.random.uniform(3.0, 8.0, num_pts)
            x = center[0] + r * np.cos(phi)
            y = center[1] + r * np.sin(phi)
            vertices = np.vstack((x, y)).T
            
            poly = ConvexPolygon2D(vertices, grid_resolution=0.5)
            self.polygons.append(poly)
