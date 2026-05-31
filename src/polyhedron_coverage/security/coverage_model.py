import numpy as np


def polygon_area(polygon):
    """Shoelace formula using convex hull vertices."""
    v = polygon.vertices[polygon.hull.vertices]
    n = len(v)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += v[i, 0] * v[j, 1] - v[j, 0] * v[i, 1]
    return abs(area) / 2.0


def coverage_fraction(area, num_drones, view_radius, coverage_time):
    """
    Analytical sweep model: N drones each cover pi*r^2 area per time unit.
    Returns fraction of polygon area covered after coverage_time steps.
    """
    if area <= 0:
        return 1.0
    swept = num_drones * np.pi * view_radius ** 2 * coverage_time
    return min(1.0, swept / area)
