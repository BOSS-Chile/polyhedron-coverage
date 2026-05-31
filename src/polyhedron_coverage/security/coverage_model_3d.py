"""Volume-based detection helpers for 3D security patrol games."""

import math


def cuboid_volume(cell):
    """Return the volume of a tessellated cuboid cell."""
    (x0, y0, z0), (x1, y1, z1) = cell["bounds"]
    return abs((x1 - x0) * (y1 - y0) * (z1 - z0))


def spherical_sweep_coverage_fraction(volume, num_drones, view_radius, coverage_time):
    """
    Analytical 3D sweep model.

    Each drone is approximated as sweeping one sensor sphere per time unit.
    The returned probability is clipped to [0, 1] so it can be used directly
    as the spatial catch probability for one target visit.
    """
    if volume <= 0:
        return 1.0
    sphere_volume = (4.0 / 3.0) * math.pi * view_radius ** 3
    swept = num_drones * sphere_volume * coverage_time
    return min(1.0, swept / volume)
