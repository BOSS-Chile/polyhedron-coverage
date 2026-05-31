"""3D logistics worlds built from cuboid tessellation cells."""

import numpy as np

from polyhedron_coverage.coverage3d.cube_tessellation import create_cube_tessellation, cuboid_vertices


class CuboidTarget3D:
    """A cuboid inspection target with voxel-level coverage state."""

    def __init__(self, bounds, voxel_resolution=0.75, cell_id=None):
        self.bounds = (
            np.array(bounds[0], dtype=float),
            np.array(bounds[1], dtype=float),
        )
        self.cell_id = cell_id
        self.vertices = cuboid_vertices(tuple(self.bounds[0]), tuple(self.bounds[1]))
        self.centroid = (self.bounds[0] + self.bounds[1]) / 2.0
        self.voxel_resolution = float(voxel_resolution)
        self._initialize_voxels()

    def _initialize_voxels(self):
        lo, hi = self.bounds
        axes = []
        for axis in range(3):
            values = np.arange(
                lo[axis] + self.voxel_resolution / 2.0,
                hi[axis],
                self.voxel_resolution,
            )
            if len(values) == 0:
                values = np.array([self.centroid[axis]])
            axes.append(values)
        x, y, z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        self.inside_voxel_points = np.vstack([x.ravel(), y.ravel(), z.ravel()]).T
        self.coverage_mask = np.zeros(len(self.inside_voxel_points), dtype=bool)

    def contains_points(self, points):
        points = np.asarray(points, dtype=float)
        if points.ndim == 1:
            points = points.reshape(1, -1)
        lo, hi = self.bounds
        return np.all((points >= lo) & (points <= hi), axis=1)

    def update_coverage(self, position, radius):
        if len(self.inside_voxel_points) == 0:
            return 1.0
        position = np.asarray(position, dtype=float)
        distances_sq = np.sum((self.inside_voxel_points - position) ** 2, axis=1)
        self.coverage_mask = self.coverage_mask | (distances_sq <= radius ** 2)
        return self.get_coverage_percentage()

    def get_coverage_percentage(self):
        if len(self.inside_voxel_points) == 0:
            return 1.0
        return float(np.sum(self.coverage_mask) / len(self.inside_voxel_points))

    def reset_coverage(self):
        self.coverage_mask = np.zeros(len(self.inside_voxel_points), dtype=bool)


class World3D:
    """A 3D logistics world with a floor depot and cuboid inspection targets."""

    def __init__(self, depot_pos=(0.0, 0.0, 0.0)):
        self.depot_pos = np.array(depot_pos, dtype=float)
        self.targets = []
        self.tessellation = None

    def add_target(self, target):
        self.targets.append(target)

    def generate_tessellated_targets(
        self,
        num_targets=4,
        bounds=((0.0, 0.0, 0.0), (12.0, 12.0, 6.0)),
        divisions=(3, 3, 2),
        voxel_resolution=0.75,
    ):
        """Create target cuboids by selecting cells from a cube tessellation."""
        self.tessellation = create_cube_tessellation(bounds=bounds, divisions=divisions)
        self.depot_pos = np.array(self.tessellation["base_location"], dtype=float)
        cells = self.tessellation["cells"]
        base_cell = self.tessellation["base_cell"]

        ordered = sorted(
            cells,
            key=lambda cell_id: (
                cell_id == base_cell,
                -np.linalg.norm(np.array(cells[cell_id]["centroid"]) - self.depot_pos),
                cells[cell_id]["index"][2],
                cells[cell_id]["index"][1],
                cells[cell_id]["index"][0],
            ),
        )
        if num_targets > len(ordered):
            raise ValueError("num_targets cannot exceed available tessellation cells")

        self.targets = []
        for cell_id in ordered[:num_targets]:
            cell = cells[cell_id]
            self.targets.append(
                CuboidTarget3D(cell["bounds"], voxel_resolution=voxel_resolution, cell_id=cell_id)
            )

    def reset_coverage(self):
        for target in self.targets:
            target.reset_coverage()
