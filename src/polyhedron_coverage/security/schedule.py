from dataclasses import dataclass, field
from typing import List


@dataclass
class TruckRoute:
    polygon_indices: List[int] = field(default_factory=list)

    def copy(self):
        return TruckRoute(list(self.polygon_indices))

    def __repr__(self):
        return f"TruckRoute({self.polygon_indices})"


@dataclass
class PatrolSchedule:
    routes: List[TruckRoute]

    def all_visited(self):
        """Return set of all polygon indices visited by any truck."""
        visited = set()
        for route in self.routes:
            visited.update(route.polygon_indices)
        return visited

    def copy(self):
        return PatrolSchedule([r.copy() for r in self.routes])

    def __repr__(self):
        return f"PatrolSchedule({[r.polygon_indices for r in self.routes]})"
