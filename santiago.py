"""Allocate the imported comuna cells with the native spatial sweep."""

from polyhedron_coverage.coverage2d.patrol_allocation import (
    allocate_hexagons,
    allocations_cover_hexagons,
)

from security.adapters import district_probabilities, save
from security.exchange import application


def solve(inputs, out):
    cells = inputs.json("cells.json")
    groups = allocate_hexagons(cells, inputs.problem.settings.teams)
    if not allocations_cover_hexagons(cells, groups):
        raise ValueError("Incomplete cell partition")
    save(out / "allocations.json", groups)
    p = district_probabilities(
        inputs.problem, ((cut, i) for i, group in groups.items() for cut in group)
    )
    return (
        {"type": "marginals", "probabilities": p},
        "Barrido espacial · reparto uniforme por grupo",
        {
            "cells": len(cells),
            "groups": len(groups),
            "largest_group": max(map(len, groups.values())),
        },
    )


if __name__ == "__main__":
    application("polyhedron-coverage", solve)
