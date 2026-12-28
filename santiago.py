"""Allocate the imported comuna cells with the native spatial sweep."""

import numpy as np
from polyhedron_coverage.coverage2d.patrol_allocation import (
    allocate_hexagons,
    allocations_cover_hexagons,
)
from santiago_patrol import run_model

from security.adapters import district_probabilities, save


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


def optimize(streets, plan, out):
    cells = {
        i: {"centroid": (p.longitude, p.latitude)} for i, p in enumerate(streets.sites)
    }
    groups = allocate_hexagons(cells, streets.teams)
    if not allocations_cover_hexagons(cells, groups):
        raise ValueError("Incomplete street sweep")
    owner = np.empty(streets.n, dtype=int)
    for team, members in groups.items():
        owner[members] = team

    def objective(s):
        # Prefer unvisited cells in this team's sweep. Transit is directed.
        novelty = (1 + s.visits) ** -0.65
        value = (s.access + s.risk + 1e-8) * novelty * (0.1 + s.age) / (150 + s.cost)
        return value + np.where(owner == s.team, 1.0, 0.0)

    for turn in streets.turns():
        scores = objective(turn)
        if scores.shape != (turn.n,) or not np.isfinite(scores).all():
            raise ValueError("Invalid street objective")
        turn.visit(int(np.argmax(np.where(turn.feasible, scores, -np.inf))))
    return streets.itinerary("Barrido de calles · cobertura y tiempo de viaje")


if __name__ == "__main__":
    run_model("polyhedron-coverage", solve, optimize)
