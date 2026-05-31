#!/usr/bin/env python3
"""Run the Santiago 2D tessellation example."""

from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from polyhedron_coverage.cli.santiago_2d import main  # noqa: E402


if __name__ == "__main__":
    main()
