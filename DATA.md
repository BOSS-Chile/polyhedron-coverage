# Data

## Bundled Santiago Graph

The file `src/polyhedron_coverage/data/santiago_bus_graph.json` is a compact
graph extracted from the Santiago bus-stop workbook used in the companion local
research workspace.

Contents:

- bus-stop nodes with `id`, `lat`, and `lon`;
- undirected bus-stop edges with connection identifiers, bus line labels, and
  average travel time when available;
- no passenger-level or private personal data.

The current bundled file contains 11,720 nodes and 15,087 edges.

## Provenance

The JSON was extracted from a workbook named `Data Grafo.xlsx` with sheets
`Nodos` and `Arcos`. The reproducibility script is:

```bash
python tools/extract_santiago_graph.py /path/to/Data\ Grafo.xlsx src/polyhedron_coverage/data/santiago_bus_graph.json
```

The workbook itself is not bundled here. If you redistribute this repository,
make sure your use of the Santiago graph is compatible with the permissions for
the source workbook.

## Replacement Data

The tessellation code works with any NetworkX graph whose nodes have coordinate
attributes. Santiago is included as a realistic example, not as a hard
dependency of the algorithms.
