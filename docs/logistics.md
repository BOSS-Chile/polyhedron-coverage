# Logistics

The logistics models live under `src/polyhedron_coverage/logistics/` and model
scenarios where a primary vehicle acts as a mobile depot for a swarm of smaller
drones.

## Overview

In many real-world coverage tasks, drones do not have the battery life to fly
from a central base to distant targets. The logistics models split the problem
into carrier routing and local drone coverage after arrival.

The models simulate:
1. **Carrier routing:** Trucks travel between a depot and assigned target zones.
2. **Drone swarm deployment:** The carrier becomes a local launchpad at each target.
3. **Coverage and recovery:** Drones cover the local target, return to the carrier, recharge, and the carrier moves on.

## 2D Logistics

The original 2D model uses randomly generated non-overlapping convex polygons.
Drone coverage is tracked over grid points inside each polygon.

```bash
polyhedron-logistics-2d
```

Core modules:
- `logistics_env.py`: 2D world generation with target polygons.
- `truck.py`: 2D carrier behavior and state.
- `logistics_simulate.py`: 2D logistics simulation loop.
- `visualize_logistics.py`: 2D GIF rendering.

## 3D Logistics

The 3D model uses cuboid cells from the existing `coverage3d` tessellation
stack as inspection targets. Drone coverage is tracked over voxel points inside
each target cuboid.

```bash
polyhedron-logistics-3d --targets 4 --divisions 3 3 2 --strategy all --make-gif
```

For a faster single-strategy run:

```bash
polyhedron-logistics-3d --targets 2 --divisions 2 2 1 --strategy greedy --no-gif
```

3D assets:

![3D logistics coverage](assets/logistics3d/logistics_3d_greedy.png)

![3D logistics animation](assets/logistics3d/logistics_3d_greedy.gif)

## Core Components

- `logistics_env_3d.py`: 3D cuboid target and tessellated world generation.
- `drone_3d.py`: Rechargeable, dockable 3D drone agent.
- `truck_3d.py`: 3D carrier behavior and state.
- `planners_3d.py`: 3D Random Walk, Sweeping, and Greedy swarm planners.
- `logistics_simulate_3d.py`: 3D logistics simulation loop.
- `visualize_logistics_3d.py`: 3D PNG/GIF rendering.

## Regenerating 3D README Assets

```bash
polyhedron-logistics-3d \
  --targets 2 \
  --divisions 2 2 1 \
  --strategy greedy \
  --max-ticks 120 \
  --make-gif \
  --asset-dir docs/assets/logistics3d \
  --output-dir /tmp/polyhedron_logistics3d_assets
```
