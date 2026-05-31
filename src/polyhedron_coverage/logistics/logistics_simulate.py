import numpy as np

def run_logistics_simulation(world, trucks, dt=0.5, max_ticks=2000, min_deploy_battery_pct=0.5, min_coverage=0.8):
    """
    Runs the macro-level logistics simulation.
    Returns a history array for visualization.
    """
    history = []
    
    # Track which polygons have been visited/assigned
    assigned_polygons = [False] * len(world.polygons)
    
    def all_done():
        for t in trucks:
            if t.state != "FINISHED":
                return False
        return True
        
    def get_nearest_unassigned(truck_pos):
        best_dist = float('inf')
        best_idx = -1
        for i, poly in enumerate(world.polygons):
            if not assigned_polygons[i]:
                poly_center = np.mean(poly.vertices, axis=0)
                dist = np.linalg.norm(poly_center - truck_pos)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = i
        return best_idx

    for tick in range(max_ticks):
        # Record state
        state = {
            'trucks': [],
            'drones': [],
            'polygons': [poly.coverage_mask.copy() for poly in world.polygons],
            'polygon_pct': [poly.get_coverage_percentage() for poly in world.polygons]
        }
        
        for t in trucks:
            state['trucks'].append({
                'pos': t.position.copy(),
                'state': t.state,
                'target_idx': t.target_polygon_idx
            })
            for d in t.drones:
                state['drones'].append({
                    'pos': d.position.copy(),
                    'is_active': d.is_active,
                    'battery': d.current_battery
                })
                
        history.append(state)
        
        if all_done():
            break
            
        for truck in trucks:
            # 1. Assign Polygon if IDLE
            if truck.state == "IDLE":
                next_idx = get_nearest_unassigned(truck.position)
                if next_idx != -1:
                    assigned_polygons[next_idx] = True
                    truck.assign_polygon(world.polygons[next_idx], next_idx)
                else:
                    truck.state = "FINISHED"
            
            # 2. Step the truck (driving, charging)
            if truck.state in ["DRIVING", "WAITING_FOR_CHARGE"]:
                truck.step(dt, min_deploy_battery_pct)
                
            # 3. Deploying Drones
            elif truck.state == "DEPLOYING":
                active_drones = [d for d in truck.drones if d.is_active]
                
                # Check if all drones have returned home (battery dead or mission done)
                all_home = True
                for d in active_drones:
                    dist_to_truck = np.linalg.norm(d.position - truck.position)
                    if dist_to_truck > 0.5:
                        all_home = False
                        break
                        
                if all_home and len(active_drones) > 0 and tick > 0:
                    # Are they home because they just started or finished?
                    if any(d.distance_traveled > 1.0 for d in active_drones) or truck.target_polygon.get_coverage_percentage() >= min_coverage:
                        # Dock them
                        for d in truck.drones:
                            d.is_active = False
                        truck.state = "IDLE"
                        truck.target_polygon = None
                        truck.target_polygon_idx = -1
                        continue
                        
                # Run planner
                if truck.planner:
                    truck.planner.step(active_drones, truck.target_polygon, min_coverage=min_coverage)

    return history
