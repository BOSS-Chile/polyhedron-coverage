import numpy as np

def run_simulation(agent, polyhedron, planner, max_steps=10000):
    """
    Runs the simulation loop for a given planner.
    Records and returns the coverage history as (distance_traveled, coverage_percentage) tuples.
    """
    coverage_history = []
    
    # Record initial state
    coverage_history.append((agent.distance_traveled, polyhedron.get_coverage_percentage()))
    
    for step in range(max_steps):
        if agent.is_out_of_battery():
            break
            
        has_moved = planner.step(agent, polyhedron)
        if not has_moved:
            # Planner has no more moves (e.g., sweeping finished, or 100% coverage reached)
            break
            
        coverage_history.append((agent.distance_traveled, polyhedron.get_coverage_percentage()))
        
    return coverage_history
