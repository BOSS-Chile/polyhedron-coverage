import numpy as np

def run_simulation_2d(agents, polygon, planner, max_steps=10000, min_coverage=1.0):
    """
    Runs the 2D simulation loop for multiple agents.
    Records history of states.
    """
    history = []
    
    # Store initial state
    history.append({
        'positions': [agent.position.copy() for agent in agents],
        'coverage_mask': polygon.coverage_mask.copy(),
        'coverage_percent': polygon.get_coverage_percentage(),
        'distances': [agent.distance_traveled for agent in agents]
    })
    
    for step in range(max_steps):
        all_out = all(agent.is_out_of_battery() for agent in agents)
        if all_out:
            break
            
        has_moved = planner.step(agents, polygon, min_coverage=min_coverage)
        if not has_moved:
            # Planner has no more moves (e.g., sweeping finished, or 100% coverage reached)
            break
            
        history.append({
            'positions': [agent.position.copy() for agent in agents],
            'coverage_mask': polygon.coverage_mask.copy(),
            'coverage_percent': polygon.get_coverage_percentage(),
            'distances': [agent.distance_traveled for agent in agents]
        })
        
    return history
