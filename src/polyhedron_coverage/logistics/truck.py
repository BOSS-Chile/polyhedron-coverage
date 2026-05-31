import numpy as np

class Truck:
    def __init__(self, start_pos, speed, drones, planner=None):
        self.position = np.array(start_pos, dtype=float)
        self.speed = speed
        self.drones = drones
        self.planner = planner
        
        self.state = "IDLE" # IDLE, DRIVING, WAITING_FOR_CHARGE, DEPLOYING, FINISHED
        self.target_polygon = None
        self.target_polygon_idx = -1
        
        # When docked, drones share the truck's position
        for d in self.drones:
            d.position = self.position.copy()
            d.start_pos = self.position.copy()
            d.is_active = False

    def assign_polygon(self, polygon, idx):
        self.target_polygon = polygon
        self.target_polygon_idx = idx
        self.state = "DRIVING"
        
    def step(self, dt, min_deploy_battery_pct=0.5):
        # Charge docked drones
        for d in self.drones:
            if not d.is_active:
                d.charge(dt)
                if self.state in ["IDLE", "DRIVING", "WAITING_FOR_CHARGE"]:
                    d.position = self.position.copy()
                    d.start_pos = self.position.copy()

        if self.state == "DRIVING" and self.target_polygon is not None:
            target_pos = np.mean(self.target_polygon.vertices, axis=0)
            direction = target_pos - self.position
            dist = np.linalg.norm(direction)
            
            # Park slightly outside the center, e.g. at the edge.
            # For simplicity, we just drive exactly to the center of the polygon.
            if dist < self.speed * dt:
                self.position = target_pos
                self.state = "WAITING_FOR_CHARGE"
            else:
                self.position += (direction / dist) * self.speed * dt
                
        elif self.state == "WAITING_FOR_CHARGE":
            # Check if drones have enough battery
            min_required = min_deploy_battery_pct
            all_ready = all(d.current_battery >= d.max_battery * min_required for d in self.drones)
            if all_ready:
                self.state = "DEPLOYING"
                if self.planner and self.target_polygon:
                    self.planner.reset_for_polygon(self.target_polygon)
                for d in self.drones:
                    d.is_active = True
                    d.start_pos = self.position.copy()
                    d.distance_traveled = 0.0 # reset trip meter
                    d.path = [d.position.copy()]
                    
        # If DEPLOYING, drones are handled by the planner in logistics_simulate.py
        # Once drones finish, the simulation loop will set state to IDLE and assign new target.
