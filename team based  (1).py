import cv2
import numpy as np
import random

# =====================================
# WINDOW SETTINGS
# =====================================

WIDTH = 1000
HEIGHT = 800

# =====================================
# VEHICLE STYLING DEFINITIONS
# =====================================

vehicle_dimensions = {
    "Bike": {
        "length": 18,
        "width": 8,
        "speed": 3.0,
        "color": (0, 220, 220)       # Golden Yellow
    },
    "Car": {
        "length": 28,
        "width": 16,
        "speed": 2.2,
        "color": (76, 177, 34)       # Emerald Green
    },
    "Truck": {
        "length": 48,
        "width": 20,
        "speed": 1.4,
        "color": (40, 40, 240)       # Crimson Red
    },
    "Bus": {
        "length": 58,
        "width": 22,
        "speed": 1.2,
        "color": (230, 92, 0)        # Royal Blue
    }
}

# =====================================
# BEZIER CURVE HELPER
# =====================================

def get_quadratic_bezier_point(p0, p1, p2, t):
    """
    Computes coordinates and tangent vector of a quadratic Bezier curve at t.
    """
    x = (1 - t)**2 * p0[0] + 2 * (1 - t) * t * p1[0] + t**2 * p2[0]
    y = (1 - t)**2 * p0[1] + 2 * (1 - t) * t * p1[1] + t**2 * p2[1]
    
    # Derivative/tangent vector
    tx = 2 * (1 - t) * (p1[0] - p0[0]) + 2 * t * (p2[0] - p1[0])
    ty = 2 * (1 - t) * (p1[1] - p0[1]) + 2 * t * (p2[1] - p1[1])
    return (x, y), (tx, ty)

# =====================================
# REGISTRATION NUMBER & VIOLATION LOGS
# =====================================

issued_challans = []

def generate_telangana_rc():
    """
    Generates a unique registration number using the Telangana format:
    TS-XX-YY-ZZZZ
    """
    districts = [
        "01", "02", "03", "04", "05", "06", "07", "08", "09", "10",
        "11", "12", "13", "14", "15", "16", "21", "22", "23", "24",
        "25", "26", "27", "28", "29", "30", "31", "32", "33", "34",
        "35", "36"
    ]
    dist = random.choice(districts)
    letters = "".join(random.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=2))
    num = random.randint(1000, 9999)
    return f"TS-{dist}-{letters}-{num}"

# =====================================
# VEHICLE CLASS
# =====================================

class Vehicle:
    def __init__(self, direction, is_emergency=False, is_violator=False, lane_val=None):
        self.spawn_direction = direction
        self.state = "APPROACHING"  # "APPROACHING", "INTERSECTION", "EXITED"
        
        self.is_emergency = is_emergency
        self.rc_number = generate_telangana_rc()
        self.is_violator = is_violator
        self.violation_type = None
        self.challan_issued = False
        self.violation_flash_timer = 0
        
        if self.is_emergency:
            self.type = "Car"  # emergency vehicle matches standard car dimensions
            self.length = 30
            self.width = 18
            self.speed = 2.8   # Faster than regular cars
            self.color = (245, 245, 245) # White base body
        else:
            self.type = random.choice(list(vehicle_dimensions.keys()))
            dims = vehicle_dimensions[self.type]
            self.length = dims["length"]
            self.width = dims["width"]
            self.speed = dims["speed"]
            self.color = dims["color"]
            
            if self.is_violator:
                self.violation_type = random.choice(["RED LIGHT JUMP", "OVER SPEEDING"])
                if self.violation_type == "OVER SPEEDING":
                    # Speed limit is 3.2, speeding vehicles will run at 3.8 to 4.4
                    self.speed = random.uniform(3.8, 4.4)
            
        self.wait_time = 0
        self.total_wait_time = 0
        self.t = 0.0
        self.is_braking = False
        
        # Save desired speed
        self.desired_speed = self.speed
        
        # Set up coordinates based on spawn direction and presets
        global preset
        if preset == 3:
            if direction == "South":
                self.x = lane_val if lane_val is not None else random.choice([450.0, 550.0])
                self.y = float(HEIGHT)
            elif direction == "West":
                self.x = 0.0
                self.y = lane_val if lane_val is not None else random.choice([350.0, 450.0])
            else:
                self.x = 450.0 if direction == "North" else float(WIDTH)
                self.y = 0.0 if direction == "North" else 350.0
        else:
            if direction == "North": # Moving South
                self.x = 450.0
                self.y = 0.0
            elif direction == "South": # Moving North
                self.x = 550.0
                self.y = float(HEIGHT)
            elif direction == "East": # Moving West
                self.x = float(WIDTH)
                self.y = 350.0
            elif direction == "West": # Moving East
                self.x = 0.0
                self.y = 450.0

        # Route selection based on preset constraints
        if preset == 2:
            if direction == "South":
                self.route = random.choice(["LEFT", "RIGHT"])
            elif direction == "East":
                self.route = random.choice(["STRAIGHT", "LEFT"])
            elif direction == "West":
                self.route = random.choice(["STRAIGHT", "RIGHT"])
            else:
                self.route = random.choice(["STRAIGHT", "LEFT", "RIGHT"])
        elif preset == 3:
            if direction == "South":
                if self.x == 450.0:
                    self.route = "STRAIGHT"
                else:
                    self.route = random.choice(["STRAIGHT", "RIGHT"])
            elif direction == "West":
                if self.y == 350.0:
                    self.route = random.choice(["STRAIGHT", "LEFT"])
                else:
                    self.route = "STRAIGHT"
            else:
                self.route = "STRAIGHT"
        else:
            self.route = random.choice(["STRAIGHT", "LEFT", "RIGHT"])

        # Define path control points for intersection area [400-600, 300-500]
        self.bezier_pts = self._generate_path_points()
        self.path_length = self._estimate_path_length()
        
        # Velocity components
        hx, hy = self.get_heading_direction()
        self.vx = self.speed * hx
        self.vy = self.speed * hy

    def _generate_path_points(self):
        """
        Generates control points (P0, P1, P2) for intersection curves based on RHT and presets.
        """
        global preset
        if preset == 3:
            if self.spawn_direction == "South":
                p0 = (self.x, 500.0)
                if self.route == "STRAIGHT":
                    p1 = (self.x, 400.0)
                    p2 = (self.x, 300.0)
                else: # RIGHT (East exit)
                    p1 = (self.x, 450.0)
                    p2 = (600.0, 450.0)
            elif self.spawn_direction == "West":
                p0 = (400.0, self.y)
                if self.route == "STRAIGHT":
                    p1 = (500.0, self.y)
                    p2 = (600.0, self.y)
                else: # LEFT (North exit)
                    p1 = (450.0, self.y)
                    p2 = (450.0, 300.0)
            else:
                p0 = (self.x, self.y)
                p1 = (self.x, self.y)
                p2 = (self.x, self.y)
            return (p0, p1, p2)

        # Presets 1 & 2
        if self.spawn_direction == "North":
            p0 = (450.0, 300.0)
            if self.route == "STRAIGHT":
                p1 = (450.0, 400.0)
                p2 = (450.0, 500.0)
            elif self.route == "LEFT": # turns to East exit
                p1 = (450.0, 450.0)
                p2 = (600.0, 450.0)
            else: # RIGHT, turns to West exit
                p1 = (450.0, 350.0)
                p2 = (400.0, 350.0)
                
        elif self.spawn_direction == "South":
            p0 = (550.0, 500.0)
            if self.route == "STRAIGHT":
                p1 = (550.0, 400.0)
                p2 = (550.0, 300.0)
            elif self.route == "LEFT": # turns to West exit
                p1 = (550.0, 350.0)
                p2 = (400.0, 350.0)
            else: # RIGHT, turns to East exit
                p1 = (550.0, 450.0)
                p2 = (600.0, 450.0)
                
        elif self.spawn_direction == "East":
            p0 = (600.0, 350.0)
            if self.route == "STRAIGHT":
                p1 = (500.0, 350.0)
                p2 = (400.0, 350.0)
            elif self.route == "LEFT": # turns to South exit
                p1 = (450.0, 350.0)
                p2 = (450.0, 500.0)
            else: # RIGHT, turns to North exit
                p1 = (550.0, 350.0)
                p2 = (550.0, 300.0)
                
        else: # West, moving East
            p0 = (400.0, 450.0)
            if self.route == "STRAIGHT":
                p1 = (500.0, 450.0)
                p2 = (600.0, 450.0)
            elif self.route == "LEFT": # turns to North exit
                p1 = (550.0, 450.0)
                p2 = (550.0, 300.0)
            else: # RIGHT, turns to South exit
                p1 = (450.0, 450.0)
                p2 = (450.0, 500.0)
                
        return (p0, p1, p2)

    def _estimate_path_length(self):
        """
        Estimates the total length of the quadratic Bezier path inside the intersection.
        """
        p0, p1, p2 = self.bezier_pts
        length = 0.0
        prev_pt = p0
        samples = 15
        for i in range(1, samples + 1):
            t_val = i / float(samples)
            pt, _ = get_quadratic_bezier_point(p0, p1, p2, t_val)
            length += ((pt[0] - prev_pt[0])**2 + (pt[1] - prev_pt[1])**2)**0.5
            prev_pt = pt
        return max(1.0, length)

    def get_heading_direction(self):
        """
        Returns a unit vector pointing in the direction of motion.
        """
        if self.state == "APPROACHING":
            if self.spawn_direction == "North": return 0.0, 1.0
            elif self.spawn_direction == "South": return 0.0, -1.0
            elif self.spawn_direction == "East": return -1.0, 0.0
            else: return 1.0, 0.0
        elif self.state == "EXITED":
            # Determine exit direction from vx, vy
            mag = (self.vx**2 + self.vy**2)**0.5
            if mag > 0.0:
                return self.vx / mag, self.vy / mag
            else:
                return self.get_exit_heading_direction()
        else: # INTERSECTION
            _, (tx, ty) = get_quadratic_bezier_point(*self.bezier_pts, self.t)
            mag = (tx**2 + ty**2)**0.5
            if mag > 0.0:
                return tx / mag, ty / mag
            else:
                return 0.0, 1.0

    def get_exit_heading_direction(self):
        """
        Returns exit direction unit vector based on spawn direction and route.
        """
        if self.spawn_direction == "North":
            if self.route == "STRAIGHT": return 0.0, 1.0
            elif self.route == "LEFT": return 1.0, 0.0
            else: return -1.0, 0.0
        elif self.spawn_direction == "South":
            if self.route == "STRAIGHT": return 0.0, -1.0
            elif self.route == "LEFT": return -1.0, 0.0
            else: return 1.0, 0.0
        elif self.spawn_direction == "East":
            if self.route == "STRAIGHT": return -1.0, 0.0
            elif self.route == "LEFT": return 0.0, 1.0
            else: return 0.0, -1.0
        else: # West
            if self.route == "STRAIGHT": return 1.0, 0.0
            elif self.route == "LEFT": return 0.0, -1.0
            else: return 0.0, 1.0

    def get_heading(self):
        """
        Returns the velocity/heading vector of the vehicle.
        """
        if self.state == "APPROACHING" or self.state == "EXITED":
            return self.vx, self.vy
        else:
            _, (tx, ty) = get_quadratic_bezier_point(*self.bezier_pts, self.t)
            # scale tangent vector to current speed
            mag = (tx**2 + ty**2)**0.5
            if mag > 0.0:
                return (tx / mag) * self.speed, (ty / mag) * self.speed
            return 0.0, 0.0

    def get_corners(self):
        """
        Returns the 4 corner coordinates of the rotated vehicle bounding box and its heading angle.
        """
        vx, vy = self.get_heading()
        if vx == 0.0 and vy == 0.0:
            hx, hy = self.get_heading_direction()
            angle = np.arctan2(hy, hx)
        else:
            angle = np.arctan2(vy, vx)
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        
        half_l = self.length / 2.0
        half_w = self.width / 2.0
        
        # Rotated offsets relative to center
        offsets = [
            (half_l, half_w),    # Front-Right
            (half_l, -half_w),   # Front-Left
            (-half_l, -half_w),  # Rear-Left
            (-half_l, half_w)    # Rear-Right
        ]
        
        corners = []
        for ol, ow in offsets:
            cx = self.x + ol * cos_a - ow * sin_a
            cy = self.y + ol * sin_a + ow * cos_a
            corners.append((int(cx), int(cy)))
            
        return corners, angle

    def get_next_position(self):
        """
        Predicts coordinates for the next simulation frame.
        """
        if self.state == "APPROACHING":
            hx, hy = self.get_heading_direction()
            return self.x + self.speed * hx, self.y + self.speed * hy
        elif self.state == "INTERSECTION":
            dt = self.speed / self.path_length
            next_t = min(1.0, self.t + dt)
            pt, _ = get_quadratic_bezier_point(*self.bezier_pts, next_t)
            return pt[0], pt[1]
        else: # EXITED
            hx, hy = self.get_heading_direction()
            return self.x + self.speed * hx, self.y + self.speed * hy

    def is_near_stop_line(self):
        """
        Checks if the approaching vehicle is close to its corresponding stop line.
        """
        if self.state != "APPROACHING":
            return False
            
        if self.spawn_direction == "North":
            dist = 300.0 - (self.y + self.length / 2.0)
        elif self.spawn_direction == "South":
            dist = (self.y - self.length / 2.0) - 500.0
        elif self.spawn_direction == "East":
            dist = (self.x - self.length / 2.0) - 600.0
        else: # West
            dist = 400.0 - (self.x + self.length / 2.0)
            
        return 0.0 <= dist < 35.0

    def would_cross_stop_line_next_step(self):
        """
        Checks if the vehicle's bumper would cross the stop line in the next frame.
        """
        if self.state != "APPROACHING":
            return False
            
        if self.spawn_direction == "North":
            return (self.y + self.length / 2.0 <= 300.0) and (self.y + self.length / 2.0 + self.speed >= 300.0)
        elif self.spawn_direction == "South":
            return (self.y - self.length / 2.0 >= 500.0) and (self.y - self.length / 2.0 - self.speed <= 500.0)
        elif self.spawn_direction == "East":
            return (self.x - self.length / 2.0 >= 600.0) and (self.x - self.length / 2.0 - self.speed <= 600.0)
        else: # West
            return (self.x + self.length / 2.0 <= 400.0) and (self.x + self.length / 2.0 + self.speed >= 400.0)

    def should_stop_for_light(self, signals):
        """
        Determines if the vehicle must stop due to a traffic light (RED/YELLOW).
        """
        if self.state != "APPROACHING":
            return False
            
        if self.is_emergency:
            return False
            
        # Red light violators ignore red lights
        signal = signals.get(self.spawn_direction, "RED")
        if self.is_violator and self.violation_type == "RED LIGHT JUMP" and signal == "RED":
            return False
            
        if signal == "RED" or signal == "YELLOW":
            if self.is_near_stop_line() or self.would_cross_stop_line_next_step():
                return True
        return False

    def get_lead_vehicle_and_gap(self, vehicles, signals, pedestrians, is_night_mode):
        """
        Finds the closest lead vehicle, stop light, or pedestrian in front of us.
        Returns (obstacle_id, gap, speed_difference).
        """
        lead_veh = None
        min_gap = 9999.0
        lead_speed = 0.0

        hx, hy = self.get_heading_direction()
        
        # Front bumper position
        bx = self.x + (self.length / 2.0) * hx
        by = self.y + (self.length / 2.0) * hy

        # 1. Check traffic light stop line
        if self.state == "APPROACHING" and not self.is_emergency:
            if self.should_stop_for_light(signals):
                if self.spawn_direction == "North":
                    s_light = 300.0 - (self.y + self.length / 2.0)
                elif self.spawn_direction == "South":
                    s_light = (self.y - self.length / 2.0) - 500.0
                elif self.spawn_direction == "East":
                    s_light = (self.x - self.length / 2.0) - 600.0
                else: # West
                    s_light = 400.0 - (self.x + self.length / 2.0)
                
                if s_light >= -10.0:
                    if s_light < min_gap:
                        min_gap = s_light
                        lead_speed = 0.0
                        lead_veh = "LIGHT"

        # 2. Check pedestrians
        for ped in pedestrians:
            dx = ped.x - bx
            dy = ped.y - by
            d_long = dx * hx + dy * hy
            d_lat = -dx * hy + dy * hx
            
            # Pedestrian is ahead and in our lane path
            if 0.0 <= d_long < 75.0 and abs(d_lat) < 22.0:
                if d_long < min_gap:
                    min_gap = d_long
                    lead_speed = 0.0
                    lead_veh = "PEDESTRIAN"

        # 3. Check other vehicles
        for other in vehicles:
            if other == self:
                continue
                
            if self.state == "APPROACHING":
                if other.spawn_direction == self.spawn_direction:
                    # Same road, same lane check
                    dx = other.x - self.x
                    dy = other.y - self.y
                    proj_long = dx * hx + dy * hy
                    proj_lat = -dx * hy + dy * hx
                    
                    if proj_long > 0.0 and abs(proj_lat) < 18.0:
                        gap = proj_long - (self.length + other.length) / 2.0
                        if gap >= -10.0 and gap < min_gap:
                            min_gap = gap
                            lead_speed = other.speed
                            lead_veh = other
                            
                # Yield to vehicles inside the intersection if we are at stop line
                elif other.state == "INTERSECTION" and (self.is_near_stop_line() or self.would_cross_stop_line_next_step()):
                    path_pts = [
                        self.bezier_pts[0],
                        get_quadratic_bezier_point(*self.bezier_pts, 0.25)[0],
                        get_quadratic_bezier_point(*self.bezier_pts, 0.5)[0],
                        get_quadratic_bezier_point(*self.bezier_pts, 0.75)[0],
                        self.bezier_pts[2]
                    ]
                    for pt in path_pts:
                        d = ((pt[0] - other.x)**2 + (pt[1] - other.y)**2)**0.5
                        gap = d - (self.length + other.length) / 2.0
                        if gap < min_gap and gap < 35.0:
                            min_gap = max(1.0, gap)
                            lead_speed = other.speed
                            lead_veh = other

            elif self.state == "INTERSECTION":
                if other.state == "INTERSECTION":
                    if other.spawn_direction == self.spawn_direction and other.route == self.route:
                        # Same route path in intersection
                        if other.t > self.t:
                            gap = (other.t - self.t) * self.path_length - (self.length + other.length) / 2.0
                            if gap >= -10.0 and gap < min_gap:
                                min_gap = gap
                                lead_speed = other.speed
                                lead_veh = other
                    else:
                        # Cross routing overlap check
                        d = ((self.x - other.x)**2 + (self.y - other.y)**2)**0.5
                        dx = other.x - self.x
                        dy = other.y - self.y
                        proj = dx * hx + dy * hy
                        if proj > 0.0:
                            gap = d - (self.length + other.length) / 2.0
                            if gap >= -10.0 and gap < min_gap and gap < 45.0:
                                # Deadlock resolution: if both vehicles are stuck in the intersection,
                                # the one with the higher wait time (or lexicographical RC order) gets priority.
                                if self.speed < 0.25 and other.speed < 0.25:
                                    if self.wait_time > other.wait_time:
                                        continue
                                    elif self.wait_time == other.wait_time and self.rc_number > other.rc_number:
                                        continue
                                min_gap = gap
                                lead_speed = other.speed
                                lead_veh = other
                                
            elif self.state == "EXITED":
                if other.state == "EXITED":
                    # Check if on same exit path
                    dx = other.x - self.x
                    dy = other.y - self.y
                    proj_long = dx * hx + dy * hy
                    proj_lat = -dx * hy + dy * hx
                    
                    if proj_long > 0.0 and abs(proj_lat) < 18.0:
                        gap = proj_long - (self.length + other.length) / 2.0
                        if gap >= -10.0 and gap < min_gap:
                            min_gap = gap
                            lead_speed = other.speed
                            lead_veh = other

        if lead_veh is not None:
            return lead_veh, max(1.0, min_gap), (self.speed - lead_speed)
        return None, None, 0.0

    def update_idm_speed(self, vehicles, signals, pedestrians, is_night_mode):
        """
        Updates the vehicle's speed using the Intelligent Driver Model (IDM).
        """
        # IDM parameters
        a_max = 0.15   # Max acceleration (pixels/frame^2)
        b_comf = 0.20  # Comfortable deceleration (pixels/frame^2)
        s0 = 15.0      # Standstill spacing gap
        T = 1.0        # Safe time headway (in frames)
        delta = 4      # Acceleration exponent

        # Determine target free-flow speed
        v0 = self.desired_speed

        lead_veh, gap, dv = self.get_lead_vehicle_and_gap(vehicles, signals, pedestrians, is_night_mode)
        
        v = self.speed
        
        if gap is not None:
            # Calculate desired dynamic gap
            # s* = s0 + v * T + (v * dv) / (2 * sqrt(a_max * b_comf))
            term_dyn = (v * dv) / (2.0 * (a_max * b_comf)**0.5)
            s_star = s0 + max(0.0, v * T + term_dyn)
            accel = a_max * (1.0 - (v / v0)**delta - (s_star / gap)**2)
        else:
            # Free acceleration
            accel = a_max * (1.0 - (v / v0)**delta)
            
        self.speed += accel
        self.speed = max(0.0, min(self.desired_speed, self.speed))
        
        # Set is_braking flag for brake light rendering
        if accel < -0.015 or (self.speed < 0.25 and gap is not None and gap < 35.0):
            self.is_braking = True
        else:
            self.is_braking = False

    def move(self, vehicles, signals, pedestrians, is_night_mode):
        """
        Updates the vehicle's coordinates and handles state transitions.
        """
        # 1. Update velocity via IDM
        self.update_idm_speed(vehicles, signals, pedestrians, is_night_mode)
        
        if self.speed < 0.1:
            self.wait_time += 1
            self.total_wait_time += 1
        else:
            self.wait_time = 0
            
        # 2. State-based position updating
        if self.state == "APPROACHING":
            hx, hy = self.get_heading_direction()
            self.vx = self.speed * hx
            self.vy = self.speed * hy
            self.x += self.vx
            self.y += self.vy
            
            # Transition to INTERSECTION when the center crosses the stop line coordinates
            crossed = False
            if self.spawn_direction == "North" and self.y >= 300.0:
                crossed = True
            elif self.spawn_direction == "South" and self.y <= 500.0:
                crossed = True
            elif self.spawn_direction == "East" and self.x <= 600.0:
                crossed = True
            elif self.spawn_direction == "West" and self.x >= 400.0:
                crossed = True
                
            if crossed:
                self.state = "INTERSECTION"
                self.t = 0.0
                self.x, self.y = self.bezier_pts[0]
                
                # Check for violations when entering the intersection
                if not self.is_emergency and not self.challan_issued:
                    current_signal = signals.get(self.spawn_direction, "RED")
                    violation_detected = False
                    violation_name = ""
                    fine_amount = 0
                    
                    if current_signal == "RED":
                        violation_detected = True
                        violation_name = "RED LIGHT JUMP"
                        fine_amount = 1000
                    elif self.speed > 3.2:
                        violation_detected = True
                        violation_name = "OVER SPEEDING"
                        fine_amount = 2000
                        
                    if violation_detected:
                        self.challan_issued = True
                        self.violation_flash_timer = 90
                        global issued_challans
                        issued_challans.append({
                            "rc": self.rc_number,
                            "type": violation_name,
                            "fine": f"Rs. {fine_amount}"
                        })
                        if len(issued_challans) > 5:
                            issued_challans.pop(0)
                
        elif self.state == "INTERSECTION":
            self.t += self.speed / self.path_length
            if self.t >= 1.0:
                self.state = "EXITED"
                self.x, self.y = self.bezier_pts[2]
                
                # Assign exit heading unit vector
                hx, hy = self.get_exit_heading_direction()
                self.vx = self.speed * hx
                self.vy = self.speed * hy
            else:
                pt, _ = get_quadratic_bezier_point(*self.bezier_pts, self.t)
                self.x, self.y = pt[0], pt[1]
                
        else: # EXITED
            hx, hy = self.get_heading_direction()
            self.vx = self.speed * hx
            self.vy = self.speed * hy
            self.x += self.vx
            self.y += self.vy

    def draw(self, frame, frame_count):
        """
        Renders detailed vehicle styling with chassis, wheels, lights, and headlight cones.
        """
        corners, angle = self.get_corners()
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        
        # 1. DRAW WHEELS (Black boxes)
        wheel_w = 4
        wheel_l = 8
        wheel_offsets = [
            (0.3 * self.length, self.width / 2.0),
            (0.3 * self.length, -self.width / 2.0),
            (-0.3 * self.length, self.width / 2.0),
            (-0.3 * self.length, -self.width / 2.0)
        ]
        for wl, ww in wheel_offsets:
            # Rotate wheel centers
            wx = self.x + wl * cos_a - ww * sin_a
            wy = self.y + wl * sin_a + ww * cos_a
            # Wheel corners
            w_corners = []
            for owl, oww in [(wheel_l/2.0, wheel_w/2.0), (wheel_l/2.0, -wheel_w/2.0), (-wheel_l/2.0, -wheel_w/2.0), (-wheel_l/2.0, wheel_w/2.0)]:
                wcx = wx + owl * cos_a - oww * sin_a
                wcy = wy + owl * sin_a + oww * cos_a
                w_corners.append((int(wcx), int(wcy)))
            cv2.fillPoly(frame, [np.array(w_corners)], (15, 15, 15))

        # 2. DRAW MAIN VEHICLE BODY
        body_color = self.color
        cv2.fillPoly(frame, [np.array(corners)], body_color)
        
        # Draw vehicle outline
        outline_color = (255, 255, 255) if self.is_emergency else (30, 30, 30)
        cv2.polylines(frame, [np.array(corners)], True, outline_color, 1)

        # 3. DRAW CABIN GLASS (Dark overlay)
        half_l = self.length / 2.0
        half_w = self.width / 2.0
        cabin_pts = [
            (0.15 * self.length, 0.7 * half_w),
            (0.15 * self.length, -0.7 * half_w),
            (-0.3 * self.length, -0.7 * half_w),
            (-0.3 * self.length, 0.7 * half_w)
        ]
        cabin_corners = []
        for cl, cw in cabin_pts:
            cx = self.x + cl * cos_a - cw * sin_a
            cy = self.y + cl * sin_a + cw * cos_a
            cabin_corners.append((int(cx), int(cy)))
        cv2.fillPoly(frame, [np.array(cabin_corners)], (50, 50, 50))
        cv2.polylines(frame, [np.array(cabin_corners)], True, (80, 80, 80), 1)

        # 4. HEADLIGHTS (Yellow front circles)
        hl_y = 0.7 * half_w
        hl_left_x = self.x + half_l * cos_a - (-hl_y) * sin_a
        hl_left_y = self.y + half_l * sin_a + (-hl_y) * cos_a
        hl_right_x = self.x + half_l * cos_a - hl_y * sin_a
        hl_right_y = self.y + half_l * sin_a + hl_y * cos_a
        
        cv2.circle(frame, (int(hl_left_x), int(hl_left_y)), 3, (150, 255, 255), -1)
        cv2.circle(frame, (int(hl_right_x), int(hl_right_y)), 3, (150, 255, 255), -1)

        # 5. TAILLIGHTS (Red rear circles)
        tl_y = 0.7 * half_w
        tl_left_x = self.x - half_l * cos_a - (-tl_y) * sin_a
        tl_left_y = self.y - half_l * sin_a + (-tl_y) * cos_a
        tl_right_x = self.x - half_l * cos_a - tl_y * sin_a
        tl_right_y = self.y - half_l * sin_a + tl_y * cos_a
        
        braking = self.is_braking
        brake_color = (0, 0, 255) if braking else (0, 0, 150)
        cv2.circle(frame, (int(tl_left_x), int(tl_left_y)), 2, brake_color, -1)
        cv2.circle(frame, (int(tl_right_x), int(tl_right_y)), 2, brake_color, -1)

        # 6. EMERGENCY SIREN (Flashing Red/Blue)
        if self.is_emergency:
            siren_left_x = self.x - 0.05 * self.length * cos_a - (-0.3 * half_w) * sin_a
            siren_left_y = self.y - 0.05 * self.length * sin_a + (-0.3 * half_w) * cos_a
            siren_right_x = self.x - 0.05 * self.length * cos_a - 0.3 * half_w * sin_a
            siren_right_y = self.y - 0.05 * self.length * sin_a + 0.3 * half_w * cos_a
            
            # Siren strobe logic
            flash_state = (frame_count // 6) % 2
            color_left = (255, 0, 0) if flash_state == 0 else (0, 0, 255) # Blue/Red BGR
            color_right = (0, 0, 255) if flash_state == 0 else (255, 0, 0)
            
            cv2.circle(frame, (int(siren_left_x), int(siren_left_y)), 3, color_left, -1)
            cv2.circle(frame, (int(siren_right_x), int(siren_right_y)), 3, color_right, -1)

        # 7. ROUTE TEXT LABEL
        label = "E" if self.is_emergency else self.route[0]
        text_color = (255, 255, 255) if (self.color[0] + self.color[1] + self.color[2] < 380) else (10, 10, 10)
        cv2.putText(
            frame,
            label,
            (int(self.x - 3), int(self.y + 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            text_color,
            1,
            cv2.LINE_AA
        )

        # 8. VIOLATION FLASHING EFFECT
        if self.violation_flash_timer > 0:
            self.violation_flash_timer -= 1
            # Flashing red ring around vehicle
            flash_state = (frame_count // 5) % 2
            ring_color = (0, 0, 255) if flash_state == 0 else (0, 0, 100)
            
            # Draw red circle around vehicle center
            cv2.circle(frame, (int(self.x), int(self.y)), int(max(self.length, self.width) * 0.8), ring_color, 2, cv2.LINE_AA)
            
            # Draw text label above vehicle
            text_x = int(self.x - 45)
            text_y = int(self.y - self.length/2 - 10)
            
            # Clamp coordinates to screen boundaries to keep it visible
            text_x = max(10, min(WIDTH - 150, text_x))
            text_y = max(20, min(HEIGHT - 10, text_y))
            
            cv2.putText(
                frame,
                f"CHALLAN: {self.violation_type}",
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (50, 50, 255),
                1,
                cv2.LINE_AA
            )
            cv2.putText(
                frame,
                f"RC: {self.rc_number}",
                (text_x, text_y + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 255, 255),
                1,
                cv2.LINE_AA
            )

        # 9. IMPATIENT HONKING VISUALS
        if self.state == "INTERSECTION" and self.wait_time > 80:
            # Radiating circular sound waves from front bumper
            hx, hy = self.get_heading_direction()
            bx = self.x + (self.length / 2.0) * hx
            by = self.y + (self.length / 2.0) * hy
            
            # Sound waves pulse and expand
            wave_phase = (frame_count // 3) % 15
            for r in [wave_phase + 5, wave_phase + 15]:
                if r < 25:
                    alpha = (25 - r) / 20.0
                    color = (0, int(200 * alpha), int(255 * alpha))
                    cv2.circle(frame, (int(bx), int(by)), r, color, 1, cv2.LINE_AA)
            
            # Draw speech honk bubble every other few frames
            if (frame_count // 8) % 2 == 0:
                text_x = int(self.x - 24)
                text_y = int(self.y - self.length / 2.0 - 15)
                text_x = max(15, min(WIDTH - 75, text_x))
                text_y = max(35, min(HEIGHT - 15, text_y))
                
                # Draw bubble pointer
                pointer_pts = np.array([
                    (text_x + 18, text_y + 4),
                    (text_x + 28, text_y + 4),
                    (int(self.x), int(self.y - self.length / 2.0))
                ], dtype=np.int32)
                cv2.fillPoly(frame, [pointer_pts], (0, 80, 255)) # Vibrant orange-red fill
                cv2.polylines(frame, [pointer_pts], True, (200, 220, 255), 1, cv2.LINE_AA)
                
                # Bubble body
                cv2.rectangle(frame, (text_x - 6, text_y - 12), (text_x + 48, text_y + 4), (0, 80, 255), -1)
                cv2.rectangle(frame, (text_x - 6, text_y - 12), (text_x + 48, text_y + 4), (200, 220, 255), 1, cv2.LINE_AA)
                
                # Text inside bubble
                cv2.putText(
                    frame,
                    "HONK!",
                    (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

    def draw_light_cone(self, overlay):
        """
        Renders transparent yellow headlight beams extending from the front of the vehicle.
        """
        vx, vy = self.get_heading_direction()
        angle = np.arctan2(vy, vx)
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        
        half_l = self.length / 2.0
        half_w = self.width / 2.0
        hl_y = 0.7 * half_w
        
        # Source points (headlights)
        hl_left = (self.x + half_l * cos_a - (-hl_y) * sin_a, self.y + half_l * sin_a + (-hl_y) * cos_a)
        hl_right = (self.x + half_l * cos_a - hl_y * sin_a, self.y + half_l * sin_a + hl_y * cos_a)
        
        # Beam range endpoints
        beam_length = 65.0
        beam_spread = 22.0
        cone_left_end = (self.x + (half_l + beam_length) * cos_a - (-hl_y - beam_spread) * sin_a, 
                         self.y + (half_l + beam_length) * sin_a + (-hl_y - beam_spread) * cos_a)
        cone_right_end = (self.x + (half_l + beam_length) * cos_a - (hl_y + beam_spread) * sin_a, 
                          self.y + (half_l + beam_length) * sin_a + (hl_y + beam_spread) * cos_a)
        
        # Combine points into a polygon
        pts = np.array([hl_left, hl_right, cone_right_end, cone_left_end], dtype=np.int32)
        cv2.fillPoly(overlay, [pts], (150, 255, 255)) # Light yellow beam

# =====================================
# TRAFFIC LIGHT CONTROLLER
# =====================================

# =====================================
# PEDESTRIAN CLASS
# =====================================

class Pedestrian:
    def __init__(self, crosswalk_name, direction):
        self.crosswalk_name = crosswalk_name
        self.direction = direction
        self.progress = 0.0
        self.speed = random.uniform(1.0, 1.6)
        
        # Coordinates matching the boundaries:
        # North: horizontal crosswalk, x from 400 to 600, y = 285
        # South: horizontal crosswalk, x from 400 to 600, y = 515
        # East: vertical crosswalk, x = 615, y from 300 to 500
        # West: vertical crosswalk, x = 385, y from 300 to 500
        
        if crosswalk_name == "North":
            self.y = 285.0
            if direction == "forward":
                self.start_x, self.end_x = 400.0, 600.0
            else:
                self.start_x, self.end_x = 600.0, 400.0
            self.x = self.start_x
            
        elif crosswalk_name == "South":
            self.y = 515.0
            if direction == "forward":
                self.start_x, self.end_x = 400.0, 600.0
            else:
                self.start_x, self.end_x = 600.0, 400.0
            self.x = self.start_x
            
        elif crosswalk_name == "East":
            self.x = 615.0
            if direction == "forward":
                self.start_y, self.end_y = 300.0, 500.0
            else:
                self.start_y, self.end_y = 500.0, 300.0
            self.y = self.start_y
            
        elif crosswalk_name == "West":
            self.x = 385.0
            if direction == "forward":
                self.start_y, self.end_y = 300.0, 500.0
            else:
                self.start_y, self.end_y = 500.0, 300.0
            self.y = self.start_y

    def update(self):
        if self.crosswalk_name in ("North", "South"):
            dist = abs(self.end_x - self.start_x)
            step = self.speed if self.end_x > self.start_x else -self.speed
            self.x += step
            self.progress = abs(self.x - self.start_x) / dist
        else:
            dist = abs(self.end_y - self.start_y)
            step = self.speed if self.end_y > self.start_y else -self.speed
            self.y += step
            self.progress = abs(self.y - self.start_y) / dist
            
    def is_finished(self):
        return self.progress >= 1.0

    def draw(self, frame, ambient_factor=1.0):
        # Pulsing radius for walking micro-animation
        radius = 5 + int(1.5 * np.sin(self.progress * 40.0))
        # Draw a soft shadow
        cv2.circle(frame, (int(self.x) + 1, int(self.y) + 1), radius, (10, 10, 10), -1)
        # Draw pedestrian body in bright pink/cyan scaled by ambient light
        color = (int(220 * ambient_factor), int(80 * ambient_factor), int(240 * ambient_factor)) # Pink/Cyan
        cv2.circle(frame, (int(self.x), int(self.y)), radius, color, -1)
        cv2.circle(frame, (int(self.x), int(self.y)), radius, (255, 255, 255), 1)


# =====================================
# TRAFFIC LIGHT CONTROLLER
# =====================================

class TrafficLightController:
    def __init__(self, switch_frames=200, yellow_frames=45, all_red_frames=45):
        self.switch_frames = switch_frames
        self.yellow_frames = yellow_frames
        self.all_red_frames = all_red_frames
        self.timer = switch_frames
        self.current_green = "North"
        self.phase = "GREEN"  # "GREEN", "YELLOW", "ALL_RED", "PEDESTRIAN", "FLASHING_YELLOW"
        self.signals = {
            "North": "RED",
            "South": "RED",
            "East": "RED",
            "West": "RED"
        }
        self.signals[self.current_green] = "GREEN"
        self.override_active = False
        self.pedestrian_requested = False

    def get_order(self):
        global preset
        if preset == 1:
            return ["North", "East", "West", "South"]
        elif preset == 2:
            return ["East", "West", "South"]
        elif preset == 3:
            return ["South", "West"]
        return ["North", "East", "West", "South"]

    def update(self, vehicles, pedestrians_list, is_night_mode):
        # Check for emergency vehicle overrides
        emergency_veh = next((v for v in vehicles if v.is_emergency and v.state in ("APPROACHING", "INTERSECTION")), None)
        
        # Ensure current green light is in current layout order
        order = self.get_order()
        if self.current_green not in order and len(order) > 0:
            self.current_green = order[0]
            self.phase = "GREEN"
            self.timer = self.switch_frames
            for road in self.signals:
                self.signals[road] = "RED"
            self.signals[self.current_green] = "GREEN"

        if emergency_veh:
            e_road = emergency_veh.spawn_direction
            if e_road in order:
                if self.phase == "PEDESTRIAN":
                    self.phase = "GREEN"
                    self.current_green = e_road
                    self.timer = 350
                    for road in self.signals:
                        self.signals[road] = "RED"
                    self.signals[self.current_green] = "GREEN"
                    self.override_active = True
                elif self.current_green != e_road:
                    if self.phase == "GREEN":
                        self.phase = "YELLOW"
                        self.timer = self.yellow_frames
                        self.signals[self.current_green] = "YELLOW"
                        self.override_active = True
                    elif self.phase == "YELLOW":
                        self.timer -= 1
                        if self.timer <= 0:
                            self.phase = "ALL_RED"
                            self.timer = self.all_red_frames
                            for road in self.signals:
                                self.signals[road] = "RED"
                    elif self.phase == "ALL_RED":
                        self.timer -= 1
                        if self.timer <= 0:
                            self.phase = "GREEN"
                            self.current_green = e_road
                            self.timer = 350
                            for road in self.signals:
                                self.signals[road] = "RED"
                            self.signals[self.current_green] = "GREEN"
                            self.override_active = True
                else:
                    self.phase = "GREEN"
                    for road in self.signals:
                        self.signals[road] = "RED"
                    self.signals[self.current_green] = "GREEN"
                    self.timer = max(self.timer, 60)
                    self.override_active = True
            else:
                self.override_active = False
        else:
            self.override_active = False
            self.timer -= 1
            
            if self.phase == "GREEN":
                if self.timer <= 0 or self.pedestrian_requested:
                    self.phase = "YELLOW"
                    self.timer = self.yellow_frames
                    for road in self.signals:
                        self.signals[road] = "RED"
                    self.signals[self.current_green] = "YELLOW"
                    
            elif self.phase == "YELLOW":
                if self.timer <= 0:
                    self.phase = "ALL_RED"
                    self.timer = self.all_red_frames
                    for road in self.signals:
                        self.signals[road] = "RED"
                        
            elif self.phase == "ALL_RED":
                if self.timer <= 0:
                    # Transition to Pedestrian phase if requested
                    if self.pedestrian_requested:
                        self.phase = "PEDESTRIAN"
                        self.timer = 220
                        self.pedestrian_requested = False
                        global trigger_pedestrian_spawn
                        trigger_pedestrian_spawn = True
                    else:
                        self.phase = "GREEN"
                        if len(order) > 0:
                            if self.current_green in order:
                                idx = (order.index(self.current_green) + 1) % len(order)
                                # Periodic pedestrian phase at the end of the full cycle
                                if idx == 0 and len(order) > 1:
                                    self.phase = "PEDESTRIAN"
                                    self.timer = 220
                                    trigger_pedestrian_spawn = True
                                else:
                                    self.current_green = order[idx]
                            else:
                                self.current_green = order[0]
                                
                        if self.phase == "GREEN":
                            q_size = sum(1 for v in vehicles if v.spawn_direction == self.current_green and v.state == "APPROACHING")
                            green_time = min(600, max(250, 250 + q_size * 30))
                            self.timer = green_time
                            for road in self.signals:
                                self.signals[road] = "RED"
                            self.signals[self.current_green] = "GREEN"
                            
            elif self.phase == "PEDESTRIAN":
                for road in self.signals:
                    self.signals[road] = "RED"
                if self.timer <= 0 and len(pedestrians_list) == 0:
                    self.phase = "GREEN"
                    if len(order) > 0:
                        if self.current_green in order:
                            idx = (order.index(self.current_green) + 1) % len(order)
                            self.current_green = order[idx]
                        else:
                            self.current_green = order[0]
                    
                    q_size = sum(1 for v in vehicles if v.spawn_direction == self.current_green and v.state == "APPROACHING")
                    green_time = min(600, max(250, 250 + q_size * 30))
                    self.timer = green_time
                    for road in self.signals:
                        self.signals[road] = "RED"
                    self.signals[self.current_green] = "GREEN"

    def draw(self, frame, is_night_mode=False, frame_count=0, ambient_factor=1.0):
        """
        Renders real 3-bulb traffic lights at active intersection corners.
        """
        active_roads = self.get_order()
        
        for road, state in self.signals.items():
            if road not in active_roads:
                continue
                
            # Dim the housing at night
            housing_bg = (int(20 * ambient_factor), int(20 * ambient_factor), int(20 * ambient_factor))
            housing_border = (int(60 * ambient_factor), int(60 * ambient_factor), int(60 * ambient_factor))
            
            if road == "North":
                # Vertical housing
                cv2.rectangle(frame, (370, 226), (394, 292), housing_bg, -1)
                cv2.rectangle(frame, (370, 226), (394, 292), housing_border, 1)
                self._draw_bulb(frame, (382, 238), "RED", state == "RED", (0, 0, 255), is_night_mode, frame_count)
                self._draw_bulb(frame, (382, 259), "YELLOW", state == "YELLOW", (0, 240, 240), is_night_mode, frame_count)
                self._draw_bulb(frame, (382, 280), "GREEN", state == "GREEN", (0, 255, 0), is_night_mode, frame_count)
                
            elif road == "South":
                # Vertical housing
                cv2.rectangle(frame, (606, 508), (630, 574), housing_bg, -1)
                cv2.rectangle(frame, (606, 508), (630, 574), housing_border, 1)
                self._draw_bulb(frame, (618, 520), "RED", state == "RED", (0, 0, 255), is_night_mode, frame_count)
                self._draw_bulb(frame, (618, 541), "YELLOW", state == "YELLOW", (0, 240, 240), is_night_mode, frame_count)
                self._draw_bulb(frame, (618, 562), "GREEN", state == "GREEN", (0, 255, 0), is_night_mode, frame_count)
                
            elif road == "East":
                # Horizontal housing
                cv2.rectangle(frame, (608, 230), (674, 254), housing_bg, -1)
                cv2.rectangle(frame, (608, 230), (674, 254), housing_border, 1)
                self._draw_bulb(frame, (620, 242), "RED", state == "RED", (0, 0, 255), is_night_mode, frame_count)
                self._draw_bulb(frame, (641, 242), "YELLOW", state == "YELLOW", (0, 240, 240), is_night_mode, frame_count)
                self._draw_bulb(frame, (662, 242), "GREEN", state == "GREEN", (0, 255, 0), is_night_mode, frame_count)
                
            elif road == "West":
                # Horizontal housing
                cv2.rectangle(frame, (326, 546), (392, 570), housing_bg, -1)
                cv2.rectangle(frame, (326, 546), (392, 570), housing_border, 1)
                self._draw_bulb(frame, (380, 558), "RED", state == "RED", (0, 0, 255), is_night_mode, frame_count)
                self._draw_bulb(frame, (359, 558), "YELLOW", state == "YELLOW", (0, 240, 240), is_night_mode, frame_count)
                self._draw_bulb(frame, (338, 558), "GREEN", state == "GREEN", (0, 255, 0), is_night_mode, frame_count)

    def _draw_bulb(self, frame, center, name, is_active, color, is_night_mode, frame_count):
        if is_active:
            # Glow halo
            cv2.circle(frame, center, 8, [int(c*0.4) for c in color], -1)
            cv2.circle(frame, center, 5, color, -1)
            cv2.circle(frame, center, 5, (255, 255, 255), 1)
        else:
            # Dim bulb
            dim_color = [int(c*0.18) for c in color]
            cv2.circle(frame, center, 5, dim_color, -1)

# =====================================
# ENVIRONMENT DRAWING HELPERS
# =====================================

def draw_zebra_crossing(frame, start_x, start_y, end_x, end_y, orientation):
    """
    Renders zebra pattern crosswalks at entry points.
    """
    color = (130, 130, 130)
    if orientation == 'H': # Vertical lines for horizontal crosswalk
        for x in range(start_x, end_x, 14):
            cv2.rectangle(frame, (x, start_y), (x + 7, end_y), color, -1)
    else: # Horizontal lines for vertical crosswalk
        for y in range(start_y, end_y, 14):
            cv2.rectangle(frame, (start_x, y), (end_x, y + 7), color, -1)

def draw_arrow(frame, center, direction, size=12, color=(120, 120, 120)):
    """
    Draws neat directions arrows inside lanes.
    """
    cx, cy = center
    if direction == 'down':
        cv2.line(frame, (cx, cy - size), (cx, cy + size), color, 2, cv2.LINE_AA)
        cv2.line(frame, (cx, cy + size), (cx - 4, cy + size - 4), color, 2, cv2.LINE_AA)
        cv2.line(frame, (cx, cy + size), (cx + 4, cy + size - 4), color, 2, cv2.LINE_AA)
    elif direction == 'up':
        cv2.line(frame, (cx, cy - size), (cx, cy + size), color, 2, cv2.LINE_AA)
        cv2.line(frame, (cx - 4, cy - size + 4), (cx, cy - size), color, 2, cv2.LINE_AA)
        cv2.line(frame, (cx + 4, cy - size + 4), (cx, cy - size), color, 2, cv2.LINE_AA)
    elif direction == 'left':
        cv2.line(frame, (cx - size, cy), (cx + size, cy), color, 2, cv2.LINE_AA)
        cv2.line(frame, (cx - size, cy), (cx - size + 4, cy - 4), color, 2, cv2.LINE_AA)
        cv2.line(frame, (cx - size, cy), (cx - size + 4, cy + 4), color, 2, cv2.LINE_AA)
    elif direction == 'right':
        cv2.line(frame, (cx - size, cy), (cx + size, cy), color, 2, cv2.LINE_AA)
        cv2.line(frame, (cx + size, cy), (cx + size - 4, cy - 4), color, 2, cv2.LINE_AA)
        cv2.line(frame, (cx + size, cy), (cx + size - 4, cy + 4), color, 2, cv2.LINE_AA)

def can_spawn(direction, lane_val, vehicles):
    """
    Ensures safe spawn buffer distance so vehicles don't overlap on creation.
    """
    if direction == "South":
        sx, sy = lane_val, float(HEIGHT)
    elif direction == "West":
        sx, sy = 0.0, lane_val
    elif direction == "North":
        sx, sy = 450.0, 0.0
    else: # East
        sx, sy = float(WIDTH), 350.0
        
    for v in vehicles:
        dist = ((v.x - sx)**2 + (v.y - sy)**2)**0.5
        if dist < 85.0:
            return False
    return True

# =====================================
# MAIN INITIALIZATION & RUN
# =====================================

# =====================================
# MAIN INITIALIZATION & RUN
# =====================================

preset = 1
time_multiplier = 1
pedestrians = []
pedestrians_spawned_for_phase = False
trigger_pedestrian_spawn = False

vehicles = []
frame_count = 0
served_count = 0
total_wait_time_sum = 0
emergency_overrides = 0
controller = TrafficLightController(switch_frames=220, yellow_frames=45, all_red_frames=50)

# Spawn scheduling
spawn_timer = 0

# Main loop
while True:
    # 0. TIME, UPDATES, AND ROAD DRAWING (looped for fast-forward)
    for _ in range(time_multiplier):
        time_of_day_frames = frame_count % 7200
        hour = time_of_day_frames // 300
        minute = (time_of_day_frames % 300) // 5
        is_night_mode = (hour in [23, 0, 1, 2, 3, 4])
        is_rush_hour = (hour in [8, 9, 17, 18])
        
        # Cosine wave for smooth daylight transition (noon = 1.0, midnight = 0.12)
        ambient_factor = 0.56 + 0.44 * np.cos((hour - 12) * np.pi / 12.0)
        
        # 1. BASE BACKGROUND & ROADS (scaled by ambient factor)
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        
        grass_color = (int(30 * ambient_factor), int(35 * ambient_factor), int(30 * ambient_factor))
        road_color = (int(46 * ambient_factor), int(46 * ambient_factor), int(48 * ambient_factor))
        curb_color = (int(160 * ambient_factor), int(160 * ambient_factor), int(160 * ambient_factor))
        white_lane_color = (int(240 * ambient_factor), int(240 * ambient_factor), int(240 * ambient_factor))
        yellow_lane_color = (0, int(180 * ambient_factor), int(255 * ambient_factor))
        zebra_color = (int(130 * ambient_factor), int(130 * ambient_factor), int(130 * ambient_factor))
        arrow_color = (int(120 * ambient_factor), int(120 * ambient_factor), int(120 * ambient_factor))
        
        frame[:, :] = grass_color

        # Draw roads based on preset configuration
        if preset == 2:
            # T-Junction: North road is blocked (drawn as grass)
            cv2.rectangle(frame, (400, 300), (600, HEIGHT), road_color, -1) # Vertical road (South only)
            cv2.rectangle(frame, (0, 300), (WIDTH, 500), road_color, -1) # Horizontal road
            
            # Curbs
            cv2.line(frame, (0, 300), (WIDTH, 300), curb_color, 2) # Top curb line is solid/continuous
            cv2.line(frame, (0, 500), (400, 500), curb_color, 2)
            cv2.line(frame, (600, 500), (WIDTH, 500), curb_color, 2)
            cv2.line(frame, (400, 300), (400, HEIGHT), curb_color, 2)
            cv2.line(frame, (600, 300), (600, HEIGHT), curb_color, 2)
            
            # Roadblock at North entry point
            cv2.rectangle(frame, (400, 296), (600, 304), (0, 180, 255), -1) # Construction barrier
            for barrier_x in range(400, 600, 15):
                cv2.line(frame, (barrier_x, 296), (barrier_x + 8, 304), (20, 20, 20), 2)
                
            # Zebra Crossings (no North)
            draw_zebra_crossing(frame, 400, 505, 600, 525, 'H') # South
            draw_zebra_crossing(frame, 605, 300, 625, 500, 'V') # East
            draw_zebra_crossing(frame, 375, 300, 395, 500, 'V') # West
            
            # Stop Lines (no North)
            cv2.line(frame, (500, 502), (600, 502), white_lane_color, 3) # South approach stop
            cv2.line(frame, (602, 300), (602, 400), white_lane_color, 3) # East approach stop
            cv2.line(frame, (398, 400), (398, 500), white_lane_color, 3) # West approach stop
            
            # Lane Dividers
            cv2.line(frame, (497, 525), (497, HEIGHT), yellow_lane_color, 1)
            cv2.line(frame, (503, 525), (503, HEIGHT), yellow_lane_color, 1)
            
            cv2.line(frame, (0, 397), (375, 397), yellow_lane_color, 1)
            cv2.line(frame, (0, 403), (375, 403), yellow_lane_color, 1)
            cv2.line(frame, (625, 397), (WIDTH, 397), yellow_lane_color, 1)
            cv2.line(frame, (625, 403), (WIDTH, 403), yellow_lane_color, 1)
            
            # Arrows (no North)
            draw_arrow(frame, (550, 580), 'up', color=arrow_color)
            draw_arrow(frame, (680, 350), 'left', color=arrow_color)
            draw_arrow(frame, (320, 450), 'right', color=arrow_color)
            
        elif preset == 3:
            # One-Way Grid: Vertical Northbound only, Horizontal Eastbound only
            cv2.rectangle(frame, (400, 0), (600, HEIGHT), road_color, -1)
            cv2.rectangle(frame, (0, 300), (WIDTH, 500), road_color, -1)
            
            # Curbs
            cv2.line(frame, (400, 0), (400, 300), curb_color, 2)
            cv2.line(frame, (600, 0), (600, 300), curb_color, 2)
            cv2.line(frame, (400, 500), (400, HEIGHT), curb_color, 2)
            cv2.line(frame, (600, 500), (600, HEIGHT), curb_color, 2)
            cv2.line(frame, (0, 300), (400, 300), curb_color, 2)
            cv2.line(frame, (0, 500), (400, 500), curb_color, 2)
            cv2.line(frame, (600, 300), (WIDTH, 300), curb_color, 2)
            cv2.line(frame, (600, 500), (WIDTH, 500), curb_color, 2)
            
            # Zebra crossings
            draw_zebra_crossing(frame, 400, 275, 600, 295, 'H') # North
            draw_zebra_crossing(frame, 400, 505, 600, 525, 'H') # South
            draw_zebra_crossing(frame, 605, 300, 625, 500, 'V') # East
            draw_zebra_crossing(frame, 375, 300, 395, 500, 'V') # West
            
            # Stop Lines (only South and West entry lanes)
            cv2.line(frame, (400, 502), (600, 502), white_lane_color, 3) # South stop (both lanes approach)
            cv2.line(frame, (398, 300), (398, 500), white_lane_color, 3) # West stop (both lanes approach)
            
            # Dashed Lane Dividers (no double yellow center dividers, since it is one-way flow)
            for divider_y in range(0, 275, 15):
                cv2.line(frame, (500, divider_y), (500, divider_y + 8), white_lane_color, 1)
            for divider_y in range(525, HEIGHT, 15):
                cv2.line(frame, (500, divider_y), (500, divider_y + 8), white_lane_color, 1)
                
            for divider_x in range(0, 375, 15):
                cv2.line(frame, (divider_x, 400), (divider_x + 8, 400), white_lane_color, 1)
            for divider_x in range(625, WIDTH, 15):
                cv2.line(frame, (divider_x, 400), (divider_x + 8, 400), white_lane_color, 1)
                
            # Arrows (pointing North on Vertical, East on Horizontal)
            draw_arrow(frame, (450, 580), 'up', color=arrow_color)
            draw_arrow(frame, (550, 580), 'up', color=arrow_color)
            draw_arrow(frame, (450, 220), 'up', color=arrow_color)
            draw_arrow(frame, (550, 220), 'up', color=arrow_color)
            
            draw_arrow(frame, (320, 350), 'right', color=arrow_color)
            draw_arrow(frame, (320, 450), 'right', color=arrow_color)
            draw_arrow(frame, (680, 350), 'right', color=arrow_color)
            draw_arrow(frame, (680, 450), 'right', color=arrow_color)
            
        else:
            # Preset 1: Standard 4-way intersection
            cv2.rectangle(frame, (400, 0), (600, HEIGHT), road_color, -1)
            cv2.rectangle(frame, (0, 300), (WIDTH, 500), road_color, -1)
            
            # Curbs
            cv2.line(frame, (400, 0), (400, 300), curb_color, 2)
            cv2.line(frame, (600, 0), (600, 300), curb_color, 2)
            cv2.line(frame, (400, 500), (400, HEIGHT), curb_color, 2)
            cv2.line(frame, (600, 500), (600, HEIGHT), curb_color, 2)
            cv2.line(frame, (0, 300), (400, 300), curb_color, 2)
            cv2.line(frame, (0, 500), (400, 500), curb_color, 2)
            cv2.line(frame, (600, 300), (WIDTH, 300), curb_color, 2)
            cv2.line(frame, (600, 500), (WIDTH, 500), curb_color, 2)
            
            # Zebra crossings
            draw_zebra_crossing(frame, 400, 275, 600, 295, 'H') # North
            draw_zebra_crossing(frame, 400, 505, 600, 525, 'H') # South
            draw_zebra_crossing(frame, 605, 300, 625, 500, 'V') # East
            draw_zebra_crossing(frame, 375, 300, 395, 500, 'V') # West
            
            # Stop Lines
            cv2.line(frame, (400, 298), (500, 298), white_lane_color, 3) # North approach
            cv2.line(frame, (500, 502), (600, 502), white_lane_color, 3) # South approach
            cv2.line(frame, (602, 300), (602, 400), white_lane_color, 3) # East approach
            cv2.line(frame, (398, 400), (398, 500), white_lane_color, 3) # West approach
            
            # Double yellow lines
            cv2.line(frame, (497, 0), (497, 275), yellow_lane_color, 1)
            cv2.line(frame, (503, 0), (503, 275), yellow_lane_color, 1)
            cv2.line(frame, (497, 525), (497, HEIGHT), yellow_lane_color, 1)
            cv2.line(frame, (503, 525), (503, HEIGHT), yellow_lane_color, 1)
            
            cv2.line(frame, (0, 397), (375, 397), yellow_lane_color, 1)
            cv2.line(frame, (0, 403), (375, 403), yellow_lane_color, 1)
            cv2.line(frame, (625, 397), (WIDTH, 397), yellow_lane_color, 1)
            cv2.line(frame, (625, 403), (WIDTH, 403), yellow_lane_color, 1)
            
            # Direction arrows
            draw_arrow(frame, (450, 220), 'down', color=arrow_color)
            draw_arrow(frame, (550, 580), 'up', color=arrow_color)
            draw_arrow(frame, (680, 350), 'left', color=arrow_color)
            draw_arrow(frame, (320, 450), 'right', color=arrow_color)

        # 2. SIGNAL STATE UPDATE
        was_override = controller.override_active
        controller.update(vehicles, pedestrians, is_night_mode)
        if controller.override_active and not was_override:
            emergency_overrides += 1

        # 3. PEDESTRIAN STATE UPDATE & SPAWN LOGIC
        if controller.phase == "PEDESTRIAN":
            if not pedestrians_spawned_for_phase:
                # Spawn pedestrians on active crosswalk boundaries
                active_cw = ["South", "East", "West"] if preset == 2 else ["North", "South", "East", "West"]
                for cw in active_cw:
                    num_ped = random.randint(1, 2)
                    for _ in range(num_ped):
                        direction = random.choice(["forward", "reverse"])
                        pedestrians.append(Pedestrian(cw, direction))
                pedestrians_spawned_for_phase = True
        else:
            pedestrians_spawned_for_phase = False

        # Update and remove finished pedestrians
        pedestrians = [p for p in pedestrians if not p.is_finished()]
        for p in pedestrians:
            p.update()

        # 4. SPAWN SCHEDULER
        spawn_timer -= 1
        if spawn_timer <= 0:
            if is_night_mode:
                spawn_timer = random.randint(60, 120)
            elif is_rush_hour:
                spawn_timer = random.randint(5, 12)
            else:
                spawn_timer = random.randint(15, 35)
                
            # Select active spawn directions and coordinates based on preset
            if preset == 1:
                direction = random.choice(["North", "South", "East", "West"])
                lane_val = 450.0 if direction in ("North", "West") else (550.0 if direction == "South" else 350.0)
            elif preset == 2:
                direction = random.choice(["South", "East", "West"])
                lane_val = 550.0 if direction == "South" else (350.0 if direction == "East" else 450.0)
            else: # Preset 3 (One-Way Grid)
                direction = random.choice(["South", "West"])
                lane_val = random.choice([450.0, 550.0]) if direction == "South" else random.choice([350.0, 450.0])
                
            if can_spawn(direction, lane_val, vehicles):
                has_emergency = any(v.is_emergency for v in vehicles)
                # 15% chance emergency
                is_emergency = (random.random() < 0.15) and not has_emergency
                
                is_violator = False
                if not is_emergency:
                    is_violator = random.random() < 0.03
                    
                vehicles.append(Vehicle(direction, is_emergency=is_emergency, is_violator=is_violator, lane_val=lane_val))

        # 5. REMOVE VEHICLES BEYOND WINDOW OR STUCK IN INTERSECTION/EXIT
        initial_count = len(vehicles)
        for v in vehicles:
            if not ((-90 <= v.x <= WIDTH + 90 and -90 <= v.y <= HEIGHT + 90) and not ((v.state in ("INTERSECTION", "EXITED")) and v.wait_time > 180)):
                total_wait_time_sum += v.total_wait_time
        vehicles = [
            v for v in vehicles
            if (-90 <= v.x <= WIDTH + 90 and -90 <= v.y <= HEIGHT + 90) and not ((v.state in ("INTERSECTION", "EXITED")) and v.wait_time > 180)
        ]
        served_count += (initial_count - len(vehicles))

        # 6. MOVE VEHICLES
        for v in vehicles:
            v.move(vehicles, controller.signals, pedestrians, is_night_mode)
            
        frame_count += 1

    # 7. RENDER TRANSPARENT HEADLIGHT CONES
    light_overlay = frame.copy()
    for v in vehicles:
        v.draw_light_cone(light_overlay)
    # Beams stand out much more intensely during dark night hours
    light_alpha = 0.52 - 0.34 * ambient_factor
    cv2.addWeighted(light_overlay, light_alpha, frame, 1.0 - light_alpha, 0, frame)

    # Draw pedestrians
    for p in pedestrians:
        p.draw(frame, ambient_factor)

    # Draw vehicles
    for v in vehicles:
        v.draw(frame, frame_count)

    # Draw active traffic lights
    controller.draw(frame, is_night_mode, frame_count, ambient_factor)

    # 8. HUD DASHBOARD Rendering (Slightly larger window to show more info)
    hud_bg = frame.copy()
    cv2.rectangle(hud_bg, (20, 20), (340, 440), (15, 15, 18), -1) # HUD Body
    cv2.addWeighted(hud_bg, 0.76, frame, 0.24, 0, frame)
    cv2.rectangle(frame, (20, 20), (340, 440), (80, 80, 80), 1) # HUD Border
    
    # Title
    cv2.putText(frame, "AI TRAFFIC JUNCTION SYSTEM", (32, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(frame, (32, 55), (328, 55), (60, 60, 65), 1)

    # Clock & Traffic State
    ampm = "AM" if hour < 12 else "PM"
    display_hour = hour % 12
    if display_hour == 0:
        display_hour = 12
    time_str = f"TIME: {display_hour:02d}:{minute:02d} {ampm}"
    cv2.putText(frame, time_str, (32, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
    
    if is_night_mode:
        state_str = "NIGHT TIME"
        state_color = (180, 180, 250)
    elif is_rush_hour:
        state_str = "RUSH HOUR (HIGH DENSITY)"
        state_color = (50, 50, 255)
    else:
        state_str = "NORMAL TRAFFIC"
        state_color = (0, 255, 0)
    cv2.putText(frame, state_str, (175, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.40, state_color, 1, cv2.LINE_AA)
    
    preset_str = f"PRESET: {preset} ({'Standard 4-Way' if preset == 1 else 'T-Junction' if preset == 2 else 'One-Way Grid'})"
    cv2.putText(frame, preset_str, (32, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1, cv2.LINE_AA)
    
    speed_str = f"SPEED: {time_multiplier}x (Press F to FF)"
    speed_color = (0, 255, 0) if time_multiplier == 1 else (0, 165, 255)
    cv2.putText(frame, speed_str, (32, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.40, speed_color, 1, cv2.LINE_AA)
    
    cv2.line(frame, (32, 125), (328, 125), (60, 60, 65), 1)

    # Traffic Signals Info
    cv2.putText(frame, "SIGNAL STATE", (32, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    
    y_offset = 168
    active_roads = controller.get_order()
    for road in ["North", "South", "East", "West"]:
        if road not in active_roads:
            continue
        signal = controller.signals[road]
        # Text
        cv2.putText(frame, f"{road}:", (32, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        
        # Glow color dot
        signal_color = (0, 0, 255) if signal == "RED" else ((0, 220, 220) if signal == "YELLOW" else (0, 255, 0))
        cv2.circle(frame, (105, y_offset - 4), 5, signal_color, -1)
        cv2.putText(frame, signal, (120, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, signal_color, 1, cv2.LINE_AA)
        
        # Draw queue sizes visual bars
        q_size = sum(1 for v in vehicles if v.spawn_direction == road and v.state == "APPROACHING")
        cv2.putText(frame, f"Q: {q_size}", (200, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
        
        # Visual mini progress bar for queue size
        bar_len = min(60, q_size * 10)
        if bar_len > 0:
            cv2.rectangle(frame, (245, y_offset - 8), (245 + bar_len, y_offset - 2), (0, 100, 250), -1)
            
        y_offset += 22

    # Draw divider line dynamically based on number of active signals in the HUD
    cv2.line(frame, (32, y_offset - 5), (328, y_offset - 5), (60, 60, 65), 1)

    # Phase Info
    phase_label = f"Phase: {controller.phase}"
    phase_color = (0, 255, 0) if controller.phase == "GREEN" else ((0, 220, 220) if controller.phase in ("YELLOW", "FLASHING_YELLOW") else (0, 0, 255))
    cv2.putText(frame, phase_label, (32, y_offset + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, phase_color, 1, cv2.LINE_AA)
    
    timer_txt = f"Timer: {controller.timer} f"
    cv2.putText(frame, timer_txt, (200, y_offset + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
    
    # Override Info
    override_txt = f"Emergency Override: {'ACTIVE' if controller.override_active else 'OFF'}"
    override_color = (0, 0, 255) if controller.override_active else (160, 160, 160)
    cv2.putText(frame, override_txt, (32, y_offset + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, override_color, 1, cv2.LINE_AA)

    cv2.line(frame, (32, y_offset + 42), (328, y_offset + 42), (60, 60, 65), 1)

    # Statistics Info
    cv2.putText(frame, "STATISTICS", (32, y_offset + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Served: {served_count} | Emerg: {emergency_overrides}", (32, y_offset + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
    
    active_count = len(vehicles)
    active_ped_count = len(pedestrians)
    cv2.putText(frame, f"Active Cars: {active_count} | Peds: {active_ped_count}", (32, y_offset + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)

    avg_wait = (total_wait_time_sum / served_count) / 30.0 if served_count > 0 else 0.0
    cv2.putText(frame, f"Avg Wait Time: {avg_wait:.1f}s", (32, y_offset + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)

    # 9. TRAFFIC CHALLAN LOG HUD Rendering
    challan_hud_bg = frame.copy()
    cv2.rectangle(challan_hud_bg, (650, 20), (980, 280), (15, 15, 18), -1) # HUD Body
    cv2.addWeighted(challan_hud_bg, 0.76, frame, 0.24, 0, frame)
    cv2.rectangle(frame, (650, 20), (980, 280), (80, 80, 80), 1) # HUD Border
    
    # Title
    cv2.putText(frame, "TRAFFIC CHALLAN LOG", (662, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(frame, (662, 55), (968, 55), (60, 60, 65), 1)
    
    # Table Headers
    cv2.putText(frame, "VEHICLE RC", (662, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(frame, "VIOLATION", (785, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(frame, "FINE", (920, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.line(frame, (662, 85), (968, 85), (45, 45, 50), 1)
    
    # Draw list of recent challans (newest at the top)
    cy_offset = 105
    for ch in reversed(issued_challans):
        is_newest = (ch == issued_challans[-1])
        text_color = (100, 100, 255) if is_newest else (220, 220, 220) # BGR
        
        cv2.putText(frame, ch["rc"], (662, cy_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.40, text_color, 1, cv2.LINE_AA)
        cv2.putText(frame, ch["type"], (785, cy_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.40, text_color, 1, cv2.LINE_AA)
        cv2.putText(frame, ch["fine"], (920, cy_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.40, text_color, 1, cv2.LINE_AA)
        
        cy_offset += 32

    # 10. DISPLAY WINDOW & TIMING
    cv2.imshow("AI Traffic Junction", frame)
    frame_count += 1

    # Loop delay & keyboard controls
    key = cv2.waitKey(22) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('1'):
        preset = 1
        vehicles = []
        pedestrians = []
        controller = TrafficLightController(switch_frames=220, yellow_frames=45, all_red_frames=50)
    elif key == ord('2'):
        preset = 2
        vehicles = []
        pedestrians = []
        controller = TrafficLightController(switch_frames=220, yellow_frames=45, all_red_frames=50)
    elif key == ord('3'):
        preset = 3
        vehicles = []
        pedestrians = []
        controller = TrafficLightController(switch_frames=220, yellow_frames=45, all_red_frames=50)
    elif key in (ord('p'), ord('P')):
        controller.pedestrian_requested = True
    elif key in (ord('f'), ord('F')):
        time_multiplier = 4 if time_multiplier == 1 else 1

cv2.destroyAllWindows()
