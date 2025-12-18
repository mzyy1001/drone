import time
import airsim
from constraint import ConstraintSet, Constraint
from action import Action
from constraints.DepthAvoidanceConstraint import DepthAvoidanceConstraint
import math
class Drone:
    def __init__(
        self,
        vehicle_name: str = "Drone1",
        constraints: ConstraintSet | None = None,
    ):
        self.vehicle_name = vehicle_name
        self.constraints = constraints or ConstraintSet()
        self.client = airsim.MultirotorClient()

    # --- lifecycle ---
    def connect(self):
        self.client.confirmConnection()
        return self

    def acquire(self):
        self.client.enableApiControl(True, self.vehicle_name)
        self.client.armDisarm(True, self.vehicle_name)
        return self

    def release(self):
        self.client.armDisarm(False, self.vehicle_name)
        self.client.enableApiControl(False, self.vehicle_name)
        return self

    # --- state ---
    def position(self):
        st = self.client.getMultirotorState(vehicle_name=self.vehicle_name)
        return st.kinematics_estimated.position  # x_val, y_val, z_val

    # --- core executor ---
    def execute(self, action: Action, verbose: bool = True):
        # 1) apply constraints
        action2, notes = self.constraints.apply_all(self, action)
        if verbose and notes:
            for n in notes:
                print(n)

        # 2) dispatch
        t = action2.type
        p = action2.params

        if t == "TAKEOFF":
            self.client.takeoffAsync(vehicle_name=self.vehicle_name).join()
            self.client.moveToZAsync(-5, 1, vehicle_name=self.vehicle_name).join()


        elif t == "LAND":
            self.client.landAsync(vehicle_name=self.vehicle_name).join()

        elif t == "HOVER":
            self.client.hoverAsync(vehicle_name=self.vehicle_name).join()

        elif t == "SLEEP":
            time.sleep(float(p.get("seconds", 1.0)))

        elif t == "ROTATE_YAW":
            delta = float(p["yaw_deg"])  
            st = self.client.getMultirotorState(vehicle_name=self.vehicle_name)
            cur_yaw = airsim.to_eularian_angles(st.kinematics_estimated.orientation)[2]  # rad
            cur_deg = math.degrees(cur_yaw)

            target = cur_deg + delta
            while target > 180: target -= 360
            while target < -180: target += 360

            self.client.rotateToYawAsync(target, margin=2.0, vehicle_name=self.vehicle_name).join()
        elif t == "MOVE_TO":
            x = float(p["x"]); y = float(p["y"]); z = float(p["z"])
            v = float(p.get("speed", 2.0))
            self.client.moveToPositionAsync(x, y, z, v, vehicle_name=self.vehicle_name).join()

        elif t == "MOVE_REL":
            dx_b = float(p.get("dx", 0))   # body forward
            dy_b = float(p.get("dy", 0))   # body right
            dz   = float(p.get("dz", 0))   # NED down
            v    = float(p.get("speed", 2.0))

            st = self.client.getMultirotorState(vehicle_name=self.vehicle_name)
            yaw = airsim.to_eularian_angles(st.kinematics_estimated.orientation)[2]  # rad

            # body -> world (NED)
            dx_w =  math.cos(yaw) * dx_b - math.sin(yaw) * dy_b
            dy_w =  math.sin(yaw) * dx_b + math.cos(yaw) * dy_b

            pos = self.position()
            self.client.moveToPositionAsync(
                pos.x_val + dx_w,
                pos.y_val + dy_w,
                pos.z_val + dz,
                v,
                vehicle_name=self.vehicle_name
            ).join()

        else:
            raise ValueError(f"Unknown action type: {t}")

        return action2  

    def execute_plan(self, plan: list[Action], verbose: bool = True):
        for i, a in enumerate(plan):
            if verbose:
                print(f"\n== Step {i+1}/{len(plan)}: {a.type} {a.params}")
            self.execute(a, verbose=verbose)


