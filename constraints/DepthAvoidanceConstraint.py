from constraint import Constraint
import numpy as np
from action import Action
import airsim

def get_depth_m(client: airsim.MultirotorClient,
                camera_name: str = "0",
                vehicle_name: str = "Drone1") -> np.ndarray:
    """
    返回 depth planar 图 (H, W)，单位: 米
    """
    resp = client.simGetImages([
        airsim.ImageRequest(camera_name, airsim.ImageType.DepthPlanar, True)
    ], vehicle_name=vehicle_name)[0]

    depth = np.array(resp.image_data_float, dtype=np.float32)
    depth = depth.reshape(resp.height, resp.width)
    depth[~np.isfinite(depth)] = np.nan
    return depth


class DepthAvoidanceConstraint(Constraint):

    def __init__(self,
                 camera_name: str = "0",
                 min_clearance_m: float = 2.0,
                 dz_step_m: float = 1.5,
                 prefer_up: bool = True,
                 roi: tuple[float, float, float, float] = (0.35, 0.65, 0.35, 0.65)):
        """
        roi: (y0, y1, x0, x1) as fractions of image height/width
        """
        self.camera_name = camera_name
        self.min_clearance_m = float(min_clearance_m)
        self.dz_step_m = float(dz_step_m)
        self.prefer_up = bool(prefer_up)
        self.roi = roi

    def apply(self, drone: "Drone", action: Action):
        notes = []

        if action.type != "MOVE_REL":
            return action, notes

        depth = get_depth_m(drone.client, self.camera_name, drone.vehicle_name)
        H, W = depth.shape

        y0f, y1f, x0f, x1f = self.roi
        y0, y1 = int(H * y0f), int(H * y1f)
        x0, x1 = int(W * x0f), int(W * x1f)
        patch = depth[y0:y1, x0:x1]

        dmin = float(np.nanmin(patch)) if np.any(np.isfinite(patch)) else float("inf")

        if dmin < self.min_clearance_m:
            dz = -self.dz_step_m if self.prefer_up else +self.dz_step_m

            new_action = Action(
                type="MOVE_REL",
                params={
                    "dx": 0.0,
                    "dy": 0.0,
                    "dz": dz,
                    "speed": action.params.get("speed", 2.0)
                },
                meta=action.meta
            )

            notes.append(
                f"[DepthAvoidance] dmin={dmin:.2f}m < {self.min_clearance_m:.2f}m, "
                f"override MOVE_REL -> vertical dz={dz:.2f}m"
            )
            return new_action, notes

        return action, notes
