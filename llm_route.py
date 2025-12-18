# llm_route.py
import os, json, base64, time, math
from typing import Any, Dict, Tuple, Optional
import numpy as np
import airsim
from openai import OpenAI
from action import Action


SYSTEM_PROMPT = """You are a general UAV command-to-action translator running in a 5-second control loop.

Goal:
- Translate a rough human command into the NEXT single high-level action for the drone.
- Maintain a task stage (finite-state style) across cycles.
- Be general: the user may ask to navigate, hover at a location, or land near/at a described place (road, tree, roof, etc.).
- Noted you can land at every place!


You will be given:
- Human command (constant across the episode)
- Current drone state
- Current stage and brief history
- Optionally: RGB scene images (e.g., front/down)

You MUST output ONLY one JSON object with this schema:
{
  "stage": "<one of: INIT, TAKEOFF, NAVIGATE, SEARCH_LZ, ALIGN, DESCEND, LAND, HOVER_DONE, ABORT>",
  "done": true/false,
  "action": "TAKEOFF|LAND|HOVER|MOVE_REL|ROTATE_YAW",

  // if MOVE_REL: include dx,dy,dz,speed
  // - speed in [0.5, 2.0]
  // - dx,dy,dz in meters, relative NED (X forward, Y right, Z down)
  // if ROTATE_YAW: include yaw_deg (relative, +clockwise/right)

  "why": "short reason"
}

Coordinate system (AirSim / NED):
- X forward
- Y right
- Z down (negative Z means going up)

Hard rules:
1) Output exactly ONE action each cycle.
2) Action must be feasible within ONE decision cycle (5 seconds):
   - For MOVE_REL, let d = sqrt(dx^2 + dy^2 + dz^2).
     Must satisfy: 0.0 <= d <= speed * 5.0.
     If moving (d>0.5), prefer 5.0 <= d <= 10.0.
3) Maintain stage consistency: only change to a plausible next stage.
4) Use LAND only when you are in stage LAND. Otherwise use MOVE_REL / ROTATE_YAW / HOVER to progress.
5) If uncertain, use HOVER or a small ROTATE_YAW scan rather than oscillating.

Stage guidelines (general):
- INIT: decide whether to TAKEOFF or start NAVIGATE.
- TAKEOFF: take off, then go NAVIGATE.
- NAVIGATE: move generally toward the described destination; can use yaw scans.
  If the user wants to HOVER at destination, finish with HOVER_DONE once you believe you're there.
  If the user wants to LAND, transition to SEARCH_LZ when close.
- SEARCH_LZ: look for an appropriate landing area near the intended destination, typically by scanning (yaw) and small moves.
- ALIGN: refine position over the intended landing area (small dx/dy), then go DESCEND.
- DESCEND: go down gently (dz positive) while maintaining stability; if not ready, go back to ALIGN/SEARCH_LZ.
- LAND: output LAND.
- HOVER_DONE: output HOVER and done=true.
- ABORT: output HOVER and done=true.

Output ONLY JSON. No markdown. No extra text.
"""


def _encode_image_data_url(
    rgb: np.ndarray,
    mode: str = "jpeg",
    max_side: int = 512,
    jpeg_quality: int = 80
) -> str:
    import cv2
    h, w = rgb.shape[:2]
    scale = max(h, w) / float(max_side)
    if scale > 1.0:
        new_w, new_h = int(w / scale), int(h / scale)
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if mode == "png":
        ok, buf = cv2.imencode(".png", bgr)
        if not ok:
            raise RuntimeError("Failed to encode PNG")
        b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
        return f"data:image/png;base64,{b64}"

    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError("Failed to encode JPEG")
    b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def _save_rgb(rgb: np.ndarray, path: str) -> None:
    import cv2
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, bgr)

def _get_rgb(drone, camera_name: str) -> np.ndarray:
    client = drone.client
    vn = drone.vehicle_name
    responses = client.simGetImages([
        airsim.ImageRequest(camera_name, airsim.ImageType.Scene, pixels_as_float=False, compress=False),
    ], vehicle_name=vn)

    if len(responses) != 1:
        raise RuntimeError(f"Expected 1 image response, got {len(responses)}")

    rgb_resp = responses[0]
    rgb1d = np.frombuffer(rgb_resp.image_data_uint8, dtype=np.uint8)
    rgb = rgb1d.reshape(rgb_resp.height, rgb_resp.width, 3)
    return rgb



def _depth_sectors(depth_m: np.ndarray, roi_y, roi_x, clip_max_m: float = 100.0) -> Dict[str, float]:
    depth = np.clip(depth_m.copy(), 0.0, clip_max_m)
    H, W = depth.shape
    y0, y1 = int(H * roi_y[0]), int(H * roi_y[1])
    x0, x1 = int(W * roi_x[0]), int(W * roi_x[1])
    patch = depth[y0:y1, x0:x1]
    cols = np.array_split(patch, 3, axis=1)

    def safe_nanmin(a: np.ndarray) -> float:
        finite = np.isfinite(a)
        if not np.any(finite):
            return float("inf")
        return float(np.nanmin(a))

    return {"left": safe_nanmin(cols[0]), "center": safe_nanmin(cols[1]), "right": safe_nanmin(cols[2])}


def _drone_pose(drone) -> Tuple[Tuple[float, float, float], float]:
    st = drone.client.getMultirotorState(vehicle_name=drone.vehicle_name)
    pos = st.kinematics_estimated.position
    yaw = airsim.to_eularian_angles(st.kinematics_estimated.orientation)[2]
    return (pos.x_val, pos.y_val, pos.z_val), float(np.degrees(yaw))


def _sanitize_move_rel(dx: float, dy: float, dz: float, speed: float, cycle_sec: float) -> Tuple[float, float, float, float]:
    """
    Enforce:
      speed in [0.5, 2.0]
      distance d <= speed * cycle_sec
      if moving (d>0.5): clamp d into [5, 10] (but also <= speed*cycle_sec)
    """
    speed = max(0.5, min(float(speed), 2.0))
    dx, dy, dz = float(dx), float(dy), float(dz)

    d = math.sqrt(dx*dx + dy*dy + dz*dz)

    # If basically zero, keep it zero
    if d <= 0.5:
        return 0.0, 0.0, 0.0, speed

    # feasibility limit in this cycle
    max_d = speed * float(cycle_sec)

    # if max feasible distance is < 5m (shouldn't happen with speed>=1.0), fall back to max_d
    min_d = 5.0
    if max_d < min_d:
        target_d = max_d
    else:
        target_d = max(min_d, min(d, 10.0))
        target_d = min(target_d, max_d)

    if target_d <= 0.5:
        return 0.0, 0.0, 0.0, speed

    scale = target_d / d
    return dx * scale, dy * scale, dz * scale, speed


def _action_from_gpt_json(obj: Dict[str, Any], cycle_sec: float) -> Action:
    act = obj.get("action")
    if act == "TAKEOFF":
        return Action("TAKEOFF")
    if act == "LAND":
        return Action("LAND")
    if act == "HOVER":
        return Action("HOVER")
    if act == "ROTATE_YAW":
        yaw_deg = float(obj.get("yaw_deg", 0.0))
        yaw_deg = max(-90.0, min(yaw_deg, 90.0))
        return Action("ROTATE_YAW", {"yaw_deg": yaw_deg})
    if act == "MOVE_REL":
        dx, dy, dz = float(obj.get("dx", 0.0)), float(obj.get("dy", 0.0)), float(obj.get("dz", 0.0))
        speed = float(obj.get("speed", 1.5))
        dx, dy, dz, speed = _sanitize_move_rel(dx, dy, dz, speed, cycle_sec)
        return Action("MOVE_REL", {"dx": dx, "dy": dy, "dz": dz, "speed": speed})
    return Action("HOVER")


class LLMRoute:
    def __init__(
        self,
        model: Optional[str] = None,
        cycle_sec: float = 5.0,

        # camera names from AirSim settings.json
        front_camera: str = "front",
        down_camera: str = "down",

        send_image: bool = True,
        image_mode: str = "jpeg",
        image_max_side: int = 512,
        jpeg_quality: int = 80,
    ):
        self.client = OpenAI()
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        self.cycle_sec = float(cycle_sec)

        self.front_camera = front_camera
        self.down_camera = down_camera

        self.send_image = send_image
        self.image_mode = image_mode
        self.image_max_side = image_max_side
        self.jpeg_quality = jpeg_quality

        self.stage = "INIT"
        self.history = []
        self.log_path = "llm_logs.jsonl"

    def reset_task(self):
        self.stage = "INIT"
        self.history = []

    def _select_camera_and_roi(self, stage: str) -> Tuple[str, Tuple[float, float], Tuple[float, float]]:
        """
        Use front camera for navigation; down camera for landing alignment/descent.
        ROI differs:
          - front: wide ROI ahead
        """
        if stage in ("SEARCH_LZ", "ALIGN", "DESCEND", "LAND"):
            return self.down_camera, (0.40, 0.60), (0.35, 0.65)  # down: center-ish
        return self.front_camera, (0.35, 0.65), (0.20, 0.80)     # front: wider

    def decide_next_action(self, drone, user_command: str) -> Action:
        pos_xyz, yaw_deg = _drone_pose(drone)
        cam_primary, _, _ = self._select_camera_and_roi(self.stage)  # ROI 不再需要
        rgb_front = _get_rgb(drone, self.front_camera)
        rgb_down  = _get_rgb(drone, self.down_camera)
        ts = int(time.time() * 1000)
        img_dir = "llm_frames"
        front_path = os.path.join(img_dir, f"image_{ts}_front.jpg")
        down_path  = os.path.join(img_dir, f"{ts}_down.jpg")
        _save_rgb(rgb_front, front_path)
        _save_rgb(rgb_down,  down_path)
        user_text = f"""Human command:
{user_command}

Current stage:
{self.stage}

Active camera:
{cam_primary}

Recent history (last 5):
{json.dumps(self.history[-5:], ensure_ascii=False)}

Drone state:
- Position: x={pos_xyz[0]:.2f}, y={pos_xyz[1]:.2f}, z={pos_xyz[2]:.2f}
- Yaw (deg): {yaw_deg:.1f}


Decision cycle: {self.cycle_sec}s
Return the NEXT action JSON object.
"""

        content = [{"type": "input_text", "text": user_text}]
        if self.send_image:
            img_front = _encode_image_data_url(rgb_front, mode=self.image_mode, max_side=self.image_max_side, jpeg_quality=self.jpeg_quality)
            img_down  = _encode_image_data_url(rgb_down,  mode=self.image_mode, max_side=self.image_max_side, jpeg_quality=self.jpeg_quality)

            content.extend([
                {"type": "input_text", "text": "Camera FRONT:"},
                {"type": "input_image", "image_url": img_front},
                # {"type": "input_text", "text": "Camera DOWN:"},
                # {"type": "input_image", "image_url": img_down},
            ])
        resp = self.client.responses.create(
            model=self.model,
            instructions=SYSTEM_PROMPT,
            input=[{"role": "user", "content": content}],
            text={"format": {"type": "json_object"}},
            temperature=0.2,
            max_output_tokens=250,
        )

        raw = resp.output_text
        
        obj = json.loads(raw)
        print("[LLM PARSED]", obj.get("why", ""), obj.get("action"), obj.get("params", {}))
        new_stage = obj.get("stage", self.stage)
        done = bool(obj.get("done", False))

        act = _action_from_gpt_json(obj, cycle_sec=self.cycle_sec)

        self.history.append({
            "stage_in": self.stage,
            "stage_out": new_stage,
            "done": done,
            "camera": cam_primary,
            "action": obj.get("action"),
            "params": {k: obj.get(k) for k in ("dx", "dy", "dz", "speed", "yaw_deg") if k in obj},
            "pos": [pos_xyz[0], pos_xyz[1], pos_xyz[2]],
            "why": obj.get("why", ""),
        })
        self.stage = new_stage

        log_entry = {
            "ts": time.time(),
            "user_command": user_command,
            "stage_out": self.stage,
            "pos_xyz": list(pos_xyz),
            "yaw_deg": yaw_deg,
            "camera": cam_primary,
            "cycle_sec": self.cycle_sec,
            "send_image": self.send_image,
            "image_mode": self.image_mode if self.send_image else None,
            "llm_raw": raw,
            "llm_obj": obj,
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

        return act
