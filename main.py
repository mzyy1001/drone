# run_llm_loop.py
import os
import time

from drone import Drone
from llm_route import LLMRoute
from constraints.DepthAvoidanceConstraint import DepthAvoidanceConstraint
from constraints.LoggingOnlyConstraint import LoggingOnlyConstraint
from constraint import ConstraintSet

def main():
    cycle = float(os.getenv("CYCLE_SEC", "5.0"))
    cycle = 5.0
    

    # 1️⃣ 初始化 Drone
    

    constraints = ConstraintSet([
        LoggingOnlyConstraint(),
        DepthAvoidanceConstraint(
            camera_name="0",
            min_clearance_m=2.0,
            dz_step_m=5.0,
        ),
    ])

    drone = Drone(vehicle_name="Drone1", constraints=constraints).connect().acquire()

    print("Drone connected and acquired.")

    route = LLMRoute(cycle_sec=cycle)

    user_command = input("Please enter a strong command (e.g., land on the square platform in front):").strip()
    if not user_command:
        user_command = "Take off and hover."
    route.reset_task()


    print("LLM loop started. Ctrl+C to stop.")
    try:
        while True:
            t0 = time.time()

            act = route.decide_next_action(drone, user_command=user_command)
            print("[LLM RAW]", act)

            drone.execute(act)

            dt = time.time() - t0
            time.sleep(max(0.0, cycle - dt))

    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        drone.release()

if __name__ == "__main__":
    main()