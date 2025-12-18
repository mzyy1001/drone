from constraint import Constraint
from action import Action

class LoggingOnlyConstraint(Constraint):
    def apply(self, drone: "Drone", action: Action):
        print(f"[NoOp] allow {action.type} {action.params}")
        return action, []