from abc import ABC, abstractmethod
from typing import List, Tuple
from action import Action
class Constraint(ABC):
    """约束基类：可以验证/改写动作。"""

    @abstractmethod
    def apply(self, drone: "Drone", action: Action) -> Tuple[Action, List[str]]:
        """
        返回 (可能被改写后的 action, notes)
        notes: 记录约束做了什么，便于 demo 展示/可解释
        """
        raise NotImplementedError


class ConstraintSet:
    def __init__(self, constraints: List[Constraint] | None = None):
        self.constraints = constraints or []

    def add(self, c: Constraint) -> None:
        self.constraints.append(c)

    def apply_all(self, drone: "Drone", action: Action) -> Tuple[Action, List[str]]:
        notes: List[str] = []
        a = action
        for c in self.constraints:
            a, n = c.apply(drone, a)
            notes.extend(n)
        return a, notes
