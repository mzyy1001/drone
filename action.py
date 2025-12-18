from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, Optional, Literal

ActionType = Literal[
    "TAKEOFF", "LAND", "HOVER",
    "MOVE_REL",
    "MOVE_TO", 
    "ROTATE_YAW",
    "SLEEP"
]

@dataclass
class Action:
    type: ActionType
    params: Dict[str, Any] = None
    meta: Dict[str, Any] = None

    def __post_init__(self):
        if self.params is None:
            self.params = {}
        if self.meta is None:
            self.meta = {}
