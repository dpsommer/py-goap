from typing import Any, Dict

from .action import Action
from .planner import Plan, Planner


class Agent:

    def __init__(self, planner: Planner):
        self._planner = planner
        self._plan: Plan | None = None
        self._action: Action | None = None

    def get_state(self) -> Dict[str, Any]:
        # TODO
        return {}

    def _update(self, dt: float):
        if self._plan is None:
            self._planner.get_plan(self)
        # TODO: when do we check whether we should change plans?
