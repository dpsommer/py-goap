import abc
from typing import Dict


class Action(metaclass=abc.ABCMeta):

    def __init__(self, cost: float):
        self._cost = cost

    @property
    def cost(self) -> float:
        return self._cost

    @abc.abstractmethod
    def get_preconditions(self) -> Dict[str, bool]:
        pass

    @abc.abstractmethod
    def get_effects(self) -> Dict[str, bool]:
        pass

    @abc.abstractmethod
    def update(self, dt: float) -> bool:
        pass
