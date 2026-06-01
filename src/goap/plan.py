import functools
from typing import Self

from .action import Action


class Plan:

    def __init__(self, *actions: Action):
        self.cost = functools.reduce(lambda x, a: x + a.cost, actions, 0)
        self._actions = list(actions)

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> Action:
        try:
            return self._actions.pop()
        except IndexError:
            raise StopIteration
