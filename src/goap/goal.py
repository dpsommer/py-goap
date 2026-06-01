import abc
from typing import Any, Dict


class Goal(metaclass=abc.ABCMeta):

    def priority(self) -> int:
        return 1

    def valid(self) -> bool:
        return True

    @abc.abstractmethod
    def desired_state(self) -> Dict[str, Any]:
        pass
