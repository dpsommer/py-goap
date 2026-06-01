import pytest

from goap.action import Action
from goap.planner import Plan, exponential_cost_weighting


@pytest.mark.parametrize(
    "plans,expected",
    [
        (
            [Plan(Action(10)), Plan(Action(20)), Plan(Action(30)), Plan(Action(100))],
            [1000, 125, 37, 1],
        ),
    ],
)
def test_weight_function(plans, expected):
    import random

    weights = exponential_cost_weighting(plans)
    plans = random.choices(plans, weights, k=10)
    print([p.cost for p in plans])
    assert weights == expected
    assert 0
