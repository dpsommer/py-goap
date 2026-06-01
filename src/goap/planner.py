import abc
import collections
import itertools
import random
from typing import Any, Callable, Dict, List, Type

from .action import Action
from .agent import Agent
from .astar import Node, astar
from .goal import Goal
from .graph import Graph, NxGraph
from .plan import Plan


def exponential_cost_weighting(plans: list[Plan]) -> list[float]:
    scale = 0
    weights = []

    for plan in plans:
        ex = plan.cost**3
        scale = max(scale, ex)
        weights.append(1 / ex)

    return [int(w * scale) for w in weights]


WeightFunction = Callable[[list[Plan]], list[float]]


# XXX: having goals as an attribute of the planner rather than the agent
#      may be limiting; but if we want to have graph representations, we'll
#      need to construct one for each set of agent goals/actions regardless
#
#      this is the benefit of the implicit approach - the ability to plan for
#      any goal at the cost of pathfinding performance
class Planner(metaclass=abc.ABCMeta):

    def __init__(
        self,
        actions: List[Action] | None = None,
        goals: List[Goal] | None = None,
        graph_cls: Type[Graph] = NxGraph,
    ):
        # TODO: create state graph
        # there should be an abstraction layer here so that the graph
        # implementation can be swapped easily without affecting the
        # planner logic
        #
        # graph representation
        #
        # actions and goals are vertices
        # edges are postconditions/preconditions?
        #
        # e.g. given a set of actions
        # move_in_range => player_visible,
        #
        #
        # the approach taken in the godot impl is to create a tree rooted at
        # the goal state. then, each step recursively walks the set of
        # available actions and determines whether the effects of that action
        # result in the goal state being met
        #
        # there are a few problems with this:
        #   * the state comparison uses strict equivalence by comparing
        #     dictionary elements in the agent/world blackboard to the goal
        #   * the algorithm slows as the number of actions increases
        #   * the algorithm is run each time we need to look for a new plan
        #   * it requires a slow post-processing step to determine the plan
        #     with the lowest cost
        #
        # instead, it would be faster to construct a graph of goals and actions
        # once, then run a path-finding algorithm sourced from the current
        # action/state each time we need to select a new plan
        #
        # each edge in the graph is created between an action and any other
        # action or goal for which its effects resolve at least one precondition
        # or goal fluent
        self._actions = actions or []
        self._goals = goals or []
        self._graph = self._create_graph(graph_cls)

    def _create_graph(self, cls: Type[Graph]) -> Graph:
        edges = []
        counter = itertools.count()
        #
        # nodes represent states
        # edges represent actions
        # all preconditions must be true
        #
        # * add nodes representing each goal state
        # * for each action, represent any possible states as nodes
        # * define all edges for the action based on preconditions
        #   and effects
        #

        # example:
        #
        # goals (priority):
        #
        #   * (5) calm_down:    {is_frightened: false}
        #   * (3) keep_fed:     {is_hungry: false}
        #   * (2) has_firepit:  {has_firepit: true}
        #   * (1) stock_wood:   {is_stock_empty: false}
        #   * (0) relax:        {is_relaxing: true}     <- maybe unnecessary? could just return an empty action
        #
        # actions:
        #
        #   * build_firepit:            {has_wood: true, has_firepit: false}                            -> {has_firepit: true}
        #   * calm_down:                {is_frightened: true, protected: true}                          -> {is_frightened: false}
        #   * chop_tree:                {is_tree_nearby: true, has_wood: false}                         -> {has_wood: true}
        #   * search_for_tree:          {is_tree_nearby: false, has_wood: false}                        -> {is_tree_nearby: true}
        #   * collect_wood_from_stock:  {is_stock_empty: false, has_wood: false}                        -> {has_wood: true, is_stock_empty: true}
        #   * store_wood_in_stock:      {is_stock_empty: true, has_wood: true}                          -> {has_wood: false, is_stock_empty: false}
        #   * take_shelter:             {is_frightened: true, is_cover_nearby: true, protected: false}  -> {protected: true}
        #   * search_for_cover:         {is_frightened: true, is_cover_nearby: false, protected: false} -> {is_cover_nearby: true}
        #   * eat:                      {is_food_nearby: true, is_hungry: true}                         -> {is_hungry: false}
        #   * search_for_food:          {is_hungry: true, is_food_nearby: false}                        -> {is_food_nearby: true}
        #   * relax:                    {}                                                              -> {is_relaxing: true}
        #
        # graph:
        #
        #   {is_frightened: false}     {is_frightened: true, protected: true}      {is_frightened: true, is_cover_nearby: true, protected: false}
        #   calm_down               <- calm_down                                <- take_shelter <- search_for_cover
        #                           <- smoke_cigarette {is_frightened: true, has_cigarette: }
        #
        #   keep_fed <- eat <- search_for_food
        #   has_firepit <- build_firepit <- collect_wood_from_stock <- store_wood_in_stock
        #                                <- chop_tree <- search_for_tree
        #   stock_wood <- store_wood_in_stock <- chop_tree <- search_for_tree
        #   relax <- relax
        #
        # for each goal, store the goal state as a node
        # for each action, determine which action effects would result in a goal being met
        #   the union of the action preconditions and effects must meet the goal state, that is the difference of goal - act must be empty
        # ^ this step applies to all states, not just goals
        #
        # some issues with the graph approach - each goal can be disjoint from every other goal;
        # the graph ends up as a forest of sometimes interconnected trees rooted at each goal state.
        # we only ever want to examine the nodes in a given tree, the one for the selected goal.
        # we can't add the entire state space to the graph, so at any given time the current state
        # may not exist in the graph.
        #
        # instead of a single graph, it may make more sense to represent each goal as its own graph?
        # OR we can just cache the subgraph for a given goal, with networkx we can use
        #
        #   from networkx.algorithms.traversal.depth_first_search import dfs_tree
        #   dfs_tree(G, goal)  <-- NOTE that this requires directed edges FROM the goal
        #   dfs_tree(G, curr_state)  <-- maybe this instead?
        #
        #       either way we need to select the current state node from the graph
        #
        # then invalidate the cache if the graph is modified (actions added)
        #

        def _default() -> Dict[bool, List[Any]]:
            return {True: [], False: []}

        # condition -> value -> node maps
        v = collections.defaultdict(_default)
        w = collections.defaultdict(_default)
        nodes = []

        # populate the state space
        state_space = set()

        for goal in self._goals:
            state = goal.desired_state()
            state["goal"] = goal

            nodes.append((next(counter), state))
            for condition, value in state.items():
                w[condition][value].append(goal)

        for action in self._actions:
            # this action can be taken from any node in the state space
            # that meets the given preconditions
            preconditions = action.get_preconditions()
            state_space.update(*preconditions)
            # it can connect to any other node whose state corresponds
            # to the source state modified by its effects
            effects = action.get_effects()

        for action in self._actions:
            # find graph edges based on preconditions and effects
            for condition, value in action.get_preconditions().items():
                for node in v[condition][value]:
                    edges.append((node, action))
                w[condition][value].append(action)

            for effect, value in action.get_effects().items():
                for node in w[effect][value]:
                    edges.append((action, node))
                v[effect][value].append(action)

        return cls.from_edges(edges)

    def add_goal(self, goal: Goal):
        self._goals.append(goal)
        # TODO: convert goal/action to Node?
        # self._graph.add_edges(self._new_edges(goal))

    def add_action(self, action: Action):
        self._actions.append(action)
        # self._graph.add_edges(self._new_edges(action))

    def _new_edges(self, node: Action | Goal) -> List[tuple[Any, Any]]:
        edges = []
        # TODO: get nodes in the graph that match action preconditions/effects
        # self._graph.get_node()
        return edges

    # XXX: should the randomization values here be set on the planner instead?
    def get_plan(
        self,
        agent: Agent,
        randomize=False,
        k=1,
        weight_fn: WeightFunction = exponential_cost_weighting,
    ) -> Plan:
        goal = self._choose_goal()
        plans = self._topk(agent, goal, k)

        if not plans:
            raise  # XXX

        if not randomize:
            return plans[0]

        return random.choices(plans, weight_fn(plans))[0]

    def _choose_goal(self) -> Goal:
        # need to do this sort every time as goals may have
        # dynamic priority values based on current state
        priority_order = sorted(self._goals, key=lambda g: g.priority(), reverse=True)
        for goal in priority_order:
            if goal.valid():
                return goal
        # XXX: would it be better to return a blank default goal here? or None?
        # then could return a default Plan with just a noop action
        raise  # XXX: there should always be at least one valid goal

    @abc.abstractmethod
    def _topk(self, agent: Agent, goal: Goal, k: int) -> list[Plan]:
        """Returns the top k plans ordered by cost

        Args:
            k (int): Number of plans to return.
        """


class AStarPlanner(Planner):  #

    def _topk(self, agent: Agent, goal: Goal, k: int) -> list[Plan]:
        # what should we be using as the A* heuristic for our planner?
        #
        # when constructing the graph for the planner, we need to store
        # some values to use in the planning heuristic. HOWEVER, if there
        # are e.g. dynamic action costs, that introduces further complexity
        # as they may only (?) be known at plan time or could change between
        # plan creation and execution.
        #
        # keep in mind that this is not a deterministic approach (by design).
        # we only want an approximation that will produce a good plan, and we
        # want to introduce a certain amount of randomness in the process and
        # in plan selection.
        #
        # what are our inputs & outputs for A*?
        #
        # src represents the current state, and dst represents the goal state
        #
        curr_state = agent.get_state()
        goal_state = goal.desired_state()

        # TODO: lookup nodes in graph from state dicts

        # TODO: how do we get the top k plans from the A* fn?
        # plan = astar(curr_state, goal_state, self._cost_estimate)
        return []

    def _cost_estimate(self, src: Node, dst: Node) -> float:
        # TODO: given a state, return best guess plan cost from
        return 0
