import collections
import heapq
import itertools
import math
from typing import Callable, Dict, List, Protocol, Sequence, TypeVar

REMOVED = "<removed-node>"


class Node(Protocol):
    def neighbours(self) -> Sequence["Node"]: ...
    def weight(self, n: "Node") -> float: ...

    def __hash__(self) -> int: ...


T = TypeVar("T", bound=Node)


def reconstruct_path(pred: dict, dst: Node) -> List[Node]:
    """Returns the reversed path dst -> src

    Args:
        pred (dict): mapping of each node to its previous node in the path
        dst (Node): the destination node

    Returns:
        List[Node]: the full path of nodes from dst -> src
    """
    full_path = [dst]
    while dst and dst in pred:
        dst = pred[dst]
        full_path.append(dst)
    return full_path


def astar(src: T, dst: T, heuristic: Callable[[T, T], float], k=1) -> Sequence[T]:
    paths = []

    frontier: List[List] = []
    pred: Dict[Node, Node] = {}

    weights = collections.defaultdict(lambda: math.inf)
    weights[src] = 0

    guesses = collections.defaultdict(lambda: math.inf)
    src_guess = heuristic(src, dst)
    guesses[src] = src_guess

    counter = itertools.count()
    # priority queue entry of the form (guess_score, uid, node)
    # where guess_score is path_weight + heuristic(node) and uid
    # is a unique counter to differentiate identical guesses
    src_entry = [src_guess, next(counter), src]
    heapq.heappush(frontier, src_entry)
    lookup = {src: src_entry}

    while frontier:
        _, _, current = heapq.heappop(frontier)
        if current == REMOVED:
            continue

        if current == dst:
            paths.append(reconstruct_path(pred, dst))
            if len(paths) == k:
                return paths
            # don't add goal neighbours to the open set,
            # this would be circular
            continue

        for node in current.neighbours():
            path_weight = weights[current] + current.weight(node)
            if path_weight < weights[node]:
                pred[node] = current
                weights[node] = path_weight
                path_guess = path_weight + heuristic(node, dst)
                guesses[node] = path_guess
                entry = [path_guess, next(counter), node]
                # lazy deletion as we can't update
                # priority in the python heapq impl
                if node in lookup:
                    lookup[node][2] = REMOVED
                lookup[node] = entry
                heapq.heappush(frontier, entry)

    return paths
