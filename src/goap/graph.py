import abc
from typing import Any, List

import networkx as nx


class Graph(metaclass=abc.ABCMeta):

    @abc.abstractmethod
    @classmethod
    def from_edges(cls, edges: List[tuple[Any, Any]]) -> "Graph":
        pass


class NxGraph(Graph):

    def __init__(self, graph: nx.DiGraph):
        super().__init__()
        self._graph = graph

    @classmethod
    def from_edges(cls, edges: List[tuple[Any, Any]]) -> "NxGraph":
        return NxGraph(nx.DiGraph(edges))
