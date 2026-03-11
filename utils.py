"""
Utility functions shared across search algorithms.
Provides logging, path reconstruction, and graph validation.
"""

import time
import json
import os
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class SearchLog:
    """Records the trace of a search execution."""
    algorithm: str
    graph_name: str
    start: Any
    goal: Any
    expansion_order: list = field(default_factory=list)
    frontier_sizes: list = field(default_factory=list)
    final_cost: Optional[float] = None
    path: list = field(default_factory=list)
    nodes_expanded: int = 0
    execution_time: float = 0.0
    found: bool = False

    def log_expansion(self, node, frontier_size):
        self.expansion_order.append(node)
        self.frontier_sizes.append(frontier_size)
        self.nodes_expanded += 1

    def finalize(self, path, cost, elapsed):
        self.path = path
        self.final_cost = cost
        self.execution_time = elapsed
        self.found = path is not None and len(path) > 0

    def to_dict(self):
        return {
            "algorithm": self.algorithm,
            "graph_name": self.graph_name,
            "start": str(self.start),
            "goal": str(self.goal),
            "expansion_order": [str(n) for n in self.expansion_order],
            "frontier_sizes": self.frontier_sizes,
            "final_cost": self.final_cost,
            "path": [str(n) for n in self.path],
            "nodes_expanded": self.nodes_expanded,
            "execution_time_ms": round(self.execution_time * 1000, 4),
            "found": self.found,
        }

    def save(self, directory="results"):
        os.makedirs(directory, exist_ok=True)
        fname = f"{directory}/{self.algorithm}_{self.graph_name}.json"
        with open(fname, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        return fname

    def __str__(self):
        lines = [
            f"=== {self.algorithm} on '{self.graph_name}' ===",
            f"  Start: {self.start}  |  Goal: {self.goal}",
            f"  Found: {self.found}",
            f"  Path:  {' -> '.join(str(n) for n in self.path)}",
            f"  Cost:  {self.final_cost}",
            f"  Nodes expanded: {self.nodes_expanded}",
            f"  Time:  {self.execution_time*1000:.3f} ms",
        ]
        return "\n".join(lines)


def reconstruct_path(came_from: dict, start, goal):
    """Reconstruct path from came_from dict produced by search algorithms."""
    if goal not in came_from:
        return []
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = came_from.get(node)
    path.reverse()
    if path[0] != start:
        return []
    return path


def validate_graph(graph: dict) -> bool:
    """Basic validation: every neighbor must itself be a key in the graph."""
    nodes = set(graph.keys())
    for u, neighbors in graph.items():
        for v, cost in neighbors:
            if cost < 0:
                raise ValueError(f"Negative edge cost {u}->{v}: {cost}")
    return True


def timer(func):
    """Decorator that measures wall-clock time of a function."""
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        return result, elapsed
    return wrapper
