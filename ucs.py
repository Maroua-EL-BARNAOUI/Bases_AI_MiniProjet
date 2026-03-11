"""
Uniform-Cost Search (UCS) — equivalent to Dijkstra's algorithm.

Evaluation function: f(n) = g(n)
UCS is optimal and complete for non-negative edge costs.
"""

import heapq
import time
from typing import Any
from search.utils import SearchLog, reconstruct_path


def ucs(
    graph: dict,
    start: Any,
    goal: Any,
    graph_name: str = "graph",
    verbose: bool = False,
) -> SearchLog:
    """
    Uniform-Cost Search.

    Parameters
    ----------
    graph      : adjacency dict {node: [(neighbor, cost), ...]}
    start      : starting node
    goal       : goal node
    graph_name : label for logging
    verbose    : print step-by-step trace

    Returns
    -------
    SearchLog with full trace information
    """
    log = SearchLog(
        algorithm="UCS",
        graph_name=graph_name,
        start=start,
        goal=goal,
    )

    g_cost = {start: 0.0}
    came_from = {start: None}

    counter = 0
    open_heap = [(0.0, counter, start)]
    open_set = {start}
    closed_set = set()

    t0 = time.perf_counter()

    if verbose:
        print(f"\n{'='*60}")
        print(f"UCS | start={start} | goal={goal}")
        print(f"{'='*60}")
        print(f"{'Step':>4}  {'Node':<8} {'g(n)':>8}  Frontier size")
        print("-" * 40)

    step = 0
    while open_heap:
        g_curr, _, current = heapq.heappop(open_heap)
        open_set.discard(current)

        if current in closed_set:
            continue

        log.log_expansion(current, len(open_set))

        if verbose:
            step += 1
            print(f"{step:>4}  {str(current):<8} {g_curr:>8.2f}  |OPEN|={len(open_set)}")

        if current == goal:
            elapsed = time.perf_counter() - t0
            path = reconstruct_path(came_from, start, goal)
            log.finalize(path, g_cost[goal], elapsed)
            if verbose:
                print(f"\n  ✔ Goal reached! Path: {path}  |  Cost: {g_cost[goal]:.4f}")
            return log

        closed_set.add(current)

        for neighbor, edge_cost in graph.get(current, []):
            tentative_g = g_curr + edge_cost
            if tentative_g < g_cost.get(neighbor, float("inf")):
                g_cost[neighbor] = tentative_g
                came_from[neighbor] = current
                counter += 1
                heapq.heappush(open_heap, (tentative_g, counter, neighbor))
                open_set.add(neighbor)

    elapsed = time.perf_counter() - t0
    log.finalize([], None, elapsed)
    if verbose:
        print(f"\n  ✘ Goal not reachable from {start}.")
    return log
