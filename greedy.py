"""
Greedy Best-First Search.

Evaluation function: f(n) = h(n)
Fast but not guaranteed to be optimal.
"""

import heapq
import time
from typing import Callable, Any
from search.utils import SearchLog, reconstruct_path


def greedy(
    graph: dict,
    start: Any,
    goal: Any,
    heuristic: Callable[[Any, Any], float],
    graph_name: str = "graph",
    verbose: bool = False,
) -> SearchLog:
    """
    Greedy Best-First Search.

    Parameters
    ----------
    graph      : adjacency dict {node: [(neighbor, cost), ...]}
    start      : starting node
    goal       : goal node
    heuristic  : h(node, goal) -> float
    graph_name : label for logging
    verbose    : print step-by-step trace

    Returns
    -------
    SearchLog with full trace information
    """
    log = SearchLog(
        algorithm="Greedy",
        graph_name=graph_name,
        start=start,
        goal=goal,
    )

    came_from = {start: None}
    g_cost = {start: 0.0}

    counter = 0
    h_start = heuristic(start, goal)
    open_heap = [(h_start, counter, start)]
    open_set = {start}
    closed_set = set()

    t0 = time.perf_counter()

    if verbose:
        print(f"\n{'='*60}")
        print(f"Greedy Best-First | start={start} | goal={goal}")
        print(f"{'='*60}")
        print(f"{'Step':>4}  {'Node':<8} {'h(n)':>8}  Frontier size")
        print("-" * 40)

    step = 0
    while open_heap:
        h_curr, _, current = heapq.heappop(open_heap)
        open_set.discard(current)

        if current in closed_set:
            continue

        log.log_expansion(current, len(open_set))

        if verbose:
            step += 1
            print(f"{step:>4}  {str(current):<8} {h_curr:>8.2f}  |OPEN|={len(open_set)}")

        if current == goal:
            elapsed = time.perf_counter() - t0
            path = reconstruct_path(came_from, start, goal)
            # Compute actual path cost
            total_cost = 0.0
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                for nb, c in graph.get(u, []):
                    if nb == v:
                        total_cost += c
                        break
            log.finalize(path, total_cost, elapsed)
            if verbose:
                print(f"\n  ✔ Goal reached! Path: {path}  |  Cost: {total_cost:.4f}")
            return log

        closed_set.add(current)

        for neighbor, edge_cost in graph.get(current, []):
            if neighbor not in closed_set and neighbor not in open_set:
                g_cost[neighbor] = g_cost[current] + edge_cost
                came_from[neighbor] = current
                h_n = heuristic(neighbor, goal)
                counter += 1
                heapq.heappush(open_heap, (h_n, counter, neighbor))
                open_set.add(neighbor)

    elapsed = time.perf_counter() - t0
    log.finalize([], None, elapsed)
    if verbose:
        print(f"\n  ✘ Goal not reachable from {start}.")
    return log
