"""
A* Search Algorithm — complete, robust implementation.

Supports:
  - Admissible and consistent heuristics
  - Proper OPEN (min-heap) / CLOSED management
  - Cost-g update and re-insertion into OPEN
  - Re-opening of CLOSED nodes when heuristic is not consistent
  - Weighted A* (w >= 1): f(n) = g(n) + w * h(n)
  - Full journalisation via SearchLog
"""

import heapq
import time
from typing import Callable, Any, Optional
from search.utils import SearchLog, reconstruct_path


def astar(
    graph: dict,
    start: Any,
    goal: Any,
    heuristic: Callable[[Any, Any], float],
    weight: float = 1.0,
    graph_name: str = "graph",
    verbose: bool = False,
) -> SearchLog:
    """
    A* (or Weighted A*) search.

    Parameters
    ----------
    graph      : adjacency dict  {node: [(neighbor, cost), ...]}
    start      : starting node
    goal       : goal node
    heuristic  : h(node, goal) -> float  (must be admissible for optimality)
    weight     : w >= 1  (w=1 → standard A*; w>1 → Weighted A*)
    graph_name : label for logging
    verbose    : print step-by-step trace

    Returns
    -------
    SearchLog with full trace information
    """
    log = SearchLog(
        algorithm=f"A*" if weight == 1.0 else f"WA*(w={weight})",
        graph_name=graph_name,
        start=start,
        goal=goal,
    )

    # g_cost[n] = best known cost from start to n
    g_cost = {start: 0.0}
    # came_from[n] = parent of n on the best path found so far
    came_from = {start: None}

    h_start = heuristic(start, goal)
    f_start = g_cost[start] + weight * h_start

    # OPEN: heap of (f, tie-breaking counter, node)
    counter = 0
    open_heap = [(f_start, counter, start)]
    # open_set: keeps track of nodes currently in OPEN
    open_set = {start}

    # CLOSED: set of nodes for which the optimal g has been confirmed
    closed_set = set()

    t0 = time.perf_counter()

    if verbose:
        print(f"\n{'='*60}")
        print(f"A* (w={weight}) | start={start} | goal={goal}")
        print(f"{'='*60}")
        header = f"{'Step':>4}  {'Node':<8} {'g':>8} {'h':>8} {'f':>8}  Frontier"
        print(header)
        print("-" * 60)

    step = 0
    while open_heap:
        f_curr, _, current = heapq.heappop(open_heap)
        open_set.discard(current)

        # Stale entry: a better path was found after this was pushed
        g_current = g_cost.get(current, float("inf"))
        if f_curr > g_current + weight * heuristic(current, goal) + 1e-9:
            continue

        if current in closed_set:
            # With consistent heuristic this never triggers; with inconsistent
            # heuristic we may need to reopen.
            if g_cost.get(current, float("inf")) >= g_current:
                continue
            closed_set.discard(current)

        h_curr = heuristic(current, goal)
        f_curr_real = g_current + weight * h_curr
        log.log_expansion(current, len(open_set))

        if verbose:
            step += 1
            frontier_preview = sorted(open_set)[:5]
            print(
                f"{step:>4}  {str(current):<8} {g_current:>8.2f} "
                f"{h_curr:>8.2f} {f_curr_real:>8.2f}  {frontier_preview}"
            )

        if current == goal:
            elapsed = time.perf_counter() - t0
            path = reconstruct_path(came_from, start, goal)
            log.finalize(path, g_cost[goal], elapsed)
            if verbose:
                print(f"\n  ✔ Goal reached! Path: {path}  |  Cost: {g_cost[goal]:.4f}")
            return log

        closed_set.add(current)

        for neighbor, edge_cost in graph.get(current, []):
            tentative_g = g_current + edge_cost

            if tentative_g < g_cost.get(neighbor, float("inf")):
                g_cost[neighbor] = tentative_g
                came_from[neighbor] = current
                h_n = heuristic(neighbor, goal)
                f_n = tentative_g + weight * h_n
                counter += 1
                heapq.heappush(open_heap, (f_n, counter, neighbor))
                open_set.add(neighbor)

                # Re-open from CLOSED if we found a shorter path
                if neighbor in closed_set:
                    closed_set.discard(neighbor)

    elapsed = time.perf_counter() - t0
    log.finalize([], None, elapsed)
    if verbose:
        print(f"\n  ✘ Goal not reachable from {start}.")
    return log
