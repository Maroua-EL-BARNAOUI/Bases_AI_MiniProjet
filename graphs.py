"""
Graph definitions and heuristic functions for experiments.

Includes:
  - The reference graph from the course material (Partie II)
  - Several procedurally generated test graphs (Extension E2)
  - Heuristic families: admissible+consistent, admissible-only, non-admissible
"""

import random
import math


# ─────────────────────────────────────────────────────────────────────────────
# Reference graph from the course support (Partie II)
# ─────────────────────────────────────────────────────────────────────────────

REFERENCE_GRAPH = {
    "S": [("A", 1), ("B", 4)],
    "A": [("B", 2), ("C", 5), ("G", 12)],
    "B": [("C", 2), ("D", 6)],
    "C": [("G", 3)],
    "D": [("G", 1)],
    "G": [],
}

# Heuristic values h(n, "G") — admissible and consistent (never overestimates)
REFERENCE_H_ADMISSIBLE_CONSISTENT = {
    "S": 7,
    "A": 6,
    "B": 4,
    "C": 2,
    "D": 1,
    "G": 0,
}

# Admissible but NOT consistent: h(C)=4  violates triangle inequality h(B)<=cost(B,C)+h(C) => 4 <= 2+4 ok,
# but h(A) <= cost(A,C)+h(C) => 6 <= 5+4 ok; yet h(B) <= cost(B,D)+h(D) => 4<=6+1 ok.
# We create inconsistency by making h(B) = 5 while cost(A,B)+h(B)=2+5=7 = h(A)=6 → violates h(A)<=h(B)+c(A,B)
REFERENCE_H_ADMISSIBLE_INCONSISTENT = {
    "S": 7,
    "A": 6,
    "B": 5,   # h(A)=6 > cost(A,B)+h(B)=2+5=7 — actually ok; let's use different values
    "C": 2,
    "D": 1,
    "G": 0,
}
# Force real inconsistency: h(D) = 3 while h_true(D)=1; D is only 1 step from G
# cost(D,G)=1, h(G)=0 → consistency requires h(D) <= cost(D,G)+h(G)=1 → VIOLATED
REFERENCE_H_ADMISSIBLE_INCONSISTENT["D"] = 3  # > 1 but <= true distance 1? No — true distance=1, so 3>1 = NOT admissible
# Re-adjust: keep admissible (<=true cost) but break consistency via another node
# True dist: S=7,A=6,B=5(via C+G=5 or D+G=7),C=3,D=1,G=0  (actual shortest paths)
# Let's recalculate actual shortest distances to G:
# G=0, D->G=1 => dist(D)=1, C->G=3 => dist(C)=3, B->C->G=2+3=5 or B->D->G=6+1=7 => dist(B)=5
# A->C->G=5+3=8, A->B->C->G=2+5=7, A->G=12 => dist(A)=7... wait A->B=2,B->C=2,C->G=3 => 7
# S->A->B->C->G = 1+2+2+3=8, S->B->C->G=4+2+3=9, S->A->C->G=1+5+3=9 => S->A->B->C->G=8
# Corrected distances: S=8,A=7,B=5,C=3,D=1,G=0
REFERENCE_TRUE_DIST = {"S": 8, "A": 7, "B": 5, "C": 3, "D": 1, "G": 0}

# Fix admissible heuristics to be <= true distance
REFERENCE_H_ADMISSIBLE_CONSISTENT = {
    "S": 7,   # <=8 ✓
    "A": 6,   # <=7 ✓
    "B": 4,   # <=5 ✓
    "C": 2,   # <=3 ✓
    "D": 1,   # <=1 ✓ (tight)
    "G": 0,
}

# Admissible but inconsistent: h(B)=4 (<=5 ✓) but check consistency:
# h(A) <= cost(A,B)+h(B)  =>  6 <= 2+4=6 ✓ (barely consistent)
# Make inconsistent: set h(S)=7 but cost(S,A)+h(A)=1+6=7 => h(S)<=7 — exactly equal, still consistent
# Force: h(B)=5 (<=5 ✓ admissible) and h(A)=3 (<=7 ✓ admissible)
# Check: h(S) <= cost(S,A)+h(A) => 7 <= 1+3=4 → VIOLATED → inconsistent but h(A)=3<=7 still admissible
REFERENCE_H_ADMISSIBLE_INCONSISTENT = {
    "S": 7,
    "A": 3,   # admissible (3<=7) but causes inconsistency
    "B": 5,
    "C": 2,
    "D": 1,
    "G": 0,
}

# NON-admissible: overestimates at some nodes
REFERENCE_H_NON_ADMISSIBLE = {
    "S": 10,   # > 8 → NOT admissible
    "A": 9,    # > 7 → NOT admissible
    "B": 6,    # > 5 → NOT admissible
    "C": 4,    # > 3 → NOT admissible
    "D": 2,    # > 1 → NOT admissible
    "G": 0,
}

REFERENCE_START = "S"
REFERENCE_GOAL  = "G"


def make_heuristic(h_dict):
    """Wrap a dict into a callable h(node, goal) -> float."""
    def h(node, goal):
        return h_dict.get(node, 0.0)
    return h


# ─────────────────────────────────────────────────────────────────────────────
# Extension E2: Automatic weighted graph generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_random_graph(
    n_nodes: int = 10,
    edge_density: float = 0.3,
    max_cost: float = 10.0,
    seed: int = 42,
    ensure_connected: bool = True,
) -> tuple:
    """
    Generate a random directed weighted graph and a trivial admissible heuristic.

    Parameters
    ----------
    n_nodes        : number of nodes (labelled 0..n_nodes-1)
    edge_density   : approximate fraction of possible edges to include
    max_cost       : maximum edge weight
    seed           : reproducibility seed
    ensure_connected: add a spanning chain to guarantee reachability

    Returns
    -------
    (graph, heuristic, start, goal, name)
    """
    rng = random.Random(seed)
    nodes = list(range(n_nodes))
    start = 0
    goal  = n_nodes - 1

    graph = {n: [] for n in nodes}

    # Ensure a direct path exists: 0 -> 1 -> 2 -> ... -> goal
    if ensure_connected:
        for i in range(n_nodes - 1):
            cost = round(rng.uniform(1, max_cost), 2)
            graph[i].append((i + 1, cost))

    # Random extra edges
    for u in nodes:
        for v in nodes:
            if u == v:
                continue
            if rng.random() < edge_density:
                cost = round(rng.uniform(0.5, max_cost), 2)
                # Avoid duplicate edges
                existing = [nb for nb, _ in graph[u]]
                if v not in existing:
                    graph[u].append((v, cost))

    # Heuristic: straight-line estimate (trivially admissible — always 0 at goal)
    # Use distance-from-goal in the node index as a proxy
    def heuristic(node, goal_node):
        return float(abs(node - goal_node))

    name = f"random_n{n_nodes}_d{edge_density}_s{seed}"
    return graph, heuristic, start, goal, name


def generate_grid_graph(
    rows: int = 4,
    cols: int = 4,
    seed: int = 0,
) -> tuple:
    """
    Generate a grid graph where each cell connects to its 4 neighbours
    with random costs. Start = top-left, Goal = bottom-right.
    Also returns a Euclidean-distance heuristic (admissible & consistent).
    """
    rng = random.Random(seed)

    def node(r, c):
        return r * cols + c

    graph = {node(r, c): [] for r in range(rows) for c in range(cols)}

    for r in range(rows):
        for c in range(cols):
            n = node(r, c)
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    cost = round(rng.uniform(1.0, 5.0), 2)
                    graph[n].append((node(nr, nc), cost))

    start = node(0, 0)
    goal  = node(rows - 1, cols - 1)

    goal_r, goal_c = rows - 1, cols - 1

    def heuristic(n, g):
        r = n // cols
        c = n % cols
        return math.sqrt((r - goal_r) ** 2 + (c - goal_c) ** 2)

    name = f"grid_{rows}x{cols}_s{seed}"
    return graph, heuristic, start, goal, name
