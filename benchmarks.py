"""
Benchmarking module: run all algorithms on multiple graphs and produce
comparison tables and matplotlib plots.

Covers:
  - Part IV: complexity analysis, node counts, execution time
  - Extension E1: heuristic dominance study
  - Extension E3: Weighted A* vs exact for several w values
"""

import os
import time
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless environments
import matplotlib.pyplot as plt

from search import astar, ucs, greedy
from experiments.graphs import (
    REFERENCE_GRAPH, REFERENCE_START, REFERENCE_GOAL,
    REFERENCE_H_ADMISSIBLE_CONSISTENT,
    REFERENCE_H_ADMISSIBLE_INCONSISTENT,
    REFERENCE_H_NON_ADMISSIBLE,
    make_heuristic,
    generate_random_graph,
    generate_grid_graph,
)

RESULTS_DIR = "results"
FIGURES_DIR = "results/figures"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Part II helpers: step-by-step trace on reference graph
# ─────────────────────────────────────────────────────────────────────────────

def run_reference_graph_trace():
    """II.1–II.3: step-by-step trace of Greedy and A* on the reference graph."""
    h = make_heuristic(REFERENCE_H_ADMISSIBLE_CONSISTENT)
    g = REFERENCE_GRAPH
    s, goal = REFERENCE_START, REFERENCE_GOAL

    print("\n" + "="*65)
    print("  PARTIE II — Reference graph trace")
    print("="*65)

    print("\n[II.1] Greedy Best-First Search")
    log_greedy = greedy(g, s, goal, h, graph_name="reference", verbose=True)

    print("\n[II.2] A* Search")
    log_astar = astar(g, s, goal, h, graph_name="reference", verbose=True)

    print("\n[II.3] Comparison")
    print(f"  Greedy → path={log_greedy.path}  cost={log_greedy.final_cost}  nodes={log_greedy.nodes_expanded}")
    print(f"  A*     → path={log_astar.path}   cost={log_astar.final_cost}  nodes={log_astar.nodes_expanded}")

    return log_greedy, log_astar


# ─────────────────────────────────────────────────────────────────────────────
# Part II.5: Effect of heuristic quality on search
# ─────────────────────────────────────────────────────────────────────────────

def run_heuristic_study():
    """Compare three heuristics on the reference graph."""
    g = REFERENCE_GRAPH
    s, goal = REFERENCE_START, REFERENCE_GOAL

    heuristics = {
        "Admissible+Consistent": make_heuristic(REFERENCE_H_ADMISSIBLE_CONSISTENT),
        "Admissible+Inconsistent": make_heuristic(REFERENCE_H_ADMISSIBLE_INCONSISTENT),
        "Non-admissible": make_heuristic(REFERENCE_H_NON_ADMISSIBLE),
    }

    print("\n" + "="*65)
    print("  PARTIE II.5 — Effect of heuristic quality")
    print("="*65)
    print(f"  {'Heuristic':<30} {'Path':>20} {'Cost':>8} {'Nodes':>6}")
    print("  " + "-"*65)

    results = {}
    for name, h in heuristics.items():
        log = astar(g, s, goal, h, graph_name=f"ref_{name}", verbose=False)
        print(f"  {name:<30} {str(log.path):>20} {str(log.final_cost):>8} {log.nodes_expanded:>6}")
        results[name] = log

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Extension E1: Heuristic dominance
# ─────────────────────────────────────────────────────────────────────────────

def run_dominance_study():
    """
    E1: Demonstrate that a more informed (dominating) heuristic expands fewer nodes.
    We use a series of admissible heuristics h1 <= h2 <= h* on the grid graph.
    """
    graph, h_true, start, goal, name = generate_grid_graph(rows=6, cols=6, seed=7)

    # h0 = trivial zero heuristic (degenerates to UCS)
    def h0(n, g): return 0.0
    # h1 = Euclidean / 2  (underestimates h_true)
    def h1(n, g): return h_true(n, g) / 2.0
    # h2 = h_true (tight admissible)
    h2 = h_true

    heuristics = {"h0 (zero)": h0, "h1 (weak)": h1, "h2 (tight)": h2}

    print("\n" + "="*65)
    print("  EXTENSION E1 — Heuristic Dominance Study (6×6 grid)")
    print("="*65)
    print(f"  {'Heuristic':<18} {'Nodes expanded':>16} {'Cost':>10}")
    print("  " + "-"*46)

    rows = []
    for label, h in heuristics.items():
        log = astar(graph, start, goal, h, graph_name=name, verbose=False)
        print(f"  {label:<18} {log.nodes_expanded:>16} {log.final_cost:>10.4f}")
        rows.append({"heuristic": label, "nodes": log.nodes_expanded, "cost": log.final_cost})

    # Plot
    labels = [r["heuristic"] for r in rows]
    nodes  = [r["nodes"]     for r in rows]
    _bar_chart(
        labels, nodes,
        title="Heuristic Dominance: Nodes Expanded by A*",
        xlabel="Heuristic", ylabel="Nodes Expanded",
        filename=f"{FIGURES_DIR}/e1_dominance.png",
    )
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Part IV: UCS vs Greedy vs A* vs Weighted A* comparison
# ─────────────────────────────────────────────────────────────────────────────

def run_algorithm_comparison():
    """IV.2: Compare node counts and cost across algorithms on multiple graphs."""
    test_cases = []

    # Random graphs of increasing size
    for n in [10, 20, 40, 80]:
        graph, h, start, goal, name = generate_random_graph(n_nodes=n, seed=n)
        test_cases.append((graph, h, start, goal, name))

    # Grid graphs
    for sz in [3, 4, 5, 6]:
        graph, h, start, goal, name = generate_grid_graph(sz, sz, seed=sz)
        test_cases.append((graph, h, start, goal, name))

    all_results = []

    print("\n" + "="*75)
    print("  PARTIE IV — Algorithm Comparison")
    print("="*75)
    print(f"  {'Graph':<28} {'Alg':<12} {'Nodes':>7} {'Cost':>10} {'ms':>8}")
    print("  " + "-"*67)

    for graph, h, start, goal, name in test_cases:
        for alg_name, fn in [
            ("UCS",    lambda g, s, e, h, n: ucs(g, s, e, graph_name=n)),
            ("Greedy", lambda g, s, e, h, n: greedy(g, s, e, h, graph_name=n)),
            ("A*",     lambda g, s, e, h, n: astar(g, s, e, h, graph_name=n)),
            ("WA*(2)", lambda g, s, e, h, n: astar(g, s, e, h, weight=2.0, graph_name=n)),
        ]:
            log = fn(graph, start, goal, h, name)
            ms  = log.execution_time * 1000
            cost = log.final_cost if log.final_cost is not None else float("nan")
            print(f"  {name:<28} {alg_name:<12} {log.nodes_expanded:>7} {cost:>10.4f} {ms:>8.3f}")
            all_results.append({
                "graph": name, "algorithm": alg_name,
                "nodes": log.nodes_expanded, "cost": cost, "ms": ms,
            })

    # Save results
    with open(f"{RESULTS_DIR}/comparison.json", "w") as f:
        json.dump(all_results, f, indent=2)

    _plot_comparison(all_results)
    return all_results


# ─────────────────────────────────────────────────────────────────────────────
# Extension E3: Weighted A* vs exact
# ─────────────────────────────────────────────────────────────────────────────

def run_weighted_astar_study():
    """E3: Compare exact A* vs Weighted A* for various w values."""
    graph, h, start, goal, name = generate_grid_graph(rows=8, cols=8, seed=42)

    w_values = [1.0, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0]

    print("\n" + "="*65)
    print("  EXTENSION E3 — Weighted A* (w ∈ [1, 10])")
    print("="*65)
    print(f"  {'w':>6} {'Nodes':>8} {'Cost':>10} {'Subopt. ratio':>14}")
    print("  " + "-"*42)

    exact_cost = None
    rows = []
    for w in w_values:
        log = astar(graph, start, goal, h, weight=w, graph_name=name, verbose=False)
        cost = log.final_cost
        if w == 1.0:
            exact_cost = cost
        ratio = cost / exact_cost if exact_cost and exact_cost > 0 else float("nan")
        print(f"  {w:>6.1f} {log.nodes_expanded:>8} {cost:>10.4f} {ratio:>14.4f}")
        rows.append({"w": w, "nodes": log.nodes_expanded, "cost": cost, "ratio": ratio})

    # Plot
    ws    = [r["w"]     for r in rows]
    costs = [r["cost"]  for r in rows]
    nodes = [r["nodes"] for r in rows]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()
    ax1.plot(ws, costs, "b-o", label="Path cost")
    ax2.plot(ws, nodes, "r-s", label="Nodes expanded")
    ax1.set_xlabel("Weight w")
    ax1.set_ylabel("Path cost", color="b")
    ax2.set_ylabel("Nodes expanded", color="r")
    ax1.set_title("Weighted A*: Cost vs Nodes Expanded (8×8 grid)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/e3_weighted_astar.png", dpi=150)
    plt.close()
    print(f"\n  Figure saved → {FIGURES_DIR}/e3_weighted_astar.png")

    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Markov plots (called from main.py)
# ─────────────────────────────────────────────────────────────────────────────

def plot_markov_sensitivity(sensitivity_rows):
    """E5: plot expected absorption time as function of initial fortune."""
    states  = [r["start"]          for r in sensitivity_rows]
    analytic= [r["analytic_steps"] for r in sensitivity_rows]
    mc      = [r["mc_steps"]       for r in sensitivity_rows]

    plt.figure(figsize=(7, 5))
    plt.plot(states, analytic, "b-o", label="Analytical")
    plt.plot(states, mc,       "r--s", label="Monte Carlo")
    plt.xlabel("Initial fortune")
    plt.ylabel("Expected steps to absorption")
    plt.title("Gambler's Ruin: E[T | start=i] vs Initial Fortune")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/e5_sensitivity.png", dpi=150)
    plt.close()
    print(f"  Figure saved → {FIGURES_DIR}/e5_sensitivity.png")


def plot_absorption_heatmap(B):
    """Plot absorption probability matrix B."""
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(B, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, label="Probability")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Absorbed in 0 (ruin)", "Absorbed in 6 (goal)"])
    ax.set_yticks(range(5))
    ax.set_yticklabels([f"Start={i}" for i in range(1, 6)])
    ax.set_title("Absorption Probabilities B = N·R")
    for i in range(5):
        for j in range(2):
            ax.text(j, i, f"{B[i,j]:.3f}", ha="center", va="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/markov_absorption.png", dpi=150)
    plt.close()
    print(f"  Figure saved → {FIGURES_DIR}/markov_absorption.png")


# ─────────────────────────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────────────────────────

def _bar_chart(labels, values, title, xlabel, ylabel, filename):
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=["#4c72b0", "#55a868", "#c44e52"])
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(val), ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"  Figure saved → {filename}")


def _plot_comparison(all_results):
    """Bar chart: nodes expanded by algorithm across all graphs."""
    import collections
    algs = ["UCS", "Greedy", "A*", "WA*(2)"]
    by_alg = {a: [] for a in algs}
    graphs_seen = []
    by_graph = collections.defaultdict(dict)

    for row in all_results:
        by_graph[row["graph"]][row["algorithm"]] = row["nodes"]

    graph_names = list(by_graph.keys())
    x = np.arange(len(graph_names))
    width = 0.18

    fig, ax = plt.subplots(figsize=(14, 6))
    colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b2"]
    for i, alg in enumerate(algs):
        vals = [by_graph[g].get(alg, 0) for g in graph_names]
        ax.bar(x + i * width, vals, width, label=alg, color=colors[i])

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(graph_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Nodes Expanded")
    ax.set_title("Algorithm Comparison: Nodes Expanded per Graph")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/iv_comparison.png", dpi=150)
    plt.close()
    print(f"  Figure saved → {FIGURES_DIR}/iv_comparison.png")
