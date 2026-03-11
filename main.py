"""
main.py — Entry point for the mini-project.

Runs all experiments in order:
  Part II  — Reference graph trace (Greedy vs A*)
  Part II.5 — Heuristic quality study
  Part IV  — Algorithm comparison
  Part V   — Gambler's Ruin Markov chain analysis + Monte Carlo validation
  Ext. E1  — Heuristic dominance
  Ext. E3  — Weighted A*
  Ext. E5  — Sensitivity of E[T] w.r.t. initial fortune

Usage:
    python main.py              # run all experiments
    python main.py --part II    # run only reference graph trace
    python main.py --part IV    # run only benchmarks
    python main.py --part V     # run only Markov analysis
"""

import argparse
import os
import sys

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(__file__))

from experiments.benchmarks import (
    run_reference_graph_trace,
    run_heuristic_study,
    run_dominance_study,
    run_algorithm_comparison,
    run_weighted_astar_study,
    plot_markov_sensitivity,
    plot_absorption_heatmap,
)
from markov.absorbing_chain import full_analysis
from markov.simulation import simulate_gambler, compare_analytical_vs_simulation, sensitivity_analysis


def run_all():
    print("\n" + "█"*65)
    print("  MINI-PROJECT: Heuristic Search & Markov Decision Processes")
    print("  ENSET Mohammedia — Master SDIA")
    print("█"*65)

    # ── Part II: Reference graph
    print("\n\n── PART II: Reference Graph Traces ──────────────────────────")
    run_reference_graph_trace()

    # ── Part II.5: Heuristic study
    print("\n\n── PART II.5: Heuristic Quality Study ───────────────────────")
    run_heuristic_study()

    # ── Part IV: Benchmarks
    print("\n\n── PART IV: Algorithm Comparison ────────────────────────────")
    run_algorithm_comparison()

    # ── Part V: Gambler's Ruin
    print("\n\n── PART V: Absorbing Markov Chain ───────────────────────────")
    run_markov(start_state=2, p=0.5, n_trials=200_000)

    # ── Extension E1: Dominance
    print("\n\n── EXTENSION E1: Heuristic Dominance ────────────────────────")
    run_dominance_study()

    # ── Extension E3: Weighted A*
    print("\n\n── EXTENSION E3: Weighted A* Study ──────────────────────────")
    run_weighted_astar_study()

    # ── Extension E5: Sensitivity
    print("\n\n── EXTENSION E5: Sensitivity E[T | start=i] ─────────────────")
    rows = sensitivity_analysis(p=0.5, n_trials=100_000, verbose=True)
    plot_markov_sensitivity(rows)

    print("\n\n" + "█"*65)
    print("  All experiments complete. Results in ./results/")
    print("█"*65 + "\n")


def run_markov(start_state: int = 2, p: float = 0.5, n_trials: int = 200_000):
    """Part V: Full analytical + Monte Carlo study of Gambler's Ruin."""

    # V.1–V.5: Analytical solution
    result = full_analysis(p=p, start_state=start_state, verbose=True)

    # Plot absorption probability heatmap
    plot_absorption_heatmap(result["B"])

    # V.6: Monte Carlo validation
    print(f"\n── V.6 Monte Carlo Validation (n={n_trials:,}) ──")
    sim = simulate_gambler(start=start_state, p=p, n_trials=n_trials, seed=42)
    compare_analytical_vs_simulation(result, sim, verbose=True)

    # Extension E4: asymmetric probabilities
    print("\n── Extension E4: Asymmetric probabilities ──")
    for p_val in [0.3, 0.4, 0.5, 0.6, 0.7]:
        r = full_analysis(p=p_val, start_state=start_state, verbose=False)
        print(f"   p={p_val:.1f}  P(goal)={r['prob_goal']:.4f}  E[T]={r['exp_steps']:.2f}")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mini-project: Heuristic Search & Markov Chains")
    parser.add_argument(
        "--part",
        choices=["II", "IV", "V", "E1", "E3", "E5", "all"],
        default="all",
        help="Which part to run (default: all)",
    )
    parser.add_argument("--start", type=int, default=2, help="Markov start state (1-5)")
    parser.add_argument("--p", type=float, default=0.5, help="Win probability for Markov")
    parser.add_argument("--trials", type=int, default=200_000, help="Monte Carlo trials")

    args = parser.parse_args()

    if args.part == "all":
        run_all()
    elif args.part == "II":
        run_reference_graph_trace()
        run_heuristic_study()
    elif args.part == "IV":
        run_algorithm_comparison()
    elif args.part == "V":
        run_markov(start_state=args.start, p=args.p, n_trials=args.trials)
    elif args.part == "E1":
        run_dominance_study()
    elif args.part == "E3":
        run_weighted_astar_study()
    elif args.part == "E5":
        rows = sensitivity_analysis(p=args.p, n_trials=args.trials, verbose=True)
        plot_markov_sensitivity(rows)
