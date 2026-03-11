"""
Monte Carlo simulation for the Gambler's Ruin problem.

Validates the analytical results obtained from the absorbing Markov chain.
"""

import random
import numpy as np
from collections import defaultdict


def simulate_gambler(
    start: int,
    p: float = 0.5,
    n_trials: int = 100_000,
    max_steps: int = 10_000,
    seed: int = 42,
) -> dict:
    """
    Simulate the Gambler's Ruin process.

    Parameters
    ----------
    start    : initial fortune (integer in 1..5)
    p        : probability of winning each step
    n_trials : number of independent simulation runs
    max_steps: safety limit per run to avoid infinite loops
    seed     : random seed for reproducibility

    Returns
    -------
    dict with:
        prob_ruin        : empirical P(absorbed in 0)
        prob_goal        : empirical P(absorbed in 6)
        mean_steps       : empirical mean number of steps before absorption
        std_steps        : standard deviation of steps
        absorption_counts: {"0": count, "6": count, "timeout": count}
    """
    rng = random.Random(seed)
    counts = defaultdict(int)
    step_counts = []

    for _ in range(n_trials):
        fortune = start
        steps = 0
        while fortune not in (0, 6) and steps < max_steps:
            if rng.random() < p:
                fortune += 1
            else:
                fortune -= 1
            steps += 1

        if fortune == 0:
            counts["0"] += 1
            step_counts.append(steps)
        elif fortune == 6:
            counts["6"] += 1
            step_counts.append(steps)
        else:
            counts["timeout"] += 1
            step_counts.append(steps)

    total_absorbed = counts["0"] + counts["6"]
    prob_ruin = counts["0"] / n_trials
    prob_goal = counts["6"] / n_trials
    mean_steps = float(np.mean(step_counts))
    std_steps  = float(np.std(step_counts))

    return {
        "prob_ruin": prob_ruin,
        "prob_goal": prob_goal,
        "mean_steps": mean_steps,
        "std_steps": std_steps,
        "absorption_counts": dict(counts),
        "n_trials": n_trials,
        "start": start,
        "p": p,
    }


def compare_analytical_vs_simulation(
    analytical: dict,
    sim: dict,
    verbose: bool = True,
) -> dict:
    """
    Side-by-side comparison of analytical and Monte Carlo results.

    Parameters
    ----------
    analytical : output dict from absorbing_chain.full_analysis()
    sim        : output dict from simulate_gambler()

    Returns
    -------
    dict with absolute and relative errors
    """
    a_ruin  = analytical["prob_ruin"]
    a_goal  = analytical["prob_goal"]
    a_steps = analytical["exp_steps"]

    s_ruin  = sim["prob_ruin"]
    s_goal  = sim["prob_goal"]
    s_steps = sim["mean_steps"]

    err_ruin  = abs(a_ruin  - s_ruin)
    err_goal  = abs(a_goal  - s_goal)
    err_steps = abs(a_steps - s_steps)

    rel_err_ruin  = err_ruin  / a_ruin  if a_ruin  > 0 else float("nan")
    rel_err_goal  = err_goal  / a_goal  if a_goal  > 0 else float("nan")
    rel_err_steps = err_steps / a_steps if a_steps > 0 else float("nan")

    if verbose:
        n = sim["n_trials"]
        s = analytical["start_state"]
        p = analytical["p"]
        print(f"\n{'='*65}")
        print(f"  Analytical vs Monte Carlo (n={n:,}, start={s}, p={p})")
        print(f"{'='*65}")
        print(f"  {'Quantity':<35} {'Analytic':>10} {'MC Est.':>10} {'|Δ|':>10}")
        print(f"  {'-'*65}")
        print(f"  {'P(ruin | start='+str(s)+')':<35} {a_ruin:>10.6f} {s_ruin:>10.6f} {err_ruin:>10.6f}")
        print(f"  {'P(goal | start='+str(s)+')':<35} {a_goal:>10.6f} {s_goal:>10.6f} {err_goal:>10.6f}")
        print(f"  {'E[T | start='+str(s)+']':<35} {a_steps:>10.4f} {s_steps:>10.4f} {err_steps:>10.4f}")
        print(f"{'='*65}")

    return {
        "err_prob_ruin": err_ruin,
        "err_prob_goal": err_goal,
        "err_expected_steps": err_steps,
        "rel_err_prob_ruin": rel_err_ruin,
        "rel_err_prob_goal": rel_err_goal,
        "rel_err_expected_steps": rel_err_steps,
    }


def sensitivity_analysis(
    p: float = 0.5,
    n_trials: int = 50_000,
    verbose: bool = True,
) -> list:
    """
    Extension E5: sensitivity of expected absorption time w.r.t. initial fortune.

    Computes expected absorption time for each initial state in {1,2,3,4,5}
    using both analytical and simulation approaches.
    """
    from markov.absorbing_chain import full_analysis

    rows = []
    if verbose:
        print(f"\n  Sensitivity: E[T | start=i] for i=1..5  (p={p})")
        print(f"  {'State':>6} {'Analytic':>12} {'MC Mean':>12} {'|Δ|':>10}")
        print("  " + "-"*44)

    for s in range(1, 6):
        res_a = full_analysis(p=p, start_state=s, verbose=False)
        res_s = simulate_gambler(start=s, p=p, n_trials=n_trials, seed=s * 100)
        err = abs(res_a["exp_steps"] - res_s["mean_steps"])
        row = {
            "start": s,
            "analytic_steps": res_a["exp_steps"],
            "mc_steps": res_s["mean_steps"],
            "error": err,
        }
        rows.append(row)
        if verbose:
            print(f"  {s:>6} {res_a['exp_steps']:>12.4f} {res_s['mean_steps']:>12.4f} {err:>10.4f}")

    return rows
