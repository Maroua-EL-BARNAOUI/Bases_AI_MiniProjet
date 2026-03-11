"""
Absorbing Markov Chain — Gambler's Ruin Problem.

States: {0, 1, 2, 3, 4, 5, 6}
Absorbing states: 0 (ruin) and 6 (goal)
Transient states: {1, 2, 3, 4, 5}

At each step, the gambler wins 1 unit (probability p) or loses 1 unit (probability q = 1-p).

Canonical form:
    P = [ I  0 ]
        [ R  Q ]

where:
  I, 0 are (2x2) identity and zero blocks for absorbing states
  R    is (5x2) matrix of transition probabilities from transient to absorbing states
  Q    is (5x5) matrix of transitions among transient states

Fundamental matrix: N = (I - Q)^{-1}
  N[i,j] = expected number of times the chain visits transient state j before absorption,
            starting from transient state i.

Absorption probabilities: B = N * R
  B[i, k] = probability of being absorbed in absorbing state k starting from transient state i.

Expected steps to absorption: t = N * 1  (column vector of ones)
  t[i] = expected number of steps before absorption starting from transient state i.
"""

import numpy as np


# Default: fair coin (symmetric random walk)
DEFAULT_P = 0.5


def build_transition_matrix(p: float = DEFAULT_P) -> np.ndarray:
    """
    Build the 7x7 transition matrix P for the Gambler's Ruin on states {0..6}.

    State ordering: [0, 1, 2, 3, 4, 5, 6]
    """
    q = 1.0 - p
    n_states = 7
    P = np.zeros((n_states, n_states))

    # Absorbing states: 0 and 6
    P[0, 0] = 1.0
    P[6, 6] = 1.0

    # Transient states: 1..5
    for i in range(1, 6):
        P[i, i - 1] = q   # lose
        P[i, i + 1] = p   # win

    return P


def canonical_form(p: float = DEFAULT_P):
    """
    Reorder states into canonical form:
        absorbing first: [0, 6], then transient: [1, 2, 3, 4, 5]

    Returns
    -------
    P_canon : (7x7) full matrix in canonical ordering
    Q       : (5x5) transient-to-transient submatrix
    R       : (5x2) transient-to-absorbing submatrix
    state_order : list showing the reordering [0, 6, 1, 2, 3, 4, 5]
    """
    P = build_transition_matrix(p)

    # Reorder: absorbing states first
    absorbing = [0, 6]
    transient = [1, 2, 3, 4, 5]
    order = absorbing + transient  # [0, 6, 1, 2, 3, 4, 5]

    # Build reordered matrix
    P_canon = P[np.ix_(order, order)]

    n_abs = len(absorbing)    # 2
    n_trans = len(transient)  # 5

    # I block: P_canon[0:n_abs, 0:n_abs]  (should be identity)
    # 0 block: P_canon[0:n_abs, n_abs:]   (should be zeros)
    # R block: transitions from transient to absorbing
    R = P_canon[n_abs:, :n_abs]
    # Q block: transitions among transient states
    Q = P_canon[n_abs:, n_abs:]

    return P_canon, Q, R, order


def fundamental_matrix(p: float = DEFAULT_P) -> np.ndarray:
    """
    Compute N = (I - Q)^{-1}, the fundamental matrix.
    N[i,j] = expected visits to transient state j starting from transient state i.
    """
    _, Q, _, _ = canonical_form(p)
    I = np.eye(Q.shape[0])
    N = np.linalg.inv(I - Q)
    return N


def absorption_probabilities(p: float = DEFAULT_P) -> np.ndarray:
    """
    Compute B = N * R  (5x2 matrix).
    B[i, 0] = P(absorbed in state 0 | start in transient state i+1)
    B[i, 1] = P(absorbed in state 6 | start in transient state i+1)
    """
    _, Q, R, _ = canonical_form(p)
    N = fundamental_matrix(p)
    B = N @ R
    return B


def expected_steps(p: float = DEFAULT_P) -> np.ndarray:
    """
    Compute t = N * 1 (vector).
    t[i] = expected number of steps before absorption, starting from transient state i+1.
    """
    N = fundamental_matrix(p)
    ones = np.ones((N.shape[0], 1))
    t = N @ ones
    return t.flatten()


def full_analysis(p: float = DEFAULT_P, start_state: int = 2, verbose: bool = True) -> dict:
    """
    Complete analytical solution for the Gambler's Ruin.

    Parameters
    ----------
    p           : probability of winning each round
    start_state : initial fortune (must be in {1,2,3,4,5})
    verbose     : print formatted results

    Returns
    -------
    dict with keys: P, P_canon, Q, R, N, B, t
    """
    assert start_state in range(1, 6), "start_state must be transient (1–5)"

    P = build_transition_matrix(p)
    P_canon, Q, R, order = canonical_form(p)
    N = fundamental_matrix(p)
    B = absorption_probabilities(p)
    t = expected_steps(p)

    transient_states = [1, 2, 3, 4, 5]
    idx = transient_states.index(start_state)  # index in transient list

    prob_ruin   = B[idx, 0]   # absorbed in state 0
    prob_goal   = B[idx, 1]   # absorbed in state 6
    exp_steps   = t[idx]

    if verbose:
        q = 1 - p
        print("\n" + "="*65)
        print(f"  GAMBLER'S RUIN — Analytical Solution  (p={p}, q={q})")
        print("="*65)

        print("\n── Transition Matrix P (states 0..6) ──")
        _print_matrix(P, list(range(7)), list(range(7)))

        print(f"\n── Canonical form (order: {order}) ──")
        print("\n  Q (transient → transient):")
        _print_matrix(Q, transient_states, transient_states)

        print("\n  R (transient → absorbing [0, 6]):")
        _print_matrix(R, transient_states, [0, 6])

        print("\n── Fundamental Matrix N = (I–Q)⁻¹ ──")
        _print_matrix(N, transient_states, transient_states)

        print("\n── Absorption Probabilities B = N·R ──")
        _print_matrix(B, transient_states, [0, 6])

        print("\n── Expected Steps to Absorption t = N·1 ──")
        for i, s in enumerate(transient_states):
            print(f"   E[T | start={s}] = {t[i]:.4f}")

        print(f"\n── Results for start_state = {start_state} ──")
        print(f"   P(absorbed in 0  | start={start_state}) = {prob_ruin:.6f}")
        print(f"   P(absorbed in 6  | start={start_state}) = {prob_goal:.6f}")
        print(f"   E[steps to absorption | start={start_state}] = {exp_steps:.4f}")
        print("="*65)

    return {
        "P": P,
        "P_canon": P_canon,
        "Q": Q,
        "R": R,
        "N": N,
        "B": B,
        "t": t,
        "prob_ruin": prob_ruin,
        "prob_goal": prob_goal,
        "exp_steps": exp_steps,
        "start_state": start_state,
        "p": p,
    }


def _print_matrix(M, row_labels, col_labels, fmt=".4f"):
    """Helper: pretty-print a matrix with row/column labels."""
    col_w = 9
    header = " " * 5 + "".join(f"{str(c):>{col_w}}" for c in col_labels)
    print(header)
    for i, row in enumerate(M):
        row_str = f"  {str(row_labels[i]):>2}  " + "".join(f"{v:{col_w}{fmt}}" for v in row)
        print(row_str)
