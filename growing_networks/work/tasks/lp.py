"""A tiny exact linear-programming feasibility test (no scipy in this
environment). Uses rational arithmetic, so "infeasible" is a proof, not a
rounding accident.

feasible_ge(A, b): is there a vector x (any sign) with A x >= b ?
Returns a list of Fractions (a solution) or None (proof that none exists).
"""

from __future__ import annotations

from fractions import Fraction


def feasible_ge(A, b):
    m = len(A)
    n = len(A[0]) if m else 0
    # x = xp - xm, A x - s = b, s >= 0. Rows with b < 0 are flipped so rhs >= 0.
    # Columns: xp (n), xm (n), s (m), artificial (m).
    rows = []
    rhs = []
    for i in range(m):
        r = [Fraction(v) for v in A[i]] + [-Fraction(v) for v in A[i]]
        sl = [Fraction(0)] * m
        sl[i] = Fraction(-1)
        r = r + sl
        bi = Fraction(b[i])
        if bi < 0:
            r = [-v for v in r]
            bi = -bi
        rows.append(r)
        rhs.append(bi)
    ncol = 2 * n + m
    # artificial variables for every row (simple and safe)
    T = []
    for i in range(m):
        art = [Fraction(0)] * m
        art[i] = Fraction(1)
        T.append(rows[i] + art + [rhs[i]])
    basis = [ncol + i for i in range(m)]
    # objective: minimise sum of artificials -> reduced cost row
    cost = [Fraction(0)] * (ncol + m + 1)
    for i in range(m):
        for j in range(ncol + m + 1):
            if j < ncol or j == ncol + m:
                cost[j] -= T[i][j]
    # cost[j] for j<ncol: -(sum column); cost[-1]: -sum rhs (negative objective)
    total = ncol + m
    while True:
        # Bland's rule: lowest-index column with negative reduced cost
        enter = -1
        for j in range(total):
            if cost[j] < 0:
                enter = j
                break
        if enter < 0:
            break
        # ratio test (Bland: lowest basis index on ties)
        best = None
        leave = -1
        for i in range(m):
            a = T[i][enter]
            if a > 0:
                ratio = T[i][total] / a
                if best is None or ratio < best or (ratio == best and basis[i] < basis[leave]):
                    best = ratio
                    leave = i
        if leave < 0:
            break  # cannot happen for a phase-1 problem
        piv = T[leave][enter]
        T[leave] = [v / piv for v in T[leave]]
        for i in range(m):
            if i != leave and T[i][enter] != 0:
                f = T[i][enter]
                T[i] = [vi - f * vl for vi, vl in zip(T[i], T[leave])]
        f = cost[enter]
        cost = [c - f * vl for c, vl in zip(cost, T[leave])]
        basis[leave] = enter
    if -cost[total] != 0:   # minimum sum of artificials > 0: infeasible
        return None
    sol = [Fraction(0)] * (2 * n + m)
    for i, bcol in enumerate(basis):
        if bcol < 2 * n + m:
            sol[bcol] = T[i][total]
    return [sol[j] - sol[n + j] for j in range(n)]
