"""The yardstick: the smallest network of the core kind that answers every
question of a true/false task correctly.

Model. A network of the core kind has input nodes, hidden nodes (tanh), and
one output node (tanh). A connection may run from any earlier node to any
later node, so inputs may connect straight to the output and a hidden node
may feed a later hidden node. Every non-input node has a free bias (biases
are not counted as connections). A question is answered correctly when the
output is above zero exactly when the answer is True (the signed
representation; the answer for "0.0" counts as False, and a margin is always
demanded so this never matters).

What is proven and how.
- 0 hidden nodes: the task is one linear split of the inputs. Decided
  exactly with exact rational linear programming (lp.py), per subset of
  inputs, so both "possible" and "impossible" are proofs.
- 1 hidden node (lower bound): a hidden node is tanh(u.x + c), a strictly
  increasing function of one linear form of the inputs. Whatever u and c are,
  its value orders the input patterns in one of finitely many weak orders.
  For each such order we ask an exact LP whether ANY increasing assignment of
  hidden values (relaxing "tanh of a linear form" to "any increasing values")
  plus any direct connections can answer every question. If every order is
  infeasible, no network with one hidden node exists. This is a proof, and it
  covers analog hidden values, not just threshold ones.
- Upper bounds: an explicit network with weights is built, loaded into the
  core `Network`, and scored with the core evaluator. Every network in the
  table is verified that way for every function.
- 2 hidden nodes and connection counts for them: found by exhaustive search
  over networks whose hidden nodes saturate (act like on/off switches), so
  "fewest connections" there is the best found, not a proof against networks
  that use the hidden nodes' in-between values.

Symmetry. Renaming inputs, flipping an input's meaning, or flipping the
answer changes no node and no connection, only signs and positions. So the
search runs once per class of functions that map onto each other under those
changes, and the verified network for every other function is the mapped one.
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from itertools import combinations, permutations, product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from lp import feasible_ge  # noqa: E402


def cube(n):
    return list(product((-1, 1), repeat=n))     # same row order as tasks.boolean_function


# ---------------------------------------------------------------- separability
_sep_cache = {}


def separable(F, y):
    """Exact: is there (w, b) with y_i (w.F_i + b) >= 1 for all i? Returns
    (w..., b) as Fractions or None. F: list of feature tuples, y: +-1 list."""
    key = (tuple(F), tuple(y))
    if key in _sep_cache:
        return _sep_cache[key]
    A = [[yi * v for v in f] + [yi] for yi, f in zip(y, F)]
    r = feasible_ge(A, [1] * len(y))
    _sep_cache[key] = r
    return r


def columns(F, cols):
    return [tuple(f[c] for c in cols) for f in F]


def min_support(F, y, allowed=None):
    """Smallest subset of feature columns that suffices to separate y. Returns
    (cols, solution over those cols + bias) or None."""
    d = len(F[0])
    allowed = list(range(d)) if allowed is None else list(allowed)
    for size in range(len(allowed) + 1):
        for cols in combinations(allowed, size):
            r = separable(columns(F, cols), y)
            if r is not None:
                return cols, r
    return None


# ------------------------------------------------------------------ symmetry
def table_of(n, number):
    return tuple(1 if (number >> k) & 1 else -1 for k in range(2 ** n))


def number_of(table):
    return sum(1 << k for k, v in enumerate(table) if v > 0)


def transforms(n):
    pts = cube(n)
    index = {p: k for k, p in enumerate(pts)}
    for perm in permutations(range(n)):
        for signs in product((1, -1), repeat=n):
            for neg in (False, True):
                yield perm, signs, neg


def apply_transform(n, table, perm, signs, neg):
    """f'(x') = (not) f(x) where x_j = signs[j] * x'_{perm[j]}."""
    pts = cube(n)
    index = {p: k for k, p in enumerate(pts)}
    out = []
    for xp in pts:
        x = tuple(signs[j] * xp[perm[j]] for j in range(n))
        v = table[index[x]]
        out.append(-v if neg else v)
    return tuple(out)


def classes(n):
    """{representative number: {member number: (perm, signs, neg)}}"""
    seen = {}
    result = {}
    for number in range(2 ** (2 ** n)):
        if number in seen:
            continue
        t = table_of(n, number)
        members = {}
        for perm, signs, neg in transforms(n):
            m = number_of(apply_transform(n, t, perm, signs, neg))
            if m not in members:
                members[m] = (perm, signs, neg)
        for m in members:
            seen[m] = number
        result[number] = members
    return result


# -------------------------------------------------- network specs (plain data)
# spec = {"n": n, "hidden": [{"w_in": {i: w}, "w_hid": {j: w}, "bias": c}],
#         "out": {"w_in": {i: w}, "w_hid": {j: w}, "bias": b}}
def spec_counts(spec):
    c = sum(len(h["w_in"]) + len(h["w_hid"]) for h in spec["hidden"])
    c += len(spec["out"]["w_in"]) + len(spec["out"]["w_hid"])
    return {"hidden": len(spec["hidden"]), "connections": c}


def map_spec(spec, perm, signs, neg):
    """The network for the transformed function: input j of the original is
    wired to input perm[j] of the new one, with sign signs[j]."""
    def mi(d):
        return {perm[j]: float(signs[j] * w) for j, w in d.items()}
    new = {"n": spec["n"], "hidden": [], "out": None}
    for h in spec["hidden"]:
        new["hidden"].append({"w_in": mi(h["w_in"]), "w_hid": dict(h["w_hid"]), "bias": h["bias"]})
    o = spec["out"]
    s = -1.0 if neg else 1.0
    new["out"] = {"w_in": {k: s * v for k, v in mi(o["w_in"]).items()},
                  "w_hid": {k: s * v for k, v in o["w_hid"].items()}, "bias": s * o["bias"]}
    return new


def build_network(spec):
    from growing_networks.core.network import Network
    n = spec["n"]
    net = Network(n, 1, hidden_squash="tanh", output_squash="tanh")
    ins = net.input_ids
    out = net.output_ids[0]
    hid = []
    for h in spec["hidden"]:
        hid.append(net.add_node(bias=h["bias"]))
    for k, h in enumerate(spec["hidden"]):
        for i, w in h["w_in"].items():
            net.add_connection(ins[i], hid[k], w)
        for j, w in h["w_hid"].items():
            net.add_connection(hid[j], hid[k], w)
    for i, w in spec["out"]["w_in"].items():
        net.add_connection(ins[i], out, w)
    for j, w in spec["out"]["w_hid"].items():
        net.add_connection(hid[j], out, w)
    net.bias[net.index(out)] = spec["out"]["bias"]
    return net


def verify(spec, n, number):
    from growing_networks.core import evaluator, representations, tasks
    net = build_network(spec)
    task = tasks.boolean_function(n, number)
    s = evaluator.score(net, task, representations.SIGNED)
    return s["mastered"], net


# ------------------------------------------------------------ the search
ALPHA = 30.0     # makes a hidden node act as an on/off switch


def f2(x):
    return float(x)


def solve_k0(n, y):
    """Exact. Returns spec and proof text, or None if no linear split exists."""
    F = cube(n)
    r = min_support(F, y)
    if r is None:
        return None
    cols, sol = r
    spec = {"n": n, "hidden": [], "out": {"w_in": {c: f2(sol[k]) for k, c in enumerate(cols)},
                                         "w_hid": {}, "bias": f2(sol[-1])}}
    return spec


def pattern_catalogue(F, label_sets=None):
    """All labelings of the 2^n rows that can be produced by ONE threshold
    node over the feature columns of F. {labeling: (cols, solution)} with the
    smallest support for each."""
    out = {}
    m = len(F)
    for y in product((-1, 1), repeat=m):
        if len(set(y)) == 1:
            continue
        r = min_support(F, list(y))
        if r is not None:
            out[y] = r
    return out


_cat_cache = {}


def catalogue(F):
    key = tuple(F)
    if key not in _cat_cache:
        _cat_cache[key] = pattern_catalogue(F)
    return _cat_cache[key]


def threshold_node(n_in_cols_vals, cols, sol, hidden_offset=None):
    pass


def weak_orders(n, S):
    """Distinct weak orders of the cube rows induced by u.x with u supported
    on S (u integer in -4..4). Returns {rank tuple: u}."""
    pts = cube(n)
    seen = {}
    for u in product(range(-4, 5), repeat=len(S)):
        if not any(u):
            continue
        vals = [sum(ui * p[j] for ui, j in zip(u, S)) for p in pts]
        ds = sorted(set(vals))
        rank = tuple(ds.index(v) for v in vals)
        if rank not in seen or sum(map(abs, u)) < sum(map(abs, seen[rank])):
            seen[rank] = u
    return seen


def relaxed_feasible(n, y, S, T, rank):
    """Exact LP. Is there any answer rule  sign(w_T.x + b + g(rank(x)))  with
    g non-decreasing in the rank (any shape) that gets every question right?"""
    pts = cube(n)
    K = max(rank) + 1
    nv = len(T) + 1 + K                 # w_T, b, g_0..g_{K-1}
    A, bvec = [], []
    for p, yi, r in zip(pts, y, rank):
        row = [yi * p[j] for j in T] + [yi] + [0] * K
        row[len(T) + 1 + r] = yi
        A.append(row)
        bvec.append(1)
    for k in range(K - 1):
        row = [0] * nv
        row[len(T) + 1 + k] = -1
        row[len(T) + 1 + k + 1] = 1
        A.append(row)
        bvec.append(0)
    return feasible_ge(A, bvec) is not None


_order_cache = {}


def orders_for(n, S):
    key = (n, S)
    if key not in _order_cache:
        _order_cache[key] = weak_orders(n, S)
    return _order_cache[key]


def k1_relaxation(n, y):
    """Is ONE hidden node (any analog behaviour) enough? Returns a dict of
    topology -> bool (feasible in the relaxation), for every (S, T)."""
    res = {}
    inputs = range(n)
    for sizeS in range(1, n + 1):
        for S in combinations(inputs, sizeS):
            orders = orders_for(n, S)
            for sizeT in range(0, n + 1):
                for T in combinations(inputs, sizeT):
                    feas = [u for rank, u in orders.items()
                            if relaxed_feasible(n, y, S, T, rank)]
                    res[(S, T)] = feas
    return res


def solve_k1_threshold(n, y, relax):
    """Cheapest 1-hidden network (hidden node saturating) found, by cost."""
    pts = cube(n)
    best = None
    tried = sorted(relax.keys(), key=lambda st: len(st[0]) + len(st[1]) + 1)
    cat = {}
    for S in {st[0] for st in tried}:
        cat[S] = catalogue(columns(pts, S))
    for (S, T) in tried:
        cost = len(S) + len(T) + 1
        if best is not None and cost >= best[0]:
            break
        if not relax[(S, T)]:
            continue
        for pat, (cols, sol) in cat[S].items():
            # the hidden node uses exactly the columns the pattern needs inside S
            F = [tuple(p[j] for j in T) + (pat[k],) for k, p in enumerate(pts)]
            r = separable(F, y)
            if r is None:
                continue
            hcols = [S[c] for c in cols]
            c_h = len(hcols)
            if c_h + len(T) + 1 >= (best[0] if best else 10 ** 9):
                continue
            spec = {"n": n,
                    "hidden": [{"w_in": {j: ALPHA * f2(sol[k]) for k, j in enumerate(hcols)},
                                "w_hid": {}, "bias": ALPHA * f2(sol[-1])}],
                    "out": {"w_in": {j: f2(r[k]) for k, j in enumerate(T)},
                            "w_hid": {0: f2(r[len(T)])}, "bias": f2(r[-1])}}
            best = (c_h + len(T) + 1, spec)
    return best


def solve_k2_threshold(n, y, max_cost=None):
    """Cheapest 2-hidden network (both hidden nodes saturating): hidden 1 sees
    inputs, hidden 2 sees inputs and hidden 1, output sees everything."""
    pts = cube(n)
    cat1 = catalogue(pts)
    best = None
    for p1, (cols1, sol1) in cat1.items():
        F1 = [tuple(p) + (p1[k],) for k, p in enumerate(pts)]        # inputs + hidden 1
        cat2 = catalogue(F1)
        for p2, (cols2, sol2) in cat2.items():
            F2 = [F1[k] + (p2[k],) for k in range(len(pts))]
            if separable(F2, y) is None:
                continue
            # cost of the cheapest way to wire it
            c1, c2 = len(cols1), len(cols2)
            base = c1 + c2
            if best is not None and base + 1 >= best[0]:
                continue
            r = min_support(F2, y)
            cost = base + len(r[0])
            if best is None or cost < best[0]:
                ocols, osol = r
                spec = {"n": n, "hidden": [], "out": {}}
                spec["hidden"].append({"w_in": {j: ALPHA * f2(sol1[k]) for k, j in enumerate(cols1)},
                                       "w_hid": {}, "bias": ALPHA * f2(sol1[-1])})
                w_in, w_hid = {}, {}
                for k, c in enumerate(cols2):
                    (w_in if c < n else w_hid)[c if c < n else 0] = ALPHA * f2(sol2[k])
                spec["hidden"].append({"w_in": w_in, "w_hid": w_hid, "bias": ALPHA * f2(sol2[-1])})
                o_in, o_hid = {}, {}
                for k, c in enumerate(ocols):
                    if c < n:
                        o_in[c] = f2(osol[k])
                    else:
                        o_hid[c - n] = f2(osol[k])
                spec["out"] = {"w_in": o_in, "w_hid": o_hid, "bias": f2(osol[-1])}
                best = (cost, spec)
    return best


def solve_class(n, number):
    y = list(table_of(n, number))
    info = {"rep": number}
    if len(set(y)) == 1:
        spec = {"n": n, "hidden": [], "out": {"w_in": {}, "w_hid": {}, "bias": float(y[0])}}
        info.update(hidden=0, connections=0, hidden_status="proven", connections_status="proven",
                    how="constant answer: bias only")
        return info, spec
    s0 = solve_k0(n, y)
    if s0 is not None:
        c = spec_counts(s0)["connections"]
        info.update(hidden=0, connections=c, hidden_status="proven", connections_status="proven",
                    how="one line splits it (exact LP over every subset of inputs); every input it "
                        "depends on needs at least one connection, so connections is also a minimum")
        return info, s0
    relax = k1_relaxation(n, y)
    any_feasible = [st for st, v in relax.items() if v]
    info["one_hidden_possible_in_relaxation"] = bool(any_feasible)
    if any_feasible:
        b1 = solve_k1_threshold(n, y, relax)
        if b1 is not None:
            cost, spec = b1
            cheaper_all_infeasible = all(
                (not v) for st, v in relax.items() if len(st[0]) + len(st[1]) + 1 < cost)
            info.update(hidden=1, connections=cost, hidden_status="proven",
                        connections_status=("proven among 1-hidden-node networks (every cheaper layout "
                                            "fails the exact relaxation test)" if cheaper_all_infeasible
                                            else "best found among 1-hidden-node networks"),
                        how="0 hidden impossible (exact LP); 1 hidden found; "
                            "network verified by the core evaluator")
            return info, spec
        info["note"] = "1 hidden allowed by relaxation but no saturating network found"
    b2 = solve_k2_threshold(n, y)
    if b2 is None:
        return dict(info, hidden=None, connections=None, hidden_status="not found"), None
    cost, spec = b2
    info.update(hidden=2, connections=cost,
                hidden_status=("proven" if not any_feasible else "best found"),
                connections_status="best found among 2-hidden-node networks with on/off hidden nodes",
                how=("1 hidden impossible (exact test over every ordering a hidden node can impose); "
                     "2 hidden found and verified by the core evaluator") if not any_feasible else
                    "1 hidden not found; 2 hidden found")
    return info, spec


def main():
    out = {"model": __doc__, "n": {}}
    for n in (1, 2, 3):
        cl = classes(n)
        table = {}
        class_info = {}
        for rep, members in cl.items():
            info, spec = solve_class(n, rep)
            class_info[rep] = (info, spec, members)
            print(n, rep, {k: v for k, v in info.items() if k in ("hidden", "connections")}, len(members), flush=True)
        for rep, (info, spec, members) in class_info.items():
            for m, (perm, signs, neg) in members.items():
                sp = map_spec(spec, perm, signs, neg)
                ok, net = verify(sp, n, m)
                assert ok, (n, rep, m)
                got = spec_counts(sp)
                assert got["hidden"] == info["hidden"] and got["connections"] == info["connections"]
                table[m] = {"function": m, "truth_table_answers": [bool(v > 0) for v in table_of(n, m)],
                            "class": rep, "hidden": info["hidden"], "connections": info["connections"],
                            "hidden_status": info["hidden_status"],
                            "connections_status": info["connections_status"], "verified_by_core": True,
                            "network": build_network(sp).to_dict()}
        out["n"][str(n)] = {"classes": len(cl), "functions": table}
    path = HERE / "smallest_networks.json"
    path.write_text(json.dumps(out, indent=1))
    print("written", path)


if __name__ == "__main__":
    main()
