"""Smallest SHARED network for several skills at once (asked for by `growth`
on the board). Three inputs a, b, c; one output node per skill; the hidden
nodes are shared. Same model as yardstick.py: hidden nodes act as on/off
switches, so each answer is 'best found' for on/off hidden nodes, and the
lower bounds below are exact only within that model (a network using the
in-between values of its hidden nodes is not ruled out).

For k hidden nodes: every pattern the first hidden node can make from the
inputs, every pattern the second can make from inputs and the first, ...; then
each output node is tested exactly (exact LP) for whether it can answer its
skill correctly from the inputs and all hidden nodes."""
import itertools, json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import yardstick as Y
from yardstick import cube, catalogue, separable

n = 3
pts = cube(n)


def table(rule):
    return [1 if rule(*[(p + 1) // 2 for p in pt]) else -1 for pt in pts]


SKILLS = {
    "same_ab": table(lambda a, b, c: a == b),
    "same_bc": table(lambda a, b, c: b == c),
    "same_ac": table(lambda a, b, c: a == c),
    "parity3": table(lambda a, b, c: (a + b + c) % 2 == 1),
    "and_then_or3": table(lambda a, b, c: (a and b) or c),
}


def all_separable(F, ys):
    return all(separable(F, y) is not None for y in ys)


def min_shared(names, kmax=3):
    ys = [SKILLS[k] for k in names]
    if all_separable(pts, ys):
        return 0, 1
    # k = 1
    found = 0
    for p1 in catalogue(pts):
        F1 = [tuple(p) + (p1[i],) for i, p in enumerate(pts)]
        if all_separable(F1, ys):
            found += 1
    if found:
        return 1, found
    if kmax < 2:
        return None, 0
    found = 0
    for p1 in catalogue(pts):
        F1 = [tuple(p) + (p1[i],) for i, p in enumerate(pts)]
        for p2 in catalogue(F1):
            F2 = [F1[i] + (p2[i],) for i in range(len(pts))]
            if all_separable(F2, ys):
                found += 1
    if found:
        return 2, found
    if kmax < 3:
        return None, 0
    found = 0
    for p1 in catalogue(pts):
        F1 = [tuple(p) + (p1[i],) for i, p in enumerate(pts)]
        for p2 in catalogue(F1):
            F2 = [F1[i] + (p2[i],) for i in range(len(pts))]
            for p3 in catalogue(F2):
                F3 = [F2[i] + (p3[i],) for i in range(len(pts))]
                if all_separable(F3, ys):
                    return 3, 1
    return None, 0


if __name__ == "__main__":
    out = {}
    t0 = time.time()
    names = list(SKILLS)
    sets = [("same_ab",), ("same_ab", "same_bc"), ("same_ab", "same_ac"), ("same_ab", "parity3"),
            ("same_ab", "same_bc", "same_ac"), ("same_ab", "same_bc", "parity3"),
            ("same_ab", "same_bc", "same_ac", "parity3"), ("and_then_or3", "same_ab"),
            ("and_then_or3", "same_ab", "same_bc", "same_ac", "parity3")]
    for s in sets:
        k, count = min_shared(s, kmax=2)
        out["+".join(s)] = {"min_shared_hidden": k, "layouts_found_at_that_size": count}
        print(s, out["+".join(s)], round(time.time() - t0), flush=True)
        json.dump(out, open(HERE / "multi_yardstick.json", "w"), indent=1)
