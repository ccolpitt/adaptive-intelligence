"""The task pool for the schedule experiments: functions of three inputs (a, b, c) that depend on
one input, or on a pair of inputs, plus four that depend on all three. A task is the number of its
truth table (bit k = the answer on row k; rows ordered FFF, FFT, FTF, ... TTT, as core
tasks.boolean_function). 40 distinct tasks."""
import itertools
import numpy as np

N_IN = 3
ROWS = list(itertools.product((False, True), repeat=3))
FN2 = {1: "nor", 2: "!a&b", 4: "a&!b", 6: "xor", 7: "nand", 8: "and", 9: "same", 11: "!a|b", 13: "a|!b", 14: "or"}
PAIRS = [(0, 1), (0, 2), (1, 2)]
LET = "abc"


def number_of(f):
    return sum(1 << k for k, r in enumerate(ROWS) if f(*r))


def _build():
    pool = {}
    for pi, (i, j) in enumerate(PAIRS):
        for code, nm in FN2.items():
            f = lambda *r, i=i, j=j, code=code: bool((code >> (2 * r[i] + r[j])) & 1)
            pool[number_of(f)] = f"{nm}({LET[i]},{LET[j]})"
    for i in range(3):
        pool[number_of(lambda *r, i=i: r[i])] = f"copy {LET[i]}"
        pool[number_of(lambda *r, i=i: not r[i])] = f"not {LET[i]}"
    pool[number_of(lambda a, b, c: a ^ b ^ c)] = "parity3"
    pool[number_of(lambda a, b, c: a + b + c >= 2)] = "majority3"
    pool[number_of(lambda a, b, c: (a and b) or c)] = "(a&b)|c"
    pool[number_of(lambda a, b, c: (a or b) and c)] = "(a|b)&c"
    return pool


NAMES = _build()                     # number -> plain name
POOL = sorted(NAMES)


def bits(number):
    return np.array([(number >> k) & 1 for k in range(8)], bool)


def distance(a, b):
    """How far apart two tasks are: the number of the 8 questions on which their answers differ,
    counting an answer and its opposite as the same (so a task and its negation are at distance 0)."""
    h = int((bits(a) != bits(b)).sum())
    return min(h, 8 - h)


# ---- sequences
HARD = [n for n in POOL if NAMES[n].startswith(("xor", "same", "parity"))]      # need a hidden node alone
EASY = [n for n in POOL if n not in HARD]


def draw_set(rng, K):
    """K distinct tasks, about half hard (K // 2 of the 7 that need a hidden node), the rest easy."""
    k = K // 2
    h = [int(x) for x in rng.choice(HARD, k, replace=False)]
    e = [int(x) for x in rng.choice(EASY, K - k, replace=False)]
    return h, e


def order_random(rng, h, e):
    s = h + e
    return tuple(int(s[i]) for i in rng.permutation(len(s)))


def order_easy_first(rng, h, e):
    e = [e[i] for i in rng.permutation(len(e))]
    h = [h[i] for i in rng.permutation(len(h))]
    return tuple(e + h)


def order_hard_first(rng, h, e):
    return tuple([h[i] for i in rng.permutation(len(h))] + [e[i] for i in rng.permutation(len(e))])


def order_chain(rng, tasks, near):
    """Start from a random task; always go next to the nearest (near=True) or farthest unused one."""
    left = [int(t) for t in tasks]
    cur = left.pop(int(rng.integers(len(left))))
    out = [cur]
    while left:
        d = [distance(cur, t) for t in left]
        best = min(d) if near else max(d)
        cands = [t for t, x in zip(left, d) if x == best]
        cur = cands[int(rng.integers(len(cands)))]
        left.remove(cur)
        out.append(cur)
    return tuple(out)


def adjacent_distance(seq):
    """Mean distance between neighbouring tasks in a sequence."""
    return float(np.mean([distance(a, b) for a, b in zip(seq, seq[1:])])) if len(seq) > 1 else 0.0
