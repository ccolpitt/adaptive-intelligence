"""Round two task sequences: related (a later task is a function of an earlier one) and unrelated."""
import itertools
import numpy as np


def num(n_in, f):
    """Function number of f(*bools), core row order (first input changes slowest)."""
    n = 0
    for k, row in enumerate(itertools.product((False, True), repeat=n_in)):
        if f(*row):
            n |= 1 << k
    return n


FN2 = {'and': lambda a, b: a and b, 'or': lambda a, b: a or b, 'nand': lambda a, b: not (a and b),
       'same': lambda a, b: a == b, 'xor': lambda a, b: a != b, 'a&!b': lambda a, b: a and not b,
       '!a|b': lambda a, b: (not a) or b, 'nor': lambda a, b: not (a or b)}
COMB = {'AND': lambda p, c: p and c, 'OR': lambda p, c: p or c, 'XOR': lambda p, c: p != c}


def _extra(n_in):
    return (lambda *r: r[2]) if n_in == 3 else (lambda *r: r[2] and r[3])


def related_pair(rng, n_in, names=None):
    nm = list(FN2) if names is None else list(names)
    fn = nm[rng.integers(len(nm))]
    f = FN2[fn]
    op = ['AND', 'OR', 'XOR', 'NOT'][rng.integers(4)]
    ex = _extra(n_in)
    first = num(n_in, lambda *r: f(r[0], r[1]))
    if op == 'NOT':
        second = num(n_in, lambda *r: not f(r[0], r[1]))
    else:
        second = num(n_in, lambda *r: COMB[op](f(r[0], r[1]), ex(*r)))
    return (first, second), f'{fn} -> {fn} {op}' + ('' if op == 'NOT' else ' c')


def related_chain(rng, n_in, names=None):
    (a, b), lab = related_pair(rng, n_in, names)
    while lab.endswith('NOT'):
        (a, b), lab = related_pair(rng, n_in, names)
    f = FN2[lab.split(' ->')[0]]
    ex = _extra(n_in)
    other = [o for o in ('AND', 'OR', 'XOR') if o not in lab][0]
    c3 = num(n_in, lambda *r: COMB[other](f(r[0], r[1]), ex(*r)))
    return (a, b, c3), lab + f' -> {other}'


def random_seq(rng, n_in, K):
    while True:
        s = tuple(int(x) for x in rng.integers(1, 2 ** (2 ** n_in) - 1, K))
        if len(set(s)) == K:
            return s


def make_set(seed, n_in, n_rel2, n_rel3, n_unrel2, n_unrel3, names=None):
    """List of (n_in, K, seq, seed, related, label)."""
    rng = np.random.default_rng(seed)
    out, q = [], 0

    def add(K, s, rel, lab):
        nonlocal q
        out.append((n_in, K, s, 50_000 + seed * 100 + q, rel, lab))
        q += 1
    for _ in range(n_rel2):
        s, lab = related_pair(rng, n_in, names)
        add(2, s, True, lab)
    for _ in range(n_rel3):
        s, lab = related_chain(rng, n_in, names)
        add(3, s, True, lab)
    for _ in range(n_unrel2):
        add(2, random_seq(rng, n_in, 2), False, 'random')
    for _ in range(n_unrel3):
        add(3, random_seq(rng, n_in, 3), False, 'random')
    return out
