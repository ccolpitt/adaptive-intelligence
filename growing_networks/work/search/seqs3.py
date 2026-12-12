"""Round three exam: sequences of 4 to 8 three-input skills, where some later skills are functions of earlier ones.
A sequence is built from one or two 'bases' f(a,b); every later skill is f, NOT f, f AND/OR/XOR c, or a fresh random function.
Seeds of sequences and of networks are fixed by the set seed, so a run is exactly repeatable."""
import numpy as np
import seqs_r2

FN2 = seqs_r2.FN2
COMB = seqs_r2.COMB
num = seqs_r2.num


def derived(n_in, f, op):
    ex = seqs_r2._extra(n_in)
    if op == 'NOT':
        return num(n_in, lambda *r: not f(r[0], r[1]))
    if op == 'ID':
        return num(n_in, lambda *r: f(r[0], r[1]))
    return num(n_in, lambda *r: COMB[op](f(r[0], r[1]), ex(*r)))


def long_seq(rng, n_in, K, names=None):
    """Two bases (on inputs a,b and on b,c rotated) and derived skills, with about one random skill in four."""
    nm = list(FN2) if names is None else list(names)
    while True:
        b1, b2 = rng.choice(nm, 2, replace=False)
        f1 = FN2[b1]
        f2 = FN2[b2]
        g2 = lambda a, b, f2=f2: f2(a, b)
        pool = [derived(n_in, f1, op) for op in ('NOT', 'AND', 'OR', 'XOR')]
        rot = [num(n_in, lambda *r, op=op: (not f2(r[1], r[2])) if op == 'NOT' else
                   ({'AND': lambda p, c: p and c, 'OR': lambda p, c: p or c, 'XOR': lambda p, c: p != c}[op](f2(r[1], r[2]), r[0])))
               for op in ('NOT', 'AND', 'OR', 'XOR')]
        seq = [derived(n_in, f1, 'ID'), num(n_in, lambda *r: f2(r[1], r[2]))]
        lab = [b1, b2 + '(b,c)']
        cand = list(zip(pool, ['%s %s' % (b1, o) for o in ('NOT', 'AND c', 'OR c', 'XOR c')])) + \
            list(zip(rot, ['%s(b,c) %s' % (b2, o) for o in ('NOT', 'AND a', 'OR a', 'XOR a')]))
        order = rng.permutation(len(cand))
        for q in order:
            if len(seq) >= K:
                break
            if rng.random() < 0.25:
                r = int(rng.integers(1, 2 ** (2 ** n_in) - 1))
                seq.append(r)
                lab.append('random')
                if len(seq) >= K:
                    break
            seq.append(cand[q][0])
            lab.append(cand[q][1])
        seq = seq[:K]
        ok = len(set(seq)) == K and all(0 < x < 2 ** (2 ** n_in) - 1 for x in seq)
        if ok:
            return tuple(seq), ' | '.join(lab[:K])


def make_set(seed, n_in, Ks, names=None):
    """List of (n_in, K, seq, net_seed, related=True, label), one sequence per entry of Ks."""
    rng = np.random.default_rng(seed)
    out = []
    for q, K in enumerate(Ks):
        s, lab = long_seq(rng, n_in, K, names)
        out.append((n_in, K, s, 70_000 + seed * 100 + q, True, lab))
    return out
