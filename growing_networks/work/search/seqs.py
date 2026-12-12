"""Task sequences. A function of n inputs is a truth table (tuple of 2**n bools,
all-False row first, same row order as core tasks.boolean_function)."""
import itertools
import numpy as np

# 2-input functions by core number (bit k = answer for row k; rows: FF, FT, TF, TT)
NAMES2 = {1: 'nor', 2: '!a&b', 4: 'a&!b', 6: 'xor', 7: 'nand', 8: 'and', 9: 'same',
          11: '!a|b', 13: 'a|!b', 14: 'or', 3: 'not a', 5: 'not b', 10: 'copy b', 12: 'copy a'}
# NOTE bit order: number>>k with rows ordered product((F,T),repeat=2): FF,FT,TF,TT
POOL_A = [8, 14, 7, 9, 12, 5, 4, 11]        # found-on: and, or, nand, same, copy a, not b, a&!b, !a|b
POOL_B = [1, 6, 10, 3, 2, 13]               # held back: nor, xor, copy b, not a, !a&b, a|!b


def table(n_in, number):
    return np.array([(number >> k) & 1 for k in range(2 ** n_in)], bool)


def X_for(n_in):
    rows = list(itertools.product((False, True), repeat=n_in))
    return np.array([[1.0 if v else -1.0 for v in r] for r in rows])


def make_sequences(rng, n_in, K, count, pool=None):
    out = []
    while len(out) < count:
        if pool is None:
            nums = [int(x) for x in rng.integers(1, 2 ** (2 ** n_in) - 1, K)]
        else:
            nums = [int(x) for x in rng.choice(pool, K, replace=False)]
        if len(set(nums)) < K:
            continue
        out.append(tuple(nums))
    return out


def Y_for(n_in, seq):
    return np.stack([np.where(table(n_in, n), 1.0, -1.0) for n in seq])   # [K,C]
