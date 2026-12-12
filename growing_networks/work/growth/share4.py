"""Four-input skills (own folder; core/tasks.py untouched)."""
import numpy as np
import share
from share import *

B4 = lambda name, f: boolean_task(name, 4, f)
S_AB = B4("same_ab4", lambda a, b, c, d: a == b)
S_CD = B4("same_cd4", lambda a, b, c, d: c == d)
S_BOTH = B4("both_pairs_equal", lambda a, b, c, d: (a == b) and (c == d))
S_AC = B4("same_ac4", lambda a, b, c, d: a == c)
AND4 = B4("and4", lambda a, b, c, d: a and b and c and d)
OR4 = B4("or4", lambda a, b, c, d: a or b or c or d)
PAR4 = B4("parity4", lambda a, b, c, d: (a + b + c + d) % 2 == 1)
ANDOR4 = B4("and_or4", lambda a, b, c, d: (a and b) or (c and d))
SEQ4IN = [S_AB, S_CD, S_BOTH, S_AC]
SINGLES = [AND4, OR4, S_AB, S_BOTH, ANDOR4, PAR4]


def learn_single(task, seed, restarts=24):
    share.RESTARTS = restarts
    rng = np.random.default_rng(seed)
    net = fresh(4, 1, rng)
    st = train(net, {0: task}, rng, max_steps=5000)
    return dict(steps=st if st is not None else 5000, mastered=int(st is not None), hidden=net.n_hidden)
