"""Control for r3_stones: the same network told the right move at every pile (cross-entropy), to separate
'the network cannot hold the rule in this representation' from 'it cannot learn it from game results'."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from r3_stones import N, Policy, mastered  # noqa: E402


def learn_supervised(rep, action, hidden, seed, rate=0.02, max_updates=4000, check_every=20):
    rng = np.random.default_rng(seed)
    pol = Policy(rep, action, hidden, rng)
    piles = np.array([n for n in range(2, N + 1) if n % 3 != 0])
    a2 = (piles % 3 == 2)
    work = 0.0
    for u in range(1, max_updates + 1):
        if u % check_every == 1:
            work += N * pol.n_conn()
            if mastered(pol.greedy()):
                return dict(mastered=True, updates=u - 1, work=work, conn=pol.n_conn())
        work += len(piles) * pol.n_conn()
        pol.update(pol.tab[piles - 1], a2, np.ones(len(piles)), rate)
    return dict(mastered=mastered(pol.greedy()), updates=max_updates, work=work, conn=pol.n_conn())


if __name__ == "__main__":
    for rep in ("onehot", "magnitude", "binary"):
        for H in (8, 32):
            out = [learn_supervised(rep, "nodes", H, s) for s in (100, 101)]
            print(rep, H, [(r["mastered"], r["updates"]) for r in out], flush=True)
