"""engine3 with upd=0, local=0 must equal engine2 exactly on the same trials (gradient family rows)."""
import sys, os, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine2, engine3, space2, space3, seqs2, seqs_r2

rng = np.random.default_rng(7)
n = 400
G2 = space2.sample(rng, n)
G3 = dict(G2)
for k, v in space3.CHOICES.items():
    if k not in G3:
        G3[k] = np.full(n, {'upd': 0, 'noise_sd': 0.05, 'local': 0, 'l_theta': 1.0, 'l_age': 50, 'l_idle': 0.1,
                            'l_dep': 0.3, 'l_remove': 0, 'recycle': 0}[k])
S = seqs_r2.make_set(3, 3, 2, 1, 1, 1)
bad = 0
for (n_in, K, s, sd, rel, lab) in S:
    Ys = np.stack([seqs2.Y_for(n_in, s)] * n)
    seeds = np.full(n, sd)
    t0 = time.time()
    a = engine2.run_batch(G2, seqs2.X_for(n_in), Ys, seeds, cap=200)
    t1 = time.time()
    b = engine3.run_batch(G3, seqs2.X_for(n_in), Ys, seeds, cap=200)
    t2 = time.time()
    same = (a.mastered == b.mastered).all() and (a.hidden == b.hidden).all() and (a.conns == b.conns).all() and (a.examples == b.examples).all()
    print(lab, K, 'same' if same else 'DIFFERENT', f'{t1-t0:.1f}s vs {t2-t1:.1f}s', 'work mean', b.work.mean(), 'shared mean', b.shared.mean())
    bad += not same
print('mismatching groups:', bad)
