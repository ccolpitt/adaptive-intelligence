"""Second stage: re-score the best found-on strategies on the SAME found-on sequences with fresh network
seeds, so that luck in one seed is not mistaken for skill. Usage: stage2.py PROC "REPS" [N]
(run under taskset). Writes out2/stage2_p{PROC}.npz: indices into final2.load_all() order and fresh fitness."""
import sys, os, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import space2, search2
import final2

proc = int(sys.argv[1])
reps = [int(x) for x in sys.argv[2].split(',')]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
G, r = final2.load_all()
keys = [tuple(G[k][i] for k in space2.NAMES) for i in range(len(r['fitness']))]
seen, order = set(), []
for i in np.argsort(-r['fitness']):
    if keys[i] in seen:
        continue
    seen.add(keys[i])
    order.append(i)
    if len(order) >= N:
        break
order = np.array(order)
rows = [space2.row(G, i) for i in order]
extra = list(final2.HAND.values()) + [final2.round1_best()]
GG = space2.from_rows(rows + extra)
t0 = time.time()
fit = []
keysout = {k: [] for k in search2.KEYS}
for rep in reps:
    S = [(a, b, c, d + 1000 * rep, e, f) for (a, b, c, d, e, f) in search2.FOUND]
    o = search2.evaluate(GG, S, 300)
    s = search2.summarize(o, S)
    for k in search2.KEYS:
        keysout[k].append(s[k])
    print('rep', rep, time.time() - t0, flush=True)
np.savez(os.path.join(search2.OUT, f'stage2_p{proc}.npz'), order=order,
         **{k: np.array(v) for k, v in keysout.items()})
print('done', flush=True)
