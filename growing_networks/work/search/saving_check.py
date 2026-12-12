"""Steadier carry-over measure. The ratio used in final2 (1 - after/scratch on means) swings wildly when the
scratch cost is small. Here: saving in examples, as a share of the per-task budget, averaged over related
sequences: mean(scratch_examples - examples_on_last_task_after_earlier_tasks). Positive = earlier tasks helped.
Usage: saving_check.py SETNAME   (HB3, HB4 or HBX)"""
import sys, os, glob, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import space2, search2, final2

setname = sys.argv[1]
G, r = final2.load_all()
zs = [np.load(f) for f in sorted(glob.glob(os.path.join(search2.OUT, 'stage2_p*.npz')))]
cand = zs[0]['order']
nc = len(cand)
mean_fresh = np.concatenate([z['fitness'] for z in zs], axis=0)[:, :nc].mean(0)
top = cand[np.argsort(-mean_fresh)][:50]
rows = [final2.HAND['g000'], final2.HAND['growth_freeze_read'], final2.round1_best()] + [space2.row(G, i) for i in top]
names = ['g000', 'growth_freeze_read', 'round1_best'] + [f'top{q}' for q in range(len(top))]
GG = space2.from_rows(rows)
S, cap = final2.sets()[setname]
rel = np.array([s[4] for s in S])
out = {}
acc = {k: [] for k in ('abs_saving', 'related_mastered', 'scratch_mastered', 'last_ex', 'scratch_ex')}
for rep in range(final2.REPS):
    o = search2.evaluate(GG, final2.with_rep(S, rep), cap)
    acc['abs_saving'].append((o['scratch_ex'][:, rel] - o['last_ex'][:, rel]).mean(1))
    acc['related_mastered'].append(o['last_ok'][:, rel].mean(1))
    acc['scratch_mastered'].append(o['scratch_ok'][:, rel].mean(1))
    acc['last_ex'].append(o['last_ex'][:, rel].mean(1))
    acc['scratch_ex'].append(o['scratch_ex'][:, rel].mean(1))
A = {k: np.mean(v, axis=0) for k, v in acc.items()}
A_rep = {k: np.array(v) for k, v in acc.items()}
res = {}
for q in range(3):
    res[names[q]] = {k: float(A[k][q]) for k in A} | {'abs_saving_by_rep': [float(x) for x in A_rep['abs_saving'][:, q]]}
for lab, ix in (('top0', [3]), ('top10_mean', list(range(3, 13))), ('top50_mean', list(range(3, 53)))):
    res[lab] = {k: float(A[k][ix].mean()) for k in A} | {'abs_saving_by_rep': [float(x) for x in A_rep['abs_saving'][:, ix].mean(1)]}
json.dump(res, open(os.path.join(HERE, f'saving_check_{setname}.json'), 'w'), indent=1)
for k, v in res.items():
    print(setname, f"{k:20s}", ' '.join(f"{a}={v[a]:.3f}" for a in A))
