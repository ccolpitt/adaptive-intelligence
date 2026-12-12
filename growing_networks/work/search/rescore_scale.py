"""Core re-score on HB4 and SCALE (replicate 0) of the single-strategy arms of s200."""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine3, space3, search3, final3, reference2

a = json.load(open(os.path.join(HERE, 'final3_a.json')))
arms = ['best_no_backprop', 'best_local', 'best_global', 'best_upd6', 'best_upd4']
idx = [a['arm_index'][k][0] for k in arms]
GG = space3.from_rows([a['strategies'][i] for i in idx])
out = {}
for nm in ('HB4', 'SCALE'):
    S, cap, hm = final3.sets()[nm]
    G2 = dict(GG)
    if hm > 1:
        G2['hmax'] = np.minimum(GG['hmax'] * hm, 16)
        engine3.HCAP = 16
    o = search3.evaluate(G2, S, cap=cap, rep=0, keep_state=True)
    agree = 0
    tot = 0
    for i in range(len(arms)):
        for si, (n_in, K, s, sd, rel, lab) in enumerate(S):
            net = final3.net_from_state(o['states'][(i, si)], n_in, K, engine3.HCAP)
            core = reference2.rescore(net, n_in, s)
            agree += int(abs(core.mean() - o['frac'][i, si]) < 1e-9)
            tot += 1
    engine3.HCAP = 8
    out[nm] = [agree, tot]
    print(nm, agree, 'of', tot, flush=True)
json.dump(out, open(os.path.join(HERE, 'rescore_scale.json'), 'w'))
